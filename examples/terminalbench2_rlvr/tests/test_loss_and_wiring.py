from __future__ import annotations

import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace

import torch

from examples.terminalbench2_rlvr.loss import binary_tv_mask, dppo_binary_tv_loss
from examples.terminalbench2_rlvr.logging import add_tmax_metrics


EXAMPLE = Path(__file__).resolve().parents[1]


def test_binary_tv_matches_tmax_unsafe_direction_cases() -> None:
    behavior = torch.log(torch.tensor([0.1, 0.1, 0.5, 0.5]))
    current = torch.log(torch.tensor([0.5, 0.5, 0.1, 0.1]))
    advantages = torch.tensor([1.0, -1.0, 1.0, -1.0])
    mask, ratio, divergence = binary_tv_mask(
        current,
        behavior,
        advantages,
        threshold=0.05,
    )
    # Block only moves farther from ratio=1 in the advantage-improving
    # direction: positive/high and negative/low.
    torch.testing.assert_close(mask, torch.tensor([0.0, 1.0, 1.0, 0.0]))
    torch.testing.assert_close(ratio, torch.tensor([5.0, 5.0, 0.2, 0.2]))
    torch.testing.assert_close(divergence, torch.full((4,), 0.4))
    assert not mask.requires_grad


def test_binary_tv_observation_mask_cannot_contribute() -> None:
    behavior = torch.log(torch.tensor([0.1, 0.1]))
    current = torch.log(torch.tensor([0.5, 0.5])).requires_grad_(True)
    mask, _, divergence = binary_tv_mask(
        current,
        behavior,
        torch.ones(2),
        response_mask=torch.tensor([True, False]),
        threshold=0.05,
    )
    torch.testing.assert_close(mask, torch.tensor([0.0, 0.0]))
    torch.testing.assert_close(divergence, torch.tensor([0.4, 0.0]))


def test_custom_loss_consumes_slime_batch_and_blocks_unsafe_gradient(monkeypatch) -> None:
    current = torch.log(torch.tensor([0.5, 0.5, 0.5])).requires_grad_(True)
    behavior = torch.log(torch.tensor([0.1, 0.1, 0.1]))
    advantages = torch.tensor([1.0, -1.0, 1.0])
    response_mask = torch.tensor([1.0, 1.0, 0.0])

    fake_loss_module = ModuleType("slime.backends.megatron_utils.loss")
    fake_loss_module.get_rollout_top_p_logprob_kwargs = lambda args, batch: {}
    fake_loss_module.get_log_probs_and_entropy = lambda *args, **kwargs: (None, {"log_probs": [current]})
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.loss", fake_loss_module)

    def masked_mean(values):
        return (values * response_mask).sum() / response_mask.sum()

    loss, metrics = dppo_binary_tv_loss(
        Namespace(dppo_binary_tv_threshold=0.05),
        {
            "unconcat_tokens": [torch.tensor([1, 2, 3, 4])],
            "total_lengths": [4],
            "response_lengths": [3],
            "rollout_log_probs": [behavior],
            "advantages": [advantages],
            "loss_masks": [response_mask],
        },
        logits=torch.zeros(1, 4, 8, requires_grad=True),
        sum_of_sample_mean=masked_mean,
    )
    loss.backward()

    # Positive/high is blocked; negative/high is safe; observation is excluded.
    torch.testing.assert_close(current.grad, torch.tensor([0.0, 2.5, 0.0]))
    assert set(metrics) == {
        "binary_tv",
        "dppo_keep_rate",
        "loss",
        "pg_loss",
        "policy_ratio",
        "train_rollout_logprob_abs_diff",
    }


def test_launchers_are_shell_valid_and_wire_the_required_slime_hooks() -> None:
    for name in ("run_qwen35_9b.sh", "run_qwen35_08b_1x3090.sh"):
        script = EXAMPLE / name
        subprocess.run(["bash", "-n", str(script)], check=True)
        text = script.read_text()
        assert "examples.terminalbench2_rlvr.generate.generate" in text
        assert "examples.terminalbench2_rlvr.loss.dppo_binary_tv_loss" in text
        assert "examples.terminalbench2_rlvr.logging.add_tmax_metrics" in text
        assert "--use-rollout-logprobs" in text
        assert "--disable-grpo-std-normalization" in text
        assert "--apply-chat-template" not in text
        assert "WANDB_API_KEY" not in text


def test_wandb_hook_reports_episode_metrics_without_replacing_slime_logging() -> None:
    metrics = {"data/source_wait_seconds": 1.25}
    samples = [
        SimpleNamespace(
            rollout_id="episode-a",
            metadata={
                "generated_tokens": 100,
                "invalid_calls": 1,
                "step_count": 3,
                "terminal_reason": "submitted",
                "tool_calls": 3,
            },
        ),
        # TrajectoryManager can split one long episode into multiple samples.
        # Repeated rollout IDs must therefore count only once.
        SimpleNamespace(
            rollout_id="episode-a",
            metadata={
                "generated_tokens": 100,
                "invalid_calls": 1,
                "step_count": 3,
                "terminal_reason": "submitted",
                "tool_calls": 3,
            },
        ),
        SimpleNamespace(
            rollout_id="episode-b",
            metadata={
                "abort_reason": "DockerError: reset failed",
                "terminal_reason": "max_turns",
            },
        ),
    ]

    skip_default = add_tmax_metrics(4, Namespace(), samples, metrics, 10.0)

    assert skip_default is False
    assert metrics["data/source_wait_seconds"] == 1.25
    assert metrics["tmax/generated_tokens_mean"] == 50.0
    assert metrics["tmax/invalid_calls_mean"] == 0.5
    assert metrics["tmax/sandbox_steps_mean"] == 1.5
    assert metrics["tmax/submission_rate"] == 0.5
    assert metrics["tmax/infrastructure_abort_rate"] == 0.5
    assert metrics["tmax/terminal_max_turns_rate"] == 0.5
