from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest

from slime.utils.types import Sample

from examples.terminalbench2_rlvr.dataset import DATASET_ID, DATASET_REVISION
from examples.terminalbench2_rlvr.generate import _abort_result, run_episode
from examples.terminalbench2_rlvr.tmax_env import TaskSpec


BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "run bash",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}


class FakeTokenizer:
    def __init__(self, decoded: dict[int, str]):
        self.decoded = decoded

    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt):
        assert tools == [BASH_TOOL]
        assert tokenize and add_generation_prompt
        # The later prompt is an exact extension of the earlier sampled token
        # stream, which lets this test assert slime's loss-mask provenance.
        turns = sum(message["role"] == "assistant" for message in messages)
        if turns == 0:
            return [10, 11]
        if turns == 1:
            return [10, 11, 101, 50]
        return [10, 11, 101, 50, 102, 51]

    def decode(self, token_ids, skip_special_tokens=False):
        del skip_special_tokens
        return "".join(self.decoded.get(int(token), f"<{token}>") for token in token_ids)


class FakeEpisode:
    def __init__(self, results):
        self.task = TaskSpec("task_001", "registry/tmax:sha")
        self.results = deque(results)
        self.commands: list[str] = []
        self.started = 0
        self.closed = 0

    async def start(self, prompt_messages):
        assert [message["role"] for message in prompt_messages] == ["system", "user"]
        self.started += 1
        return prompt_messages[1]["content"], [BASH_TOOL]

    def format_error_message(self):
        return "FORMAT_ERROR"

    async def step(self, name, arguments, step_id):
        assert name == "bash"
        assert step_id == len(self.commands) + 1
        self.commands.append(arguments["command"])
        return self.results.popleft()

    def metrics(self):
        return {"step_count": float(len(self.commands))}

    async def close(self):
        self.closed += 1


def sample() -> Sample:
    return Sample(
        index=7,
        group_index=1,
        prompt=[
            {"role": "system", "content": "Use bash."},
            {"role": "user", "content": "Do the task."},
        ],
        label="task_001",
        metadata={
            "dataset_id": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "env_name": "swerl_vanillux_sandbox",
            "image": "registry/tmax:sha",
            "source": "tmax_skill_taxonomy",
            "task_id": "task_001",
        },
    )


def args():
    return SimpleNamespace(
        rollout_max_context_len=128,
        rollout_max_response_len=64,
        context_parallel_size=1,
        max_tokens_per_gpu=128,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
    )


def response(token: int, logp: float = -0.2, finish: str = "stop") -> dict:
    return {
        "text": "ignored: exact IDs are decoded",
        "meta_info": {
            "finish_reason": {"type": finish},
            "output_token_logprobs": [(logp, token, None)],
        },
    }


async def queued_post(outputs):
    queue = deque(outputs)

    async def post(url, payload):
        assert url.endswith(":30000/generate")
        assert payload["return_logprob"] is True
        assert payload["input_ids"]
        return queue.popleft()

    return post


@pytest.mark.anyio
async def test_real_loop_masks_environment_context_and_uses_final_verifier_reward(monkeypatch) -> None:
    monkeypatch.setenv("TMAX_MAX_TURNS", "4")
    first = "THOUGHT inspect\n<tool_call><function=bash><parameter=command>touch /workspace/x</parameter></function></tool_call>"
    submit = "THOUGHT submit\n<tool_call><function=bash><parameter=command>echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT</parameter></function></tool_call>"
    tokenizer = FakeTokenizer({101: first, 102: submit})
    episode = FakeEpisode(
        [
            SimpleNamespace(result="(no output)\n(exit_code=0)", reward=0.0, done=False),
            SimpleNamespace(result="Reward: 1.0", reward=1.0, done=True),
        ]
    )
    outputs = [response(101, -0.1), response(102, -0.3)]

    result = await run_episode(
        args=args(),
        base_sample=sample(),
        sampling_params={"max_new_tokens": 16, "temperature": 1.0},
        tokenizer=tokenizer,
        post_generate=await queued_post(outputs),
        episode=episode,
        tool_parser_name=None,
        reasoning_parser_name=None,
    )

    assert len(result) == 1
    trajectory = result[0]
    assert trajectory.tokens == [10, 11, 101, 50, 102]
    assert trajectory.loss_mask == [1, 0, 1]
    assert trajectory.rollout_log_probs == [-0.1, 0.0, -0.3]
    assert trajectory.reward == 1.0
    assert trajectory.status is Sample.Status.COMPLETED
    assert trajectory.metadata["terminal_reason"] == "submitted"
    assert trajectory.metadata["tool_calls"] == 2
    assert episode.commands == [
        "touch /workspace/x",
        "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
    ]


@pytest.mark.anyio
async def test_invalid_action_is_not_executed_and_can_recover(monkeypatch) -> None:
    monkeypatch.setenv("TMAX_MAX_TURNS", "3")
    invalid = "I forgot the required tool call."
    submit = "<tool_call><function=bash><parameter=command>echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT</parameter></function></tool_call>"
    tokenizer = FakeTokenizer({101: invalid, 102: submit})
    episode = FakeEpisode([SimpleNamespace(result="Reward: 0.5", reward=0.5, done=True)])

    result = await run_episode(
        args=args(),
        base_sample=sample(),
        sampling_params={"max_new_tokens": 16},
        tokenizer=tokenizer,
        post_generate=await queued_post([response(101), response(102)]),
        episode=episode,
        tool_parser_name=None,
        reasoning_parser_name=None,
    )

    assert episode.commands == ["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]
    assert result[0].reward == 0.5
    assert result[0].loss_mask == [1, 0, 1]
    assert result[0].metadata["invalid_calls"] == 1


@pytest.mark.anyio
async def test_no_submission_is_a_trainable_zero_not_infrastructure_abort(monkeypatch) -> None:
    monkeypatch.setenv("TMAX_MAX_TURNS", "1")
    tokenizer = FakeTokenizer({101: "no tool"})
    episode = FakeEpisode([])
    result = await run_episode(
        args=args(),
        base_sample=sample(),
        sampling_params={"max_new_tokens": 16},
        tokenizer=tokenizer,
        post_generate=await queued_post([response(101)]),
        episode=episode,
        tool_parser_name=None,
        reasoning_parser_name=None,
    )
    assert result[0].reward == 0.0
    assert result[0].status is Sample.Status.TRUNCATED
    assert result[0].remove_sample is False


def test_infrastructure_abort_is_optimizer_ineligible() -> None:
    aborted = _abort_result(sample(), "DockerError:reset failed")[0]
    assert aborted.status is Sample.Status.ABORTED
    assert aborted.remove_sample is True
    assert aborted.reward == 0.0
    assert aborted.loss_mask == [0]
