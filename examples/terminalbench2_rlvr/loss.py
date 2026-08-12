"""TMAX-style DPPO Binary-TV objective in slime's custom-loss interface."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable

import torch


def binary_tv_mask(
    current_log_probs: torch.Tensor,
    behavior_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    response_mask: torch.Tensor | None = None,
    threshold: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return TMAX ``(DPPO mask, ratio, binary-TV divergence)``."""

    if not 0.0 < threshold < 1.0:
        raise ValueError("DPPO Binary-TV threshold must be in (0,1)")
    if not (current_log_probs.shape == behavior_log_probs.shape == advantages.shape):
        raise ValueError("log-probabilities and advantages must have identical shapes")
    if response_mask is None:
        response_mask = torch.ones_like(current_log_probs, dtype=torch.bool)
    if response_mask.shape != current_log_probs.shape:
        raise ValueError("response_mask must match log-probabilities")
    response_mask = response_mask.bool()

    current = current_log_probs.float()
    behavior = behavior_log_probs.float()
    ratio = torch.exp(current - behavior)
    with torch.no_grad():
        mu = torch.exp(behavior.clamp(min=-30.0, max=0.0))
        pi = torch.exp(current.clamp(min=-30.0, max=0.0))
        divergence = torch.where(response_mask, (mu - pi).abs(), torch.zeros_like(mu))
        outside = divergence > threshold
        unsafe = ((advantages > 0) & (ratio > 1) & outside) | ((advantages < 0) & (ratio < 1) & outside)
        mask = (~unsafe & response_mask).to(current.dtype)
    return mask, ratio, divergence


def dppo_binary_tv_loss(
    args: Namespace,
    batch: dict,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Entry point for ``--custom-loss-function-path``."""

    from slime.backends.megatron_utils.loss import (
        get_log_probs_and_entropy,
        get_rollout_top_p_logprob_kwargs,
    )

    rollout_log_probs = batch.get("rollout_log_probs")
    if not rollout_log_probs:
        raise ValueError("DPPO requires SGLang rollout log-probabilities")
    _, values = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        with_entropy=False,
        **get_rollout_top_p_logprob_kwargs(args, batch),
    )
    current = torch.cat(values["log_probs"], dim=0)
    behavior = torch.cat(rollout_log_probs, dim=0).to(current.device)
    advantages = torch.cat(batch["advantages"], dim=0).to(current.device)
    response_mask = torch.cat(batch["loss_masks"], dim=0).to(current.device).bool()
    if not (current.shape == behavior.shape == advantages.shape == response_mask.shape):
        raise ValueError("trainer, rollout, advantage, and loss-mask tensors are misaligned")

    trust, ratio, divergence = binary_tv_mask(
        current,
        behavior,
        advantages,
        response_mask=response_mask,
        threshold=float(getattr(args, "dppo_binary_tv_threshold", 0.1)),
    )
    token_loss = -(trust * ratio * advantages.float())
    loss = sum_of_sample_mean(token_loss)
    if current.numel() == 0:
        loss = loss + 0 * logits.sum()
    logprob_error = (current - behavior).abs()
    return loss, {
        "loss": loss.detach(),
        "pg_loss": loss.detach(),
        "dppo_keep_rate": sum_of_sample_mean(trust).detach(),
        "binary_tv": sum_of_sample_mean(divergence).detach(),
        "policy_ratio": sum_of_sample_mean(ratio).detach(),
        "train_rollout_logprob_abs_diff": sum_of_sample_mean(logprob_error).detach(),
    }
