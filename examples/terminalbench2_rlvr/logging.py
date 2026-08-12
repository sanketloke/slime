"""Task-level W&B metrics added to slime's standard rollout logging.

The hook mutates ``rollout_extra_metrics`` and returns ``False`` so slime still
records its normal reward, length, throughput, pass-rate, and group metrics.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def _one_per_rollout(samples: Iterable[Any]) -> list[Any]:
    """Collapse TrajectoryManager fan-out without double-counting episodes."""

    episodes: dict[object, Any] = {}
    for index, sample in enumerate(samples):
        rollout_id = getattr(sample, "rollout_id", None)
        key = rollout_id if rollout_id is not None else ("sample", index)
        episodes.setdefault(key, sample)
    return list(episodes.values())


def add_tmax_metrics(
    rollout_id: int,
    args: Any,
    samples: list[Any],
    rollout_extra_metrics: dict[str, float] | None,
    rollout_time: float,
) -> bool:
    """Append episode diagnostics, then allow slime's default logger to run."""

    del rollout_id, args, rollout_time
    if rollout_extra_metrics is None:
        # slime currently passes a mutable metrics dictionary. Staying a no-op
        # here preserves compatibility if that internal contract changes.
        return False

    episodes = _one_per_rollout(samples)
    if not episodes:
        return False

    metadata = [getattr(sample, "metadata", None) or {} for sample in episodes]
    total = float(len(metadata))

    def mean_field(name: str) -> float:
        return sum(float(item.get(name, 0.0) or 0.0) for item in metadata) / total

    rollout_extra_metrics.update(
        {
            "tmax/generated_tokens_mean": mean_field("generated_tokens"),
            "tmax/invalid_calls_mean": mean_field("invalid_calls"),
            "tmax/sandbox_steps_mean": mean_field("step_count"),
            "tmax/submission_rate": sum(item.get("terminal_reason") == "submitted" for item in metadata) / total,
            "tmax/tool_calls_mean": mean_field("tool_calls"),
            "tmax/infrastructure_abort_rate": sum(bool(item.get("abort_reason")) for item in metadata) / total,
        }
    )
    for reason in ("max_turns", "per_turn_length", "token_limit"):
        rollout_extra_metrics[f"tmax/terminal_{reason}_rate"] = sum(item.get("terminal_reason") == reason for item in metadata) / total
    return False
