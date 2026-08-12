"""TMAX Bash-agent rollout registered through slime's custom generate hook.

slime owns SGLang scheduling, model weight synchronization, batching and
training. This file owns only the task-specific conversation/environment loop.
Every sampled token and behavior log-probability comes directly from SGLang;
``TrajectoryManager`` masks later environment observations from the loss.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import os
import traceback
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from slime.agent.adapters.common import manager_finish_reason, tool_call_dict
from slime.agent.parsing import ParsedModelOutput, parse_model_output
from slime.agent.trajectory import TrajectoryManager, TurnRecord
from slime.utils.types import Sample

from .tmax_env import TMaxEpisode, TaskSpec


logger = logging.getLogger(__name__)


class Episode(Protocol):
    task: TaskSpec

    async def start(self, prompt_messages: list[dict[str, Any]]) -> tuple[str, list[dict]]: ...

    def format_error_message(self) -> str: ...

    async def step(self, name: str, arguments: dict[str, Any], step_id: int): ...

    def metrics(self) -> dict[str, float]: ...

    async def close(self) -> None: ...


PostGenerate = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class RolloutLimits:
    max_turns: int
    max_context_tokens: int
    max_generated_tokens: int

    @classmethod
    def from_args(cls, args: Any) -> RolloutLimits:
        context = int(getattr(args, "rollout_max_context_len", 0) or getattr(args, "context_parallel_size", 1) * getattr(args, "max_tokens_per_gpu", 0))
        generated = int(getattr(args, "rollout_max_response_len", 0) or context)
        if context <= 0 or generated <= 0:
            raise ValueError("positive rollout context and response limits are required")
        return cls(
            max_turns=int(os.environ.get("TMAX_MAX_TURNS", "64")),
            max_context_tokens=context,
            max_generated_tokens=generated,
        )


def _render_token_ids(tokenizer: Any, messages: list[dict[str, Any]], tools: list[dict]) -> list[int]:
    encoded = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        add_generation_prompt=True,
    )
    if hasattr(encoded, "__getitem__") and not isinstance(encoded, list) and "input_ids" in encoded:
        encoded = encoded["input_ids"]
    return [int(token) for token in encoded]


def _finish_reason(output: dict[str, Any]) -> str:
    finish = output.get("meta_info", {}).get("finish_reason", "stop")
    if isinstance(finish, dict):
        finish = finish.get("type", "stop")
    return str(finish or "stop")


def _sampled_tokens(output: dict[str, Any]) -> tuple[list[int], list[float]]:
    entries = output.get("meta_info", {}).get("output_token_logprobs")
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("SGLang response omitted output_token_logprobs")
    try:
        log_probs = [float(item[0]) for item in entries]
        token_ids = [int(item[1]) for item in entries]
    except (IndexError, TypeError, ValueError) as exc:
        raise RuntimeError("invalid SGLang output_token_logprobs") from exc
    if len(token_ids) != len(log_probs):
        raise RuntimeError("sampled token/log-probability length mismatch")
    return token_ids, log_probs


def _assistant_message(parsed: ParsedModelOutput) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": parsed.text or ""}
    if parsed.reasoning:
        message["reasoning_content"] = parsed.reasoning
    if parsed.tool_uses:
        message["tool_calls"] = [tool_call_dict(str(call.get("name") or "tool"), call.get("input")) for call in parsed.tool_uses]
    return message


def _valid_bash_call(parsed: ParsedModelOutput) -> tuple[bool, dict[str, Any] | None]:
    if parsed.ill_formed or len(parsed.tool_uses) != 1:
        return False, None
    call = parsed.tool_uses[0]
    arguments = call.get("input")
    command = arguments.get("command") if isinstance(arguments, dict) else None
    valid = call.get("name") == "bash" and isinstance(command, str) and bool(command.strip())
    return valid, arguments if valid else None


async def run_episode(
    *,
    args: Any,
    base_sample: Sample,
    sampling_params: dict[str, Any],
    tokenizer: Any,
    post_generate: PostGenerate,
    episode: Episode,
    tool_parser_name: str | None,
    reasoning_parser_name: str | None,
) -> list[Sample]:
    """Execute one complete environment trajectory and return trainable samples."""

    if not isinstance(base_sample.prompt, list) or not base_sample.prompt:
        raise ValueError("TMAX prompt must be an unrendered message list")
    messages = copy.deepcopy(base_sample.prompt)
    limits = RolloutLimits.from_args(args)
    _, tools = await episode.start(messages)
    if len(tools) != 1 or tools[0].get("function", {}).get("name") != "bash":
        raise RuntimeError("TMAX Vanillux environment must expose only the bash tool")

    manager = TrajectoryManager()
    session_id = base_sample.session_id or f"tmax-{episode.task.task_id}-{base_sample.index}"
    generated_tokens = 0
    reward = 0.0
    terminal_reason = "max_turns"
    invalid_calls = 0
    tool_calls = 0

    router_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    for turn_index in range(1, limits.max_turns + 1):
        prompt_ids = _render_token_ids(tokenizer, messages, tools)
        context_room = limits.max_context_tokens - len(prompt_ids)
        generation_room = limits.max_generated_tokens - generated_tokens
        per_turn_cap = int(sampling_params.get("max_new_tokens", generation_room))
        max_new_tokens = min(context_room, generation_room, per_turn_cap)
        if max_new_tokens <= 0:
            terminal_reason = "token_limit"
            break

        turn_sampling = dict(sampling_params)
        turn_sampling["max_new_tokens"] = max_new_tokens
        output = await post_generate(
            router_url,
            {
                "input_ids": prompt_ids,
                "sampling_params": turn_sampling,
                "return_logprob": True,
            },
        )
        finish = _finish_reason(output)
        if finish == "abort":
            raise RuntimeError("SGLang aborted generation")

        output_ids, log_probs = _sampled_tokens(output)
        generated_tokens += len(output_ids)
        raw_output = tokenizer.decode(output_ids, skip_special_tokens=False)
        parsed = parse_model_output(
            raw_output,
            tools_schema=tools,
            tool_parser_name=tool_parser_name,
            reasoning_parser_name=reasoning_parser_name,
        )
        assistant_message = _assistant_message(parsed)
        manager.record_turn(
            session_id,
            turn=TurnRecord(
                prompt_ids=prompt_ids,
                output_ids=output_ids,
                output_log_probs=log_probs,
                finish_reason=manager_finish_reason(parsed.tool_uses, finish),
                ill_formed=parsed.ill_formed,
            ),
            prompt_messages=messages,
            response_message=assistant_message,
            metadata={"turn": turn_index},
        )
        messages.append(assistant_message)

        if finish == "length":
            terminal_reason = "per_turn_length"
            break

        valid, arguments = _valid_bash_call(parsed)
        if not valid:
            invalid_calls += 1
            feedback_role = "tool" if parsed.tool_uses else "user"
            messages.append({"role": feedback_role, "content": episode.format_error_message()})
            continue

        tool_calls += 1
        result = await episode.step("bash", arguments or {}, tool_calls)
        messages.append({"role": "tool", "content": str(result.result)})
        if result.done:
            reward = float(result.reward)
            if not 0.0 <= reward <= 1.0:
                raise RuntimeError(f"TMAX verifier returned reward outside [0,1]: {reward}")
            terminal_reason = "submitted"
            break

    samples = manager.get_trajectory(
        session_id,
        base_sample=base_sample,
        reward=reward,
        extra_metadata={
            **(base_sample.metadata or {}),
            **episode.metrics(),
            "generated_tokens": generated_tokens,
            "invalid_calls": invalid_calls,
            "terminal_reason": terminal_reason,
            "tool_calls": tool_calls,
        },
        max_sample_tokens=limits.max_context_tokens,
    )
    if not samples:
        raise RuntimeError("trajectory manager emitted no trainable samples")
    for sample in samples:
        response_length = int(sample.response_length or 0)
        sample.response = tokenizer.decode(sample.tokens[-response_length:], skip_special_tokens=False) if response_length else ""
        if terminal_reason != "submitted":
            sample.status = Sample.Status.TRUNCATED
            sample.reward = 0.0
    return samples


def _abort_result(sample: Sample, reason: str) -> list[Sample]:
    """Make an infrastructure failure retryable and optimizer-ineligible."""

    sample.tokens = [0, 0]
    sample.response = ""
    sample.response_length = 1
    sample.loss_mask = [0]
    sample.rollout_log_probs = [0.0]
    sample.reward = 0.0
    sample.remove_sample = True
    sample.status = Sample.Status.ABORTED
    sample.metadata = {**(sample.metadata or {}), "abort_reason": reason}
    return [sample]


async def generate(
    args: Any,
    base_sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> list[Sample]:
    """slime ``--custom-generate-function-path`` entry point."""

    del evaluation  # The environment/verifier path is identical for evaluation.
    episode: TMaxEpisode | None = None
    try:
        from slime.rollout.sglang_rollout import GenerateState
        from slime.utils.http_utils import post

        limits = RolloutLimits.from_args(args)
        task = TaskSpec.from_sample(base_sample)
        episode = TMaxEpisode.create(task, max_steps=limits.max_turns)
        state = GenerateState(args)
        wall_seconds = int(os.environ.get("TMAX_ROLLOUT_TIMEOUT_SECONDS", "3600"))
        async with asyncio.timeout(wall_seconds):
            return await run_episode(
                args=args,
                base_sample=base_sample,
                sampling_params=sampling_params,
                tokenizer=state.tokenizer,
                post_generate=post,
                episode=episode,
                tool_parser_name=getattr(args, "sglang_tool_call_parser", None),
                reasoning_parser_name=getattr(args, "sglang_reasoning_parser", None),
            )
    except Exception as exc:
        logger.warning("TMAX rollout failed: %s\n%s", exc, traceback.format_exc())
        return _abort_result(base_sample, f"{type(exc).__name__}:{exc}")
    finally:
        if episode is not None:
            try:
                await episode.close()
            except Exception:
                logger.exception("failed to close TMAX episode")
