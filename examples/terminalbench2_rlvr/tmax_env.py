"""Thin lifecycle adapter around TMAX's Vanillux sandbox environment."""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from slime.utils.types import Sample

from .dataset import DATASET_ID, DATASET_REVISION, EXPECTED_ENV


TMAX_REVISION = "7387d2f9142397a458dc39f0827a2ab0b4c03cda"
TMAX_ENV_SOURCE_SHA256 = "b04ab4f34d70a0b1d4831d51a0220094ed00bc4afb995e20412c5e881568da38"


class TMaxBindings(NamedTuple):
    env_class: type
    call_class: type


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    image: str

    @classmethod
    def from_sample(cls, sample: Sample) -> TaskSpec:
        metadata = sample.metadata or {}
        required = {
            "dataset_id": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "env_name": EXPECTED_ENV,
        }
        for key, expected in required.items():
            if metadata.get(key) != expected:
                raise ValueError(f"sample metadata {key!r} must equal {expected!r}")
        task_id = metadata.get("task_id")
        image = metadata.get("image")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("sample metadata.task_id is required")
        if sample.label != task_id:
            raise ValueError("sample label and metadata.task_id disagree")
        if not isinstance(image, str) or not image:
            raise ValueError("sample metadata.image is required")
        return cls(task_id=task_id, image=image)


def assert_tmax_revision(tmax_root: Path) -> None:
    """Refuse a moving or locally modified TMAX environment implementation."""

    root = tmax_root.resolve()
    revision_marker = root / "UPSTREAM_REVISION"
    if not (root / ".git").exists() and revision_marker.is_file():
        actual = revision_marker.read_text(encoding="utf-8").strip()
        if actual != TMAX_REVISION:
            raise RuntimeError(f"vendored TMAX source is {actual}; expected {TMAX_REVISION}")
    else:
        actual = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if actual != TMAX_REVISION:
            raise RuntimeError(f"TMAX checkout is {actual}; expected {TMAX_REVISION}")
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        if dirty:
            raise RuntimeError("TMAX checkout has tracked modifications")

    source_digest = _tmax_environment_source_digest(root)
    if source_digest != TMAX_ENV_SOURCE_SHA256:
        raise RuntimeError(f"TMAX environment source hash is {source_digest}; expected {TMAX_ENV_SOURCE_SHA256}")


def _tmax_environment_source_digest(tmax_root: Path) -> str:
    """Hash every source file that participates in the sandbox contract."""

    package = tmax_root / "training" / "open-instruct" / "open_instruct"
    environment = package / "environments"
    files = [path for path in environment.rglob("*") if path.is_file() and path.suffix in {".py", ".yaml"}]
    files.extend((package / "logger_utils.py", package / "data_types.py"))
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.relative_to(package).as_posix()):
        digest.update(path.relative_to(package).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def load_tmax_bindings(tmax_root: Path) -> TMaxBindings:
    assert_tmax_revision(tmax_root)
    package_root = tmax_root.resolve() / "training" / "open-instruct"
    if not package_root.is_dir():
        raise FileNotFoundError(package_root)
    package_path = str(package_root)
    if package_path not in sys.path:
        sys.path.insert(0, package_path)

    from open_instruct.environments.base import EnvCall
    from open_instruct.environments.swerl_vanillux_sandbox import SWERLVanilluxSandboxEnv

    return TMaxBindings(SWERLVanilluxSandboxEnv, EnvCall)


class TMaxEpisode:
    """One fresh TMAX environment instance for one slime rollout."""

    def __init__(
        self,
        *,
        task: TaskSpec,
        env: Any,
        call_class: type,
        max_steps: int,
        docker_host: str | None = None,
    ):
        self.task = task
        self._env = env
        self._call_class = call_class
        self.max_steps = max_steps
        self._docker_host = docker_host

    @classmethod
    def create(cls, task: TaskSpec, *, max_steps: int) -> TMaxEpisode:
        tmax_root = Path(os.environ["TMAX_ROOT"])
        task_data_dir = Path(os.environ["TMAX_TASK_DATA_DIR"])
        if not task_data_dir.is_dir():
            raise FileNotFoundError(task_data_dir)
        bindings = load_tmax_bindings(tmax_root)
        env = bindings.env_class(
            backend=os.environ.get("TMAX_SANDBOX_BACKEND", "docker"),
            image=task.image,
            task_data_dir=str(task_data_dir.resolve()),
            test_timeout=int(os.environ.get("TMAX_TEST_TIMEOUT_SECONDS", "600")),
            timeout=int(os.environ.get("TMAX_COMMAND_TIMEOUT_SECONDS", "120")),
            mem_limit=os.environ.get("TMAX_SANDBOX_MEMORY", "4g"),
            tool_call_format_error_feedback=True,
            last_step_warning=True,
        )
        episode = cls(
            task=task,
            env=env,
            call_class=bindings.call_class,
            max_steps=max_steps,
            docker_host=os.environ.get("TMAX_DOCKER_HOST"),
        )
        return episode

    async def start(self, prompt_messages: list[dict[str, Any]]) -> tuple[str, list[dict]]:
        await self._env.setup()
        reset_kwargs: dict[str, Any] = {
            "image": self.task.image,
            "max_steps": self.max_steps,
        }
        if self._docker_host:
            reset_kwargs["docker_host"] = self._docker_host
        result, tools = await self._env.reset(self.task.task_id, **reset_kwargs)

        # The parquet prompt and task-data instruction are independent artifacts.
        # Refuse to train if their user-facing instructions no longer agree.
        user_messages = [m.get("content") for m in prompt_messages if m.get("role") == "user"]
        if len(user_messages) != 1 or user_messages[0].strip() != result.result.strip():
            raise RuntimeError("TMAX parquet prompt and task-data instruction disagree")
        return result.result, tools

    def format_error_message(self) -> str:
        message = self._env.get_tool_call_format_error_message()
        return message or "Format error: provide exactly one valid bash tool call."

    async def step(self, name: str, arguments: dict[str, Any], step_id: int):
        call = self._call_class(id=str(step_id), name=name, args=arguments)
        result = await self._env.step(call)
        if result.done:
            # TMAX deliberately defaults a missing reward file to zero. At the
            # RL boundary that would make a broken grader indistinguishable
            # from a valid failed trajectory, so require the raw evidence.
            backend = getattr(self._env, "_backend", None)
            if backend is None:
                raise RuntimeError("TMAX submitted without an active sandbox backend")
            raw = backend.run_command("cat /logs/verifier/reward.txt")
            reward_text = str(getattr(raw, "stdout", "")).strip()
            if getattr(raw, "exit_code", 1) != 0 or not reward_text:
                raise RuntimeError("TMAX verifier did not write reward.txt")
            try:
                parsed = float(reward_text)
            except ValueError as exc:
                raise RuntimeError("TMAX verifier wrote a malformed reward") from exc
            if not math.isfinite(parsed):
                raise RuntimeError("TMAX verifier wrote a non-finite reward")
            bounded = max(0.0, min(1.0, parsed))
            if not math.isclose(float(result.reward), bounded, rel_tol=0.0, abs_tol=1e-12):
                raise RuntimeError("TMAX StepResult and reward.txt disagree")
        return result

    def metrics(self) -> dict[str, float]:
        return dict(self._env.get_metrics())

    async def close(self) -> None:
        await self._env.close()
