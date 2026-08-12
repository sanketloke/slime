from __future__ import annotations

import ast
import enum
import os
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from examples.terminalbench2_rlvr.dataset import (
    DATASET_REVISION,
    EXPECTED_PARQUET_SHA256,
    EXPECTED_TASK_DATA_SHA256,
    _iter_parquet_rows,
    normalize_row,
    validate_snapshot_artifacts,
)
from examples.terminalbench2_rlvr.loss import binary_tv_mask
from examples.terminalbench2_rlvr.tmax_env import (
    TMAX_ENV_SOURCE_SHA256,
    TMAX_REVISION,
    _tmax_environment_source_digest,
    load_tmax_bindings,
    TMaxEpisode,
    TaskSpec,
)


@pytest.mark.integration
def test_pinned_tmax_environment_imports_from_exact_checkout() -> None:
    root_value = os.environ.get("TMAX_ROOT")
    if not root_value:
        pytest.skip("set TMAX_ROOT for pinned TMAX integration validation")
    root = Path(root_value)
    bindings = load_tmax_bindings(root)
    assert bindings.env_class.config_name == "swerl_vanillux_sandbox"
    assert bindings.call_class.__name__ == "EnvCall"
    assert TMAX_REVISION == "7387d2f9142397a458dc39f0827a2ab0b4c03cda"
    assert _tmax_environment_source_digest(root) == TMAX_ENV_SOURCE_SHA256


@pytest.mark.integration
def test_parquet_prompt_equals_independently_packaged_task_instruction() -> None:
    snapshot_value = os.environ.get("TMAX_SNAPSHOT_DIR")
    root_value = os.environ.get("TMAX_ROOT")
    if not snapshot_value or not root_value:
        pytest.skip("set TMAX_SNAPSHOT_DIR and TMAX_ROOT for artifact agreement validation")

    import pyarrow.parquet as pq

    load_tmax_bindings(Path(root_value))
    from open_instruct.environments.swerl_vanillux_sandbox import render_instance

    snapshot = Path(snapshot_value)
    assert snapshot.name == DATASET_REVISION
    parquet = sorted((snapshot / "data").glob("*.parquet"))[0]
    row = pq.read_table(parquet).slice(0, 1).to_pylist()[0]
    task_id = row["env_config"]["task_id"]
    with tarfile.open(snapshot / "task-data.tar.gz", "r:gz") as archive:
        task_file = archive.extractfile(f"{task_id}/instruction.md")
        assert task_file is not None
        instruction = task_file.read().decode("utf-8").strip()
    assert row["messages"][1]["content"].strip() == render_instance(instruction).strip()


@pytest.mark.integration
def test_pinned_dataset_revision_resolves_to_expected_bytes() -> None:
    snapshot_value = os.environ.get("TMAX_SNAPSHOT_DIR")
    if not snapshot_value:
        pytest.skip("set TMAX_SNAPSHOT_DIR for byte-level dataset validation")
    manifest = validate_snapshot_artifacts(Path(snapshot_value))
    assert manifest == {
        "parquet": [
            {
                "file": "data/train-00000-of-00001.parquet",
                "sha256": EXPECTED_PARQUET_SHA256["train-00000-of-00001.parquet"],
            }
        ],
        "task_data_archive": {
            "file": "task-data.tar.gz",
            "sha256": EXPECTED_TASK_DATA_SHA256,
        },
    }


@pytest.mark.integration
def test_every_dataset_row_has_matching_instruction_setup_and_hidden_test() -> None:
    """Cross-check all 14,601 public rows against the independent task tar."""

    snapshot_value = os.environ.get("TMAX_SNAPSHOT_DIR")
    root_value = os.environ.get("TMAX_ROOT")
    if not snapshot_value or not root_value:
        pytest.skip("set TMAX_SNAPSHOT_DIR and TMAX_ROOT for full artifact agreement validation")

    load_tmax_bindings(Path(root_value))
    from open_instruct.environments.swerl_vanillux_sandbox import render_instance

    snapshot = Path(snapshot_value)
    assert snapshot.name == DATASET_REVISION
    seen: set[str] = set()
    with tarfile.open(snapshot / "task-data.tar.gz", "r:gz") as archive:
        archive_files = {member.name for member in archive.getmembers() if member.isfile()}
        task_ids = {name.split("/", 1)[0] for name in archive_files if name.endswith("/instruction.md")}
        for raw_row in _iter_parquet_rows(snapshot):
            row = normalize_row(raw_row)
            task_id = row["label"]
            assert task_id not in seen
            seen.add(task_id)

            instruction_path = f"{task_id}/instruction.md"
            instruction_file = archive.extractfile(instruction_path)
            assert instruction_file is not None
            instruction = instruction_file.read().decode("utf-8").strip()
            assert row["prompt"][1]["content"].strip() == render_instance(instruction).strip()
            assert f"{task_id}/setup.sh" in archive_files
            assert f"{task_id}/tests/test.sh" in archive_files

    assert seen == task_ids
    assert len(seen) == 14_601


def _load_pinned_tmax_dppo_functions(tmax_root: Path) -> dict[str, object]:
    """Execute only TMAX's two pure DPPO functions, avoiding trainer imports."""

    source = tmax_root / "training" / "open-instruct" / "open_instruct" / "grpo_utils.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    names = {"compute_binary_divergence", "compute_dppo_mask"}
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names]
    assert {node.name for node in nodes} == names
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    namespace: dict[str, object] = {
        "DPPODivergenceType": enum.StrEnum("DPPODivergenceType", {"tv": "tv", "kl": "kl"}),
        "torch": torch,
    }
    exec(compile(module, str(source), "exec"), namespace)
    return namespace


class _FakeCall:
    def __init__(self, *, id: str, name: str, args: dict):
        self.id = id
        self.name = name
        self.args = args


class _FakeBackend:
    def __init__(self, *, stdout: str, exit_code: int = 0):
        self.raw = SimpleNamespace(stdout=stdout, exit_code=exit_code)
        self.commands: list[str] = []

    def run_command(self, command: str):
        self.commands.append(command)
        return self.raw


class _FakeTMaxEnv:
    def __init__(self, result, backend: _FakeBackend):
        self.result = result
        self._backend = backend

    async def step(self, call):
        assert call.name == "bash"
        return self.result


@pytest.mark.anyio
async def test_terminal_reward_requires_raw_grader_evidence() -> None:
    task = TaskSpec("task_001", "registry/tmax:sha")
    missing_backend = _FakeBackend(stdout="", exit_code=1)
    episode = TMaxEpisode(
        task=task,
        env=_FakeTMaxEnv(SimpleNamespace(done=True, reward=0.0), missing_backend),
        call_class=_FakeCall,
        max_steps=4,
    )
    with pytest.raises(RuntimeError, match="did not write"):
        await episode.step("bash", {"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}, 1)

    valid_backend = _FakeBackend(stdout="0.75\n")
    expected = SimpleNamespace(done=True, reward=0.75)
    episode = TMaxEpisode(
        task=task,
        env=_FakeTMaxEnv(expected, valid_backend),
        call_class=_FakeCall,
        max_steps=4,
    )
    assert await episode.step("bash", {"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}, 1) is expected
    assert valid_backend.commands == ["cat /logs/verifier/reward.txt"]


@pytest.mark.anyio
async def test_terminal_reward_rejects_malformed_or_disagreeing_evidence() -> None:
    task = TaskSpec("task_001", "registry/tmax:sha")
    for raw_reward, step_reward, message in (
        ("nan", 0.0, "non-finite"),
        ("not-a-number", 0.0, "malformed"),
        ("0.75", 0.5, "disagree"),
    ):
        episode = TMaxEpisode(
            task=task,
            env=_FakeTMaxEnv(
                SimpleNamespace(done=True, reward=step_reward),
                _FakeBackend(stdout=raw_reward),
            ),
            call_class=_FakeCall,
            max_steps=4,
        )
        with pytest.raises(RuntimeError, match=message):
            await episode.step("bash", {"command": "submit"}, 1)


@pytest.mark.integration
def test_local_binary_tv_mask_matches_pinned_tmax_implementation() -> None:
    root_value = os.environ.get("TMAX_ROOT")
    if not root_value:
        pytest.skip("set TMAX_ROOT for pinned TMAX DPPO equivalence validation")
    root = Path(root_value)
    load_tmax_bindings(root)  # revision and aggregate source hash gate
    upstream = _load_pinned_tmax_dppo_functions(root)
    compute_dppo_mask = upstream["compute_dppo_mask"]

    generator = torch.Generator().manual_seed(20260812)
    for _ in range(32):
        behavior = -8.0 * torch.rand(4, 17, generator=generator)
        current = -8.0 * torch.rand(4, 17, generator=generator)
        advantages = torch.randn(4, 17, generator=generator)
        response_mask = torch.rand(4, 17, generator=generator) > 0.2
        local_mask, local_ratio, local_divergence = binary_tv_mask(
            current,
            behavior,
            advantages,
            response_mask=response_mask,
            threshold=0.1,
        )
        upstream_mask, upstream_divergence = compute_dppo_mask(
            new_logprobs=current,
            behavior_logprobs=behavior,
            advantages=advantages,
            ratio=torch.exp(current - behavior),
            response_mask=response_mask,
            divergence_type="tv",
            divergence_threshold=0.1,
        )
        torch.testing.assert_close(local_mask, upstream_mask, rtol=0, atol=0)
        torch.testing.assert_close(local_ratio, torch.exp(current - behavior), rtol=0, atol=0)
        torch.testing.assert_close(local_divergence, upstream_divergence, rtol=0, atol=0)
