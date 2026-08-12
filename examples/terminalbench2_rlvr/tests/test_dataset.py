from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from examples.terminalbench2_rlvr.dataset import (
    DATASET_ID,
    DATASET_REVISION,
    _safe_task_members,
    normalize_row,
    write_jsonl,
)


def upstream_row() -> dict:
    return {
        "messages": [
            {"role": "system", "content": "Use bash."},
            {"role": "user", "content": "Create /workspace/result."},
        ],
        "ground_truth": "task_001",
        "dataset": "passthrough",
        "env_config": {
            "env_name": "swerl_vanillux_sandbox",
            "image": "registry/tmax:sha",
            "task_id": "task_001",
        },
        "source": "tmax_skill_taxonomy",
    }


def test_normalize_preserves_only_public_prompt_and_routing_fields() -> None:
    converted = normalize_row(upstream_row())
    assert converted == {
        "prompt": [
            {"role": "system", "content": "Use bash."},
            {"role": "user", "content": "Create /workspace/result."},
        ],
        "label": "task_001",
        "metadata": {
            "dataset_id": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "env_name": "swerl_vanillux_sandbox",
            "image": "registry/tmax:sha",
            "source": "tmax_skill_taxonomy",
            "task_id": "task_001",
        },
    }
    serialized = json.dumps(converted)
    assert "test.sh" not in serialized
    assert "setup.sh" not in serialized


@pytest.mark.parametrize(
    "mutation",
    [
        lambda row: row.update(extra="moving schema"),
        lambda row: row["env_config"].update(env_name="other"),
        lambda row: row.update(ground_truth="different"),
        lambda row: row.update(messages=[row["messages"][1]]),
    ],
)
def test_schema_drift_is_a_hard_failure(mutation) -> None:
    row = upstream_row()
    mutation(row)
    with pytest.raises(ValueError):
        normalize_row(row)


def test_jsonl_write_is_deterministic_and_refuses_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "train.jsonl"
    assert write_jsonl([upstream_row(), upstream_row()], output) == 2
    lines = output.read_text().splitlines()
    assert lines[0] == lines[1]
    with pytest.raises(FileExistsError):
        write_jsonl([upstream_row()], output)


def test_task_archive_rejects_path_traversal_and_links(tmp_path: Path) -> None:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        member = tarfile.TarInfo("../grader")
        member.size = 1
        archive.addfile(member, io.BytesIO(b"x"))
    stream.seek(0)
    with tarfile.open(fileobj=stream, mode="r") as archive:
        with pytest.raises(ValueError, match="unsafe"):
            _safe_task_members(archive, tmp_path)
