"""Materialize the pinned TMAX candidate set in slime's JSONL format.

The converter deliberately reads only the public parquet columns. Hidden tests
remain in ``task-data.tar.gz`` and are extracted for the sandbox adapter; they
are never copied into a prompt or metadata row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


DATASET_ID = "allenai/tmax-15k-open-instruct"
DATASET_REVISION = "7b090eca98bf351356bc1c64290c5c4a09f2f98c"
EXPECTED_ROWS = 14_601
EXPECTED_ENV = "swerl_vanillux_sandbox"
EXPECTED_PARQUET_SHA256 = {"train-00000-of-00001.parquet": "d84504e4d41f6d7b0f16c9c93b2130fc051b29ffda54d3d366257975e4a3be11"}
EXPECTED_TASK_DATA_SHA256 = "8e0fcfb61ea62ad234423bafa3c2e60cf16239e8be8a072daf950cf64cf7f016"
_EXPECTED_COLUMNS = {"messages", "ground_truth", "dataset", "env_config", "source"}


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Validate one upstream row and return the exact shape slime consumes."""

    if set(row) != _EXPECTED_COLUMNS:
        raise ValueError(f"unexpected TMAX columns: {sorted(set(row) ^ _EXPECTED_COLUMNS)}")

    messages = row["messages"]
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("TMAX row must contain exactly system and user messages")
    normalized_messages: list[dict[str, str]] = []
    for expected_role, message in zip(("system", "user"), messages, strict=True):
        if not isinstance(message, dict) or message.get("role") != expected_role:
            raise ValueError(f"expected {expected_role!r} message")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{expected_role} message is empty")
        normalized_messages.append({"role": expected_role, "content": content})

    env = row["env_config"]
    if not isinstance(env, dict) or env.get("env_name") != EXPECTED_ENV:
        raise ValueError(f"row does not target {EXPECTED_ENV}")
    task_id = env.get("task_id")
    image = env.get("image")
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("env_config.task_id is required")
    if row["ground_truth"] != task_id:
        raise ValueError("ground_truth and env_config.task_id disagree")
    if not isinstance(image, str) or not image:
        raise ValueError("env_config.image is required")

    return {
        "prompt": normalized_messages,
        "label": task_id,
        "metadata": {
            "dataset_id": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "env_name": EXPECTED_ENV,
            "image": image,
            "source": row["source"],
            "task_id": task_id,
        },
    }


def _iter_parquet_rows(snapshot_dir: Path) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - exercised by the CLI
        raise RuntimeError("pyarrow is required to prepare TMAX data") from exc

    parquet_files = sorted((snapshot_dir / "data").glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"no parquet shards under {snapshot_dir / 'data'}")
    for parquet_file in parquet_files:
        for batch in pq.ParquetFile(parquet_file).iter_batches():
            yield from batch.to_pylist()


def write_jsonl(rows: Iterable[dict[str, Any]], output: Path, *, limit: int | None = None) -> int:
    """Atomically write normalized rows and return their count."""

    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    count = 0
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            for row in rows:
                if limit is not None and count >= limit:
                    break
                stream.write(json.dumps(normalize_row(row), ensure_ascii=False, sort_keys=True))
                stream.write("\n")
                count += 1
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def _safe_task_members(archive: tarfile.TarFile, destination: Path) -> list[tarfile.TarInfo]:
    destination = destination.resolve()
    members: list[tarfile.TarInfo] = []
    for member in archive.getmembers():
        target = (destination / member.name).resolve()
        if target != destination and destination not in target.parents:
            raise ValueError(f"unsafe task-data member: {member.name!r}")
        if not (member.isdir() or member.isfile()):
            raise ValueError(f"unsupported task-data member type: {member.name!r}")
        members.append(member)
    return members


def extract_task_data(snapshot_dir: Path, destination: Path) -> None:
    """Extract hidden fixtures without making them part of the prompt JSONL."""

    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {destination}")
    archive_path = snapshot_dir / "task-data.tar.gz"
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    destination.mkdir(parents=True)
    try:
        with tarfile.open(archive_path, mode="r:gz") as archive:
            archive.extractall(destination, members=_safe_task_members(archive, destination))
    except BaseException:
        # The caller chose a new destination, so removing a partial extraction
        # is both bounded and safer than leaving a seemingly complete tree.
        import shutil

        shutil.rmtree(destination)
        raise


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_snapshot_artifacts(snapshot_dir: Path) -> dict[str, Any]:
    """Verify the byte-level inputs at the pinned dataset revision."""

    parquet_files = sorted((snapshot_dir / "data").glob("*.parquet"))
    if {path.name for path in parquet_files} != set(EXPECTED_PARQUET_SHA256):
        raise ValueError("pinned TMAX parquet shard set changed")
    parquet_manifest: list[dict[str, str]] = []
    for path in parquet_files:
        actual = sha256_file(path)
        expected = EXPECTED_PARQUET_SHA256[path.name]
        if actual != expected:
            raise ValueError(f"TMAX parquet hash changed for {path.name}: {actual}")
        parquet_manifest.append({"file": f"data/{path.name}", "sha256": actual})

    task_archive = snapshot_dir / "task-data.tar.gz"
    if not task_archive.is_file():
        raise FileNotFoundError(task_archive)
    task_hash = sha256_file(task_archive)
    if task_hash != EXPECTED_TASK_DATA_SHA256:
        raise ValueError(f"TMAX task-data hash changed: {task_hash}")
    return {
        "parquet": parquet_manifest,
        "task_data_archive": {"file": task_archive.name, "sha256": task_hash},
    }


def prepare(
    output_dir: Path,
    *,
    snapshot_dir: Path | None = None,
    limit: int | None = None,
    extract_tasks: bool = True,
) -> dict[str, Any]:
    """Prepare JSONL, task fixtures, and an immutable manifest."""

    if snapshot_dir is None:
        from huggingface_hub import snapshot_download

        snapshot_dir = Path(snapshot_download(DATASET_ID, repo_type="dataset", revision=DATASET_REVISION))
    snapshot_dir = snapshot_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source_files = validate_snapshot_artifacts(snapshot_dir)

    jsonl_path = output_dir / "candidates.jsonl"
    count = write_jsonl(_iter_parquet_rows(snapshot_dir), jsonl_path, limit=limit)
    if limit is None and count != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} rows at pinned revision, found {count}")

    task_data_path = output_dir / "task_data"
    if extract_tasks:
        extract_task_data(snapshot_dir, task_data_path)

    manifest = {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "jsonl": jsonl_path.name,
        "jsonl_sha256": sha256_file(jsonl_path),
        "rows": count,
        "source_files": source_files,
        "task_data": task_data_path.name if extract_tasks else None,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-extract-tasks", action="store_true")
    args = parser.parse_args()
    manifest = prepare(
        args.output_dir,
        snapshot_dir=args.snapshot_dir,
        limit=args.limit,
        extract_tasks=not args.no_extract_tasks,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
