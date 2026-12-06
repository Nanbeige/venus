from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

_WRITE_LOCK = threading.Lock()


def artifact_dir_from_env(default: str | None = None) -> Path | None:
    value = default or os.environ.get("ROPD_ARTIFACT_DIR")
    if not value:
        return None
    path = Path(value)
    path.mkdir(parents=True, exist_ok=True)
    return path


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(row, ensure_ascii=False, sort_keys=True, default=str)
    with _WRITE_LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(payload)
            f.write("\n")


def now_record() -> dict[str, Any]:
    return {
        "timestamp_unix": time.time(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def write_rubric_record(artifact_dir: Path | None, record: dict[str, Any]) -> None:
    if artifact_dir is None:
        return
    append_jsonl(artifact_dir / "rubrics.jsonl", {**now_record(), **record})


def write_verifier_record(artifact_dir: Path | None, record: dict[str, Any]) -> None:
    if artifact_dir is None:
        return
    append_jsonl(artifact_dir / "verifier_scores.jsonl", {**now_record(), **record})


def write_rollout_record(artifact_dir: Path | None, record: dict[str, Any]) -> None:
    if artifact_dir is None:
        return
    append_jsonl(artifact_dir / "rollout_metrics.jsonl", {**now_record(), **record})


def write_generation_record(artifact_dir: Path | None, record: dict[str, Any]) -> None:
    if artifact_dir is None:
        return
    append_jsonl(artifact_dir / "generation_raw.jsonl", {**now_record(), **record})


def write_failure_record(artifact_dir: Path | None, record: dict[str, Any]) -> None:
    if artifact_dir is None:
        return
    append_jsonl(artifact_dir / "failure_events.jsonl", {**now_record(), **record})
