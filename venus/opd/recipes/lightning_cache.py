"""Offline teacher-logprob cache format and freshness checks for Lightning OPD.

Reference:
    Yecheng Wu, Song Han, and Han Cai.
    *Lightning OPD: Efficient Post-Training for Large Reasoning Models with Offline
    On-Policy Distillation* (2026).
    https://arxiv.org/abs/2604.13010
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from slime.utils.types import Sample

CACHE_RECORD_FILE = "records.jsonl"
CACHE_MANIFEST_FILE = "manifest.json"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def resolve_cache_records_path(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    if p.suffix == ".jsonl":
        return p
    return p / CACHE_RECORD_FILE


def resolve_manifest_path(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    if p.suffix == ".jsonl":
        return p.with_name(CACHE_MANIFEST_FILE)
    return p / CACHE_MANIFEST_FILE


def fingerprint_path(path: str | os.PathLike[str] | None) -> str:
    """Create a cheap, stable fingerprint from model/tokenizer metadata.

    We deliberately avoid hashing large weight files. The fingerprint includes
    path identity, selected small config files, and file metadata for known model
    artifacts so freshness checks catch accidental model/tokenizer swaps without
    scanning multi-GB checkpoints.
    """

    if not path:
        return "missing"
    p = Path(path)
    payload: dict[str, Any] = {"path": str(p)}
    if not p.exists():
        payload["exists"] = False
        return sha256_text(canonical_json(payload))

    payload["exists"] = True
    if p.is_file():
        stat = p.stat()
        payload["file"] = {"name": p.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if stat.st_size <= 1024 * 1024:
            payload["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        return sha256_text(canonical_json(payload))

    small_files = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "latest_checkpointed_iteration.txt",
    ]
    files: dict[str, Any] = {}
    for name in small_files:
        fp = p / name
        if not fp.exists() or not fp.is_file():
            continue
        stat = fp.stat()
        item: dict[str, Any] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if stat.st_size <= 1024 * 1024:
            item["sha256"] = hashlib.sha256(fp.read_bytes()).hexdigest()
        files[name] = item
    payload["files"] = files

    weight_meta = []
    for pattern in ("*.safetensors", "*.bin", "*.pt", "*.ckpt"):
        for fp in sorted(p.glob(pattern))[:32]:
            stat = fp.stat()
            weight_meta.append({"name": fp.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    payload["weights"] = weight_meta
    return sha256_text(canonical_json(payload))


@dataclass
class CacheRecord:
    cache_key: str
    prompt_id: str
    tokens: list[int]
    response_length: int
    teacher_log_probs: list[float]
    prompt: str = ""
    label: str | None = None
    student_response: str = ""
    finish_reason: str = "completed"
    reward: float | None = None
    rollout_log_probs: list[float] | None = None
    teacher_topk_ids: list[list[int]] | None = None
    teacher_topk_log_probs: list[list[float]] | None = None
    metadata: dict[str, Any] | None = None
    cache_freshness: str = "fresh"
    teacher_consistency_flag: bool = False

    @staticmethod
    def from_mapping(data: Mapping[str, Any]) -> CacheRecord:
        teacher_log_probs = [float(x) for x in data["teacher_log_probs"]]
        response_length = int(data["response_length"])
        if response_length != len(teacher_log_probs):
            raise ValueError(
                f"teacher_log_probs must align with response_length: {len(teacher_log_probs)} != {response_length}"
            )
        topk_ids = data.get("teacher_topk_ids")
        topk_log_probs = data.get("teacher_topk_log_probs")
        if (topk_ids is None) != (topk_log_probs is None):
            raise ValueError("teacher_topk_ids and teacher_topk_log_probs must be present together.")
        if topk_ids is not None and len(topk_ids) != response_length:
            raise ValueError("teacher_topk_ids must align with response_length.")
        if topk_log_probs is not None and len(topk_log_probs) != response_length:
            raise ValueError("teacher_topk_log_probs must align with response_length.")
        return CacheRecord(
            cache_key=str(data["cache_key"]),
            prompt_id=str(data.get("prompt_id", "")),
            tokens=[int(x) for x in data["tokens"]],
            response_length=response_length,
            teacher_log_probs=teacher_log_probs,
            prompt=str(data.get("prompt", "")),
            label=data.get("label"),
            student_response=str(data.get("student_response", data.get("response", ""))),
            finish_reason=str(data.get("finish_reason", "completed")),
            reward=None if data.get("reward") is None else float(data["reward"]),
            rollout_log_probs=(
                None if data.get("rollout_log_probs") is None else [float(x) for x in data["rollout_log_probs"]]
            ),
            teacher_topk_ids=None if topk_ids is None else [[int(x) for x in row] for row in topk_ids],
            teacher_topk_log_probs=(
                None if topk_log_probs is None else [[float(x) for x in row] for row in topk_log_probs]
            ),
            metadata=dict(data.get("metadata") or {}),
            cache_freshness=str(data.get("cache_freshness", "fresh")),
            teacher_consistency_flag=bool(data.get("teacher_consistency_flag", False)),
        )


def sample_from_record(record: CacheRecord, *, index: int | None = None, rollout_id: int | None = None) -> Sample:
    metadata = dict(record.metadata or {})
    metadata.setdefault("lightning_opd", {})
    metadata["lightning_opd"].update(
        {
            "cache_key": record.cache_key,
            "cache_freshness": record.cache_freshness,
            "teacher_consistency_flag": record.teacher_consistency_flag,
            "cache_hit": 1,
            "teacher_calls": 0,
        }
    )
    sample = Sample(
        index=index,
        rollout_id=rollout_id,
        prompt=record.prompt,
        tokens=list(record.tokens),
        response=record.student_response,
        response_length=record.response_length,
        label=record.label,
        reward=0.0 if record.reward is None else record.reward,
        rollout_log_probs=None if record.rollout_log_probs is None else list(record.rollout_log_probs),
        teacher_log_probs=list(record.teacher_log_probs),
        metadata=metadata,
    )
    if record.teacher_topk_ids is not None:
        sample.teacher_topk_ids = [list(row) for row in record.teacher_topk_ids]
    if record.teacher_topk_log_probs is not None:
        sample.teacher_topk_log_probs = [list(row) for row in record.teacher_topk_log_probs]
    if record.finish_reason == Sample.Status.TRUNCATED.value:
        sample.status = Sample.Status.TRUNCATED
    elif record.finish_reason == Sample.Status.ABORTED.value:
        sample.status = Sample.Status.ABORTED
    elif record.finish_reason == Sample.Status.FAILED.value:
        sample.status = Sample.Status.FAILED
    else:
        sample.status = Sample.Status.COMPLETED
    return sample


class LightningOPDCache:
    def __init__(self, records: Iterable[CacheRecord], manifest: Mapping[str, Any] | None = None):
        self.records = list(records)
        self.manifest = dict(manifest or {})

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> LightningOPDCache:
        records_path = resolve_cache_records_path(path)
        if not records_path.exists():
            raise FileNotFoundError(f"Lightning OPD cache records not found: {records_path}")
        records = []
        with records_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(CacheRecord.from_mapping(json.loads(line)))
                except Exception as exc:
                    raise ValueError(f"Invalid Lightning OPD cache record at {records_path}:{line_no}: {exc}") from exc
        manifest_path = resolve_manifest_path(path)
        manifest = {}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return cls(records, manifest)


def classify_cache_freshness(manifest: Mapping[str, Any], expected: Mapping[str, Any]) -> str:
    model_keys = (
        "teacher_model_fingerprint",
        "student_ref_fingerprint",
        "teacher_model_path",
        "student_ref_path",
    )
    for key in model_keys:
        if key in expected and manifest.get(key) != expected.get(key):
            return "stale_model"
    if "generation_settings" in expected and manifest.get("generation_settings") != expected.get(
        "generation_settings"
    ):
        return "stale_settings"
    return "fresh"


def emit_metric_event(path: str | os.PathLike[str] | None, event: Mapping[str, Any]) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(event)
    payload.setdefault("created_at", time.time())
    with p.open("a", encoding="utf-8") as f:
        f.write(canonical_json(payload))
        f.write("\n")
