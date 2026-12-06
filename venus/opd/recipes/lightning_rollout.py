"""Offline rollout loader for Lightning OPD cached teacher trajectories.

Reference:
    Yecheng Wu, Song Han, and Han Cai.
    *Lightning OPD: Efficient Post-Training for Large Reasoning Models with Offline
    On-Policy Distillation* (2026).
    https://arxiv.org/abs/2604.13010
"""

from __future__ import annotations

import logging
import os
from argparse import Namespace
from functools import lru_cache
from typing import Any

from slime.rollout.base_types import RolloutFnTrainOutput
from slime.utils.types import Sample
from venus.opd.recipes.lightning_cache import (
    LightningOPDCache,
    classify_cache_freshness,
    emit_metric_event,
    fingerprint_path,
    sample_from_record,
)
from venus.opd.signals.common import signal_config

logger = logging.getLogger(__name__)


def _cache_path(args: Namespace) -> str:
    configured_cache_dir = signal_config(args).get("cache_dir")
    value = (
        configured_cache_dir
        or getattr(args, "opd_cache_dir", None)
        or getattr(args, "lightning_opd_cache_path", None)
        or getattr(args, "lightning_opd_cache_dir", None)
        or os.environ.get("LIGHTNING_OPD_CACHE_PATH")
        or os.environ.get("LIGHTNING_OPD_CACHE_DIR")
    )
    if not value:
        raise ValueError(
            "Lightning OPD offline rollout requires --opd-cache-dir, "
            "opd_signal_config.cache_dir, or LIGHTNING_OPD_CACHE_{PATH,DIR}."
        )
    return str(value)


def _metrics_path(args: Namespace) -> str | None:
    return (
        signal_config(args).get("metrics_path")
        or getattr(args, "lightning_opd_metrics_path", None)
        or os.environ.get("LIGHTNING_OPD_METRICS_PATH")
    )


def _generation_settings(args: Namespace) -> dict[str, Any]:
    return {
        "temperature": getattr(args, "rollout_temperature", None),
        "top_p": getattr(args, "rollout_top_p", None),
        "top_k": getattr(args, "rollout_top_k", None),
        "max_response_len": getattr(args, "rollout_max_response_len", None),
        "prompt_data": getattr(args, "prompt_data", None),
        "input_key": getattr(args, "input_key", None),
        "label_key": getattr(args, "label_key", None),
        "apply_chat_template": bool(getattr(args, "apply_chat_template", False)),
    }


def _expected_manifest(args: Namespace) -> dict[str, Any]:
    expected: dict[str, Any] = {"generation_settings": _generation_settings(args)}
    config = signal_config(args)

    teacher_path = (
        config.get("teacher_path") or getattr(args, "teacher_hf", None) or os.environ.get("LIGHTNING_OPD_TEACHER_PATH")
    )
    if teacher_path:
        expected["teacher_model_path"] = str(teacher_path)
        expected["teacher_model_fingerprint"] = (
            config.get("teacher_fingerprint")
            or os.environ.get("LIGHTNING_OPD_TEACHER_FINGERPRINT")
            or fingerprint_path(teacher_path)
        )

    student_ref_path = (
        config.get("student_ref_path")
        or getattr(args, "ref_load", None)
        or getattr(args, "load", None)
        or os.environ.get("LIGHTNING_OPD_STUDENT_REF_PATH")
    )
    if student_ref_path:
        expected["student_ref_path"] = str(student_ref_path)
        expected["student_ref_fingerprint"] = (
            config.get("student_ref_fingerprint")
            or os.environ.get("LIGHTNING_OPD_STUDENT_REF_FINGERPRINT")
            or fingerprint_path(student_ref_path)
        )

    return expected


@lru_cache(maxsize=4)
def _load_cache(path: str) -> LightningOPDCache:
    cache = LightningOPDCache.load(path)
    if not cache.records:
        raise ValueError(f"Lightning OPD cache is empty: {path}")
    return cache


def _select_records(cache: LightningOPDCache, rollout_id: int, count: int):
    if count <= 0:
        raise ValueError(f"Offline rollout count must be positive, got {count}.")
    total = len(cache.records)
    start = (int(rollout_id) * count) % total
    return [cache.records[(start + i) % total] for i in range(count)]


def generate_rollout(
    args: Namespace,
    rollout_id: int,
    data_source: Any,
    evaluation: bool = False,
) -> RolloutFnTrainOutput:
    """Replay fixed Lightning OPD cache records as rollout samples.

    The paper's offline OPD training phase samples mini-batches from a fixed
    dataset D_OPD. This rollout function implements that phase without starting
    or querying a teacher server: each returned Sample already contains aligned
    teacher_log_probs from the offline cache.
    """

    if evaluation:
        raise ValueError("venus.lightning_opd_rollout.generate_rollout is for training only.")

    cache_path = _cache_path(args)
    cache = _load_cache(cache_path)
    cache_freshness = classify_cache_freshness(cache.manifest, _expected_manifest(args))
    if cache_freshness != "fresh":
        emit_metric_event(
            _metrics_path(args),
            {
                "event": "cache_freshness_failure",
                "cache_path": cache_path,
                "cache_freshness": cache_freshness,
                "manifest": cache.manifest,
                "expected": _expected_manifest(args),
            },
        )
        raise ValueError(f"Lightning OPD cache is not fresh for this run: {cache_freshness}")

    if cache.manifest.get("teacher_consistency_flag") is False:
        emit_metric_event(
            _metrics_path(args),
            {
                "event": "teacher_consistency_failure",
                "cache_path": cache_path,
                "teacher_consistency_flag": False,
                "sft_teacher_id": cache.manifest.get("sft_teacher_id"),
                "opd_teacher_id": cache.manifest.get("opd_teacher_id"),
            },
        )
        raise ValueError(
            "Lightning OPD cache was built with inconsistent SFT and OPD teachers: "
            f"{cache.manifest.get('sft_teacher_id')} != {cache.manifest.get('opd_teacher_id')}"
        )

    group_size = int(getattr(args, "n_samples_per_prompt", 1) or 1)
    num_groups = int(getattr(args, "rollout_batch_size", 1) or 1)
    count = group_size * num_groups
    records = _select_records(cache, rollout_id, count)

    groups: list[list[Sample]] = []
    cache_hits = 0
    consistency_true = 0
    freshness_counts: dict[str, int] = {}

    for group_idx in range(num_groups):
        group: list[Sample] = []
        for sample_idx in range(group_size):
            offset = group_idx * group_size + sample_idx
            record = records[offset]
            sample = sample_from_record(
                record,
                index=rollout_id * count + offset,
            )
            sample.group_index = group_idx
            lightning_meta = sample.metadata.get("lightning_opd", {})
            cache_hits += int(lightning_meta.get("cache_hit", 0))
            consistency_true += int(bool(lightning_meta.get("teacher_consistency_flag", False)))
            freshness = str(lightning_meta.get("cache_freshness", "missing"))
            freshness_counts[freshness] = freshness_counts.get(freshness, 0) + 1
            group.append(sample)
        groups.append(group)

    metrics = {
        "lightning/cache_records": len(cache.records),
        "lightning/cache_hits": cache_hits,
        "lightning/cache_misses": 0,
        "lightning/cache_hit_rate": cache_hits / max(count, 1),
        "lightning/teacher_calls": 0,
        "lightning/teacher_consistency_rate": consistency_true / max(count, 1),
        "lightning/cache_manifest_fresh": 1,
    }
    for freshness, value in freshness_counts.items():
        metrics[f"lightning/cache_freshness/{freshness}"] = value

    emit_metric_event(
        _metrics_path(args),
        {
            "event": "offline_rollout",
            "rollout_id": rollout_id,
            "cache_path": cache_path,
            "samples": count,
            **metrics,
        },
    )
    logger.info("Lightning OPD offline rollout %s: %s", rollout_id, metrics)
    return RolloutFnTrainOutput(samples=groups, metrics=metrics)


def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    """Augment default rollout logging with Lightning OPD sample metadata."""

    flat_samples: list[Sample] = []
    for item in samples:
        if isinstance(item, list):
            flat_samples.extend(item)
        else:
            flat_samples.append(item)

    if rollout_extra_metrics is None:
        rollout_extra_metrics = {}

    if flat_samples:
        cache_hits = 0
        teacher_calls = 0
        consistency_true = 0
        freshness_counts: dict[str, int] = {}
        for sample in flat_samples:
            meta = (sample.metadata or {}).get("lightning_opd", {})
            cache_hits += int(meta.get("cache_hit", 0))
            teacher_calls += int(meta.get("teacher_calls", 0))
            consistency_true += int(bool(meta.get("teacher_consistency_flag", False)))
            freshness = str(meta.get("cache_freshness", "missing"))
            freshness_counts[freshness] = freshness_counts.get(freshness, 0) + 1

        rollout_extra_metrics["lightning/cache_hits"] = cache_hits
        rollout_extra_metrics["lightning/cache_misses"] = max(len(flat_samples) - cache_hits, 0)
        rollout_extra_metrics["lightning/cache_hit_rate"] = cache_hits / len(flat_samples)
        rollout_extra_metrics["lightning/teacher_calls"] = teacher_calls
        rollout_extra_metrics["lightning/teacher_consistency_rate"] = consistency_true / len(flat_samples)
        for freshness, value in freshness_counts.items():
            rollout_extra_metrics[f"lightning/cache_freshness/{freshness}"] = value

    return False
