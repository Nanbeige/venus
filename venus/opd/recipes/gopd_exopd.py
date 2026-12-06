"""Portable G-OPD / ExOPD diagnostics without machine-specific experiment defaults.

Reference:
    Wenkai Yang, Weijie Liu, Ruobing Xie, Kai Yang, Saiyong Yang, and Yankai Lin.
    *Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation* (2026).
    https://arxiv.org/abs/2602.12125
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any


def build_effective_teacher_log_probs(
    teacher_log_probs: Sequence[float],
    reference_log_probs: Sequence[float] | None,
    reward_scale: float,
) -> list[float]:
    teacher = [float(value) for value in teacher_log_probs]
    scale = float(reward_scale)
    if reference_log_probs is None:
        if not math.isclose(scale, 1.0):
            raise ValueError("G-OPD with reward_scale != 1 requires reference log-probs")
        return teacher
    reference = [float(value) for value in reference_log_probs]
    if len(teacher) != len(reference):
        raise ValueError(f"teacher/reference log-prob length mismatch: {len(teacher)} != {len(reference)}")
    return [
        scale * teacher_item + (1.0 - scale) * reference_item
        for teacher_item, reference_item in zip(teacher, reference, strict=True)
    ]


def _stats(values: Sequence[float]) -> dict[str, float | int | None]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return {
        "mean": mean(finite) if finite else None,
        "min": min(finite) if finite else None,
        "max": max(finite) if finite else None,
        "count": len(finite),
        "nan_or_inf_count": len(values) - len(finite),
    }


def reward_kl_decomposition(
    *,
    teacher_log_probs: Sequence[float],
    reference_log_probs: Sequence[float] | None,
    student_log_probs: Sequence[float] | None,
    reward_scale: float,
) -> dict[str, Any]:
    teacher = [float(value) for value in teacher_log_probs]
    reference = None if reference_log_probs is None else [float(value) for value in reference_log_probs]
    effective = build_effective_teacher_log_probs(teacher, reference, reward_scale)
    result: dict[str, Any] = {
        "lambda": float(reward_scale),
        "token_count": len(teacher),
        "teacher_logprob": _stats(teacher),
        "effective_teacher_logprob": _stats(effective),
        "reference_logprob": None if reference is None else _stats(reference),
    }
    if student_log_probs is None:
        return result
    student = [float(value) for value in student_log_probs]
    if len(student) != len(teacher):
        raise ValueError("student/teacher log-prob length mismatch")
    result["student_logprob"] = _stats(student)
    result["gopd_effective_reverse_kl"] = _stats(
        [student_item - effective_item for student_item, effective_item in zip(student, effective, strict=True)]
    )
    if reference is not None:
        raw = [teacher_item - reference_item for teacher_item, reference_item in zip(teacher, reference, strict=True)]
        penalty = [
            student_item - reference_item for student_item, reference_item in zip(student, reference, strict=True)
        ]
        result["raw_reward"] = _stats(raw)
        result["scaled_reward"] = _stats([float(reward_scale) * value for value in raw])
        result["extrapolation_bonus"] = _stats([(float(reward_scale) - 1.0) * value for value in raw])
        result["kl_penalty"] = _stats(penalty)
        result["net_objective"] = _stats(
            [float(reward_scale) * reward - kl for reward, kl in zip(raw, penalty, strict=True)]
        )
    return result


def write_jsonl(path: str | Path | None, row: Mapping[str, Any]) -> None:
    if not path:
        return
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


__all__ = ["build_effective_teacher_log_probs", "reward_kl_decomposition", "write_jsonl"]
