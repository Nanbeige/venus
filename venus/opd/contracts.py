"""Strict, dependency-light contracts for OPD configuration and transport."""

from __future__ import annotations

from enum import Enum
from typing import Any


class OPDFamily(str, Enum):
    TOKEN_DISTILLATION = "token_distillation"
    DISTRIBUTION_MATCHING = "distribution_matching"
    ROLLOUT_POLICY = "rollout_policy"
    GROUP_REWARD = "group_reward"


class SignalTokens(str, Enum):
    STUDENT_SAMPLED = "student_sampled"
    STUDENT_TOPK = "student_topk"
    TEACHER_TOPK = "teacher_topk"
    STUDENT_TEACHER_TOPK = "student_teacher_topk"
    STUDENT_SAMPLED_TEACHER_TOPK = "student_sampled_teacher_topk"
    NONE = "none"


class SupportSelection(str, Enum):
    STUDENT_SAMPLED = "student_sampled"
    INTERSECTION = "intersection"
    TEACHER_TOPK = "teacher_topk"
    TEACHER_NON_OVERLAP = "teacher_non_overlap"
    SYMMETRIC_DIFFERENCE = "symmetric_difference"
    HYBRID = "hybrid"
    NONE = "none"


class SignalApplication(str, Enum):
    ADVANTAGE = "advantage"
    POLICY_LOSS = "policy_loss"
    HYBRID = "hybrid"
    GROUP_REWARD = "group_reward"


class FailurePolicy(str, Enum):
    FAIL_BATCH = "fail_batch"

    @classmethod
    def parse(cls, value: Any) -> FailurePolicy:
        canonical = str(value or cls.FAIL_BATCH.value).strip().lower().replace("-", "_")
        try:
            return cls(canonical)
        except ValueError as exc:
            raise ValueError(
                "OPD signal.failure_policy currently supports only 'fail_batch'; "
                "partial teacher failures must never enter training with missing tensors"
            ) from exc


__all__ = [
    "FailurePolicy",
    "OPDFamily",
    "SignalTokens",
    "SignalApplication",
    "SupportSelection",
]
