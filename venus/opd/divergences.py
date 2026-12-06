"""Pure OPD mathematics with explicit probability direction and shape contracts."""

from __future__ import annotations

from enum import Enum

import torch


class KLDirection(str, Enum):
    STUDENT_TO_TEACHER = "student_to_teacher"
    TEACHER_TO_STUDENT = "teacher_to_student"


class DistributionNormalization(str, Enum):
    TAIL = "tail"
    NORMALIZE = "normalize"
    TRUNCATE = "truncate"


def _aligned(student: torch.Tensor, teacher: torch.Tensor, *, label: str) -> tuple[torch.Tensor, torch.Tensor]:
    if not torch.is_tensor(student) or not torch.is_tensor(teacher):
        raise TypeError(f"{label} requires tensor inputs")
    if student.shape != teacher.shape:
        raise ValueError(f"{label} shape mismatch: student={tuple(student.shape)}, teacher={tuple(teacher.shape)}")
    if not student.is_floating_point() or not teacher.is_floating_point():
        raise TypeError(f"{label} requires floating-point log probabilities")
    return student, teacher.to(device=student.device, dtype=student.dtype)


def sampled_reverse_kl_reward(student_log_prob: torch.Tensor, teacher_log_prob: torch.Tensor) -> torch.Tensor:
    """Return ``log p_teacher(a) - log p_student(a)`` for ``a ~ p_student``."""

    student, teacher = _aligned(student_log_prob, teacher_log_prob, label="sampled reverse-KL reward")
    if not torch.isfinite(student).all() or not torch.isfinite(teacher).all():
        raise ValueError("sampled reverse-KL reward requires finite log probabilities")
    return teacher - student


def power_reward(
    student_log_prob: torch.Tensor,
    teacher_log_prob: torch.Tensor,
    *,
    alpha: float,
) -> torch.Tensor:
    student, teacher = _aligned(student_log_prob, teacher_log_prob, label="PowerOPD reward")
    if not torch.isfinite(torch.tensor(alpha)) or alpha <= 0:
        raise ValueError(f"PowerOPD alpha must be finite and positive, got {alpha}")
    return teacher.float().exp().pow(alpha) - student.float().exp().pow(alpha)


def reference_corrected_reward(
    student_log_prob: torch.Tensor,
    teacher_log_prob: torch.Tensor,
    reference_log_prob: torch.Tensor,
    *,
    teacher_scale: float,
) -> torch.Tensor:
    student, teacher = _aligned(student_log_prob, teacher_log_prob, label="G-OPD reward")
    if reference_log_prob.shape != student.shape:
        raise ValueError(
            "G-OPD reference shape mismatch: "
            f"student={tuple(student.shape)}, reference={tuple(reference_log_prob.shape)}"
        )
    reference = reference_log_prob.to(device=student.device, dtype=student.dtype)
    return teacher_scale * (teacher - reference) - (student - reference)


def low_variance_reverse_kl(
    student_log_prob: torch.Tensor,
    teacher_log_prob: torch.Tensor,
) -> torch.Tensor:
    """Unbiased low-variance reverse-KL estimator, preserving the input shape."""

    student, teacher = _aligned(student_log_prob, teacher_log_prob, label="low-variance reverse KL")
    log_ratio = student.float() - teacher.float()
    return torch.exp(-log_ratio) - 1.0 + log_ratio


def categorical_kl(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    *,
    direction: KLDirection,
    normalization: DistributionNormalization = DistributionNormalization.TAIL,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute one KL value per token row from aligned candidate log-probs.

    Inputs are ``[..., candidates]``. ``TAIL`` adds the unobserved probability
    mass as a real candidate and retains it when a ragged mask is supplied.
    """

    student, teacher = _aligned(student_log_probs, teacher_log_probs, label="categorical KL")
    if student.ndim < 1:
        raise ValueError("categorical KL requires a candidate dimension")
    valid = (
        torch.ones_like(student, dtype=torch.bool)
        if mask is None
        else mask.to(device=student.device, dtype=torch.bool)
    )
    if valid.shape != student.shape:
        raise ValueError(
            f"categorical KL mask shape mismatch: mask={tuple(valid.shape)}, values={tuple(student.shape)}"
        )
    student = student.float().masked_fill(~valid, float("-inf"))
    teacher = teacher.float().masked_fill(~valid, float("-inf"))

    if normalization == DistributionNormalization.NORMALIZE:
        student, teacher = _normalize_masked(student, teacher, valid)
    elif normalization == DistributionNormalization.TAIL:
        student, teacher = _with_tail(student, teacher, valid)
        valid = torch.cat([valid, torch.ones_like(valid[..., :1])], dim=-1)
    elif normalization != DistributionNormalization.TRUNCATE:
        raise ValueError(f"unsupported distribution normalization {normalization!r}")

    if direction == KLDirection.STUDENT_TO_TEACHER:
        source, target = student, teacher
    elif direction == KLDirection.TEACHER_TO_STUDENT:
        source, target = teacher, student
    else:
        raise ValueError(f"unsupported KL direction {direction!r}")

    probability = source.exp()
    active = valid & (probability > 0)
    log_ratio = torch.where(active, source - target, torch.zeros_like(source))
    terms = probability * log_ratio
    return terms.sum(dim=-1)


def _normalize_masked(
    student: torch.Tensor,
    teacher: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    has_valid = valid.any(dim=-1, keepdim=True)
    neg_inf = torch.full_like(student, float("-inf"))

    def normalize(values: torch.Tensor) -> torch.Tensor:
        safe = torch.where(has_valid, values, torch.zeros_like(values))
        lse = torch.where(has_valid, torch.logsumexp(safe, dim=-1, keepdim=True), torch.zeros_like(values[..., :1]))
        return torch.where(valid, values - lse, neg_inf)

    return normalize(student), normalize(teacher)


def _with_tail(
    student: torch.Tensor,
    teacher: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    has_valid = valid.any(dim=-1, keepdim=True)

    def append_tail(values: torch.Tensor, name: str) -> torch.Tensor:
        safe = torch.where(has_valid, values, torch.zeros_like(values))
        log_mass = torch.logsumexp(safe, dim=-1, keepdim=True)
        if ((log_mass > 1e-5) & has_valid).any():
            raise ValueError(f"{name} candidate probabilities sum to more than one")
        clamped_log_mass = log_mass.clamp(max=-1e-7)
        tail_prob = (-torch.expm1(clamped_log_mass)).clamp_min(1e-7)
        tail = torch.where(has_valid, torch.log(tail_prob), torch.zeros_like(tail_prob))
        return torch.cat([values, tail], dim=-1)

    return append_tail(student, "student"), append_tail(teacher, "teacher")


__all__ = [
    "DistributionNormalization",
    "KLDirection",
    "categorical_kl",
    "low_variance_reverse_kl",
    "power_reward",
    "reference_corrected_reward",
    "sampled_reverse_kl_reward",
]
