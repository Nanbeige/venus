from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from venus.opd.strategy import BaseOPDStrategy, PolicyLossContext, TokenRewardContext, opd_aux_batch_key

_MISSING = object()


class VenusStrategyBase(BaseOPDStrategy):
    """Shared configuration and tensor validation helpers for Venus strategies."""


def config_value(
    config: Mapping[str, Any],
    args: Any,
    *paths: str | Sequence[str],
    legacy: str | Sequence[str] = (),
    default: Any = None,
) -> Any:
    """Read strategy-local JSON first and legacy flat arguments only as fallback."""

    for path in paths:
        keys = (path,) if isinstance(path, str) else tuple(path)
        value: Any = config
        for key in keys:
            if not isinstance(value, Mapping) or key not in value:
                value = _MISSING
                break
            value = value[key]
        if value is not _MISSING:
            return value

    legacy_names = (legacy,) if isinstance(legacy, str) else tuple(legacy)
    for name in legacy_names:
        if hasattr(args, name):
            value = getattr(args, name)
            if value is not None:
                return value
    return default


def require_teacher_log_probs(context: TokenRewardContext) -> list[torch.Tensor]:
    teacher = context.teacher_log_probs
    if teacher is None:
        raise ValueError(f"{context.objective} requires teacher_log_probs.")
    if len(teacher) != len(context.student_log_probs):
        raise ValueError(
            f"{context.objective} teacher/student sample count mismatch: "
            f"teacher={len(teacher)}, student={len(context.student_log_probs)}."
        )

    aligned: list[torch.Tensor] = []
    for index, (student_item, teacher_item) in enumerate(zip(context.student_log_probs, teacher, strict=True)):
        teacher_item = teacher_item.to(device=student_item.device)
        if teacher_item.shape != student_item.shape:
            raise ValueError(
                f"{context.objective} teacher/student token shape mismatch at sample {index}: "
                f"teacher={tuple(teacher_item.shape)}, student={tuple(student_item.shape)}."
            )
        aligned.append(teacher_item)
    return aligned


def aux_values(context: TokenRewardContext, name: str, *, required: bool = True) -> Any:
    key = opd_aux_batch_key(name)
    value = context.rollout_data.get(key)
    if value is None and required:
        raise ValueError(f"{context.objective} requires rollout auxiliary field {name!r} ({key!r}).")
    return value


def require_sample_count(objective: str, name: str, values: Sequence[Any], expected: int) -> None:
    if len(values) != expected:
        raise ValueError(f"{objective} {name} sample count mismatch: got {len(values)}, expected {expected}.")


def sequence_means(context: TokenRewardContext, values: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    return [context.sequence_mean(value, index).detach().reshape(1) for index, value in enumerate(values)]


def metric_mean(values: Sequence[torch.Tensor], *, device: torch.device | int | None = None) -> torch.Tensor:
    if not values:
        return torch.tensor(0.0, device=device)
    scalars = [value.detach().to(dtype=torch.float32).reshape(-1).mean() for value in values]
    return torch.stack(scalars).mean()


def scalar(value: Any) -> float:
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError(f"expected a scalar tensor, got shape {tuple(value.shape)}")
        return float(value.detach().cpu().item())
    return float(value)


def integer(value: Any) -> int:
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError(f"expected a scalar tensor, got shape {tuple(value.shape)}")
        return int(value.detach().cpu().item())
    return int(value)


def require_policy_topk(
    context: PolicyLossContext,
    *,
    student: bool = True,
    teacher: bool = True,
) -> tuple[
    list[torch.Tensor] | None,
    list[torch.Tensor] | None,
    list[torch.Tensor] | None,
    list[torch.Tensor] | None,
]:
    if student and (context.student_topk_ids is None or context.student_topk_log_probs is None):
        raise ValueError(f"{context.objective} requires differentiable student top-k ids and log-probs.")
    if teacher and (context.teacher_topk_ids is None or context.teacher_topk_log_probs is None):
        raise ValueError(f"{context.objective} requires teacher top-k ids and log-probs.")
    return (
        context.student_topk_ids,
        context.student_topk_log_probs,
        context.teacher_topk_ids,
        context.teacher_topk_log_probs,
    )


def require_response_logits(context: PolicyLossContext) -> list[torch.Tensor]:
    if context.response_logits is None:
        raise ValueError(f"{context.objective} requires response-aligned policy logits.")
    return context.response_logits


def reduce_token_losses(context: PolicyLossContext, token_losses: Sequence[torch.Tensor]) -> torch.Tensor:
    if not token_losses:
        return context.logits.sum() * 0.0
    return context.reduce(torch.cat([item.reshape(-1) for item in token_losses], dim=0))


def constant_metric(context: PolicyLossContext, value: float) -> torch.Tensor:
    """Report a constant in the loss reducer's per-micro-batch partial-sum form.

    Policy-loss metrics are summed over micro-batches and divided by the step normalizer, so a
    bare scalar would be logged as value * micro_batches / normalizer instead of value.
    """
    ones = [log_prob.detach().new_ones(log_prob.shape).reshape(-1) for log_prob in context.sampled_log_probs]
    if not ones:
        return context.logits.detach().new_zeros(())
    return context.reduce(torch.cat(ones, dim=0)).detach() * float(value)


def validate_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value}.")


def validate_nonnegative(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value}.")


def validate_no_power_mix(config: Mapping[str, Any], args: Any, objective: str) -> None:
    alpha = float(config_value(config, args, "power_alpha", legacy="opd_power_alpha", default=0.0) or 0.0)
    if alpha != 0.0:
        raise ValueError(f"{objective} cannot be combined with PowerOPD alpha={alpha}; set power_alpha=0.")


def validate_signal_source(args: Any, objective: str, allowed: set[str]) -> str | None:
    """Fail during argument validation when an objective/source pair is impossible."""

    value = getattr(args, "opd_signal_source", None)
    if value in (None, ""):
        return None
    source = str(value).strip().lower()
    if source not in allowed:
        raise ValueError(f"{objective} requires opd_signal_source in {sorted(allowed)}, got {source!r}.")
    return source
