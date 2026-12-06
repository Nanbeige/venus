"""Generalized / Extrapolative OPD (G-OPD / ExOPD) strategy.

Shapes per-token distillation reward using an optional reference anchor:
``r_t = (log p_T - log p_S) + lambda * (log p_T - log p_ref)`` so the student
can extrapolate beyond the teacher along the teacher-vs-base improvement direction.

Reference:
    Wenkai Yang, Weijie Liu, Ruobing Xie, Kai Yang, Saiyong Yang, and Yankai Lin.
    *Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation* (2026).
    https://arxiv.org/abs/2602.12125
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch

from venus.opd.divergences import reference_corrected_reward, sampled_reverse_kl_reward
from venus.opd.strategy import OPDAuxField, OPDRequirements, TokenRewardContext, TokenRewardResult

from .base import (
    VenusStrategyBase,
    aux_values,
    config_value,
    require_sample_count,
    require_teacher_log_probs,
    sequence_means,
    validate_no_power_mix,
    validate_positive,
    validate_signal_source,
)


class GOPDStrategy(VenusStrategyBase):
    def _reward_scale(self, args, config=None) -> float:
        source = self.config if config is None else config
        return float(
            config_value(
                source,
                args,
                "reward_scale",
                "lambda",
                legacy="opd_reward_scale",
                default=1.0,
            )
        )

    def requirements(self, args) -> OPDRequirements:
        reward_scale = self._reward_scale(args)
        aux_fields = {}
        if not math.isclose(reward_scale, 1.0):
            aux_fields["reference_log_probs"] = OPDAuxField(torch.float32, response_aligned=True)
        return OPDRequirements(token_reward=True, aux_fields=aux_fields)

    def validate(self, args) -> None:
        reward_scale = self._reward_scale(args)
        validate_positive(reward_scale, "G-OPD reward_scale/lambda")
        validate_no_power_mix(self.config, args, "G-OPD")
        source = validate_signal_source(args, "G-OPD", {"online_teacher"})
        if source == "online_teacher" and not math.isclose(reward_scale, 1.0):
            signal = getattr(args, "opd_signal_config", {}) or {}
            reference = signal.get("reference", {}) if isinstance(signal, Mapping) else {}
            reference_url = reference.get("url") if isinstance(reference, Mapping) else None
            if not reference_url:
                raise ValueError(
                    "G-OPD with reward_scale/lambda != 1 requires "
                    "opd_signal_config.reference.url (for example GOPD_REFERENCE_URL)."
                )

    def compute_token_rewards(self, context: TokenRewardContext) -> TokenRewardResult:
        teacher = require_teacher_log_probs(context)
        reward_scale = self._reward_scale(context.args, context.config)
        validate_positive(reward_scale, "G-OPD reward_scale/lambda")

        reference = aux_values(
            context,
            "reference_log_probs",
            required=not math.isclose(reward_scale, 1.0),
        )
        if reference is not None:
            require_sample_count(
                context.objective,
                "reference_log_probs",
                reference,
                len(context.student_log_probs),
            )

        rewards = []
        extrapolation_bonuses = []
        for index, (student, teacher_item) in enumerate(zip(context.student_log_probs, teacher, strict=True)):
            if reference is None:
                reward = sampled_reverse_kl_reward(student, teacher_item).to(dtype=student.dtype)
                extrapolation_bonus = torch.zeros_like(reward)
            else:
                reference_item = reference[index].to(device=student.device, dtype=student.dtype)
                if reference_item.shape != student.shape:
                    raise ValueError(
                        f"G-OPD reference/student token shape mismatch at sample {index}: "
                        f"reference={tuple(reference_item.shape)}, student={tuple(student.shape)}."
                    )
                reward = reference_corrected_reward(
                    student,
                    teacher_item,
                    reference_item,
                    teacher_scale=reward_scale,
                )
                extrapolation_bonus = (reward_scale - 1.0) * (teacher_item.to(dtype=student.dtype) - reference_item)
            rewards.append(reward)
            extrapolation_bonuses.append(extrapolation_bonus.detach())

        return TokenRewardResult(
            token_rewards=rewards,
            metrics={
                "opd/gopd/sequence_reward": sequence_means(context, rewards),
                "opd/gopd/extrapolation_bonus": sequence_means(context, extrapolation_bonuses),
                "opd/gopd/reward_scale": reward_scale,
            },
        )
