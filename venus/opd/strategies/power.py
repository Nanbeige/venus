"""PowerOPD bounded power-transformation strategy.

Replaces the unbounded reverse-KL log-ratio reward with a bounded, sign-consistent
Box-Cox power reward ``sg[p_T^alpha - p_S^alpha]`` (recovering the log-ratio as
``alpha -> 0``) to prevent high-variance gradient spikes.

Reference:
    Anhao Zhao, Junlong Tong, Yingqi Fan, Ping Nie, Wenjie Li, and Xiaoyu Shen.
    *PowerOPD: Stabilizing On-Policy Distillation with Bounded Power Transformation* (2026).
    https://arxiv.org/abs/2606.17199
"""

from __future__ import annotations

import math

import torch

from venus.opd.divergences import power_reward
from venus.opd.strategy import OPDRequirements, TokenRewardContext, TokenRewardResult

from .base import VenusStrategyBase, config_value, require_teacher_log_probs, sequence_means, validate_positive


class PowerStrategy(VenusStrategyBase):
    def __init__(self, *, objective: str, config=None) -> None:
        super().__init__(objective=objective, config=config)
        self._calibrated_scale: float | None = None

    def _alpha(self, args, config=None) -> float:
        source = self.config if config is None else config
        return float(
            config_value(
                source,
                args,
                "power_alpha",
                "alpha",
                legacy="opd_power_alpha",
                default=1.0,
            )
        )

    def _reward_scale(self, args, config=None) -> float:
        source = self.config if config is None else config
        return float(config_value(source, args, "reward_scale", default=1.0))

    def _calibration(self, config=None) -> dict:
        source = self.config if config is None else config
        value = source.get("calibration", {}) if isinstance(source, dict) else {}
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise TypeError("PowerOPD calibration must be a mapping.")
        return dict(value)

    def requirements(self, args) -> OPDRequirements:
        return OPDRequirements(token_reward=True)

    def validate(self, args) -> None:
        validate_positive(self._alpha(args), "PowerOPD alpha")
        validate_positive(self._reward_scale(args), "PowerOPD reward_scale")
        calibration = self._calibration()
        mode = str(calibration.get("mode", "none") or "none")
        if mode not in {"none", "first_batch_rms"}:
            raise ValueError("PowerOPD calibration.mode must be 'none' or 'first_batch_rms'.")
        for name, default in (("eps", 1e-8), ("min_scale", 1e-3), ("max_scale", 1e3)):
            validate_positive(float(calibration.get(name, default)), f"PowerOPD calibration.{name}")

    def _first_batch_rms_scale(
        self,
        context: TokenRewardContext,
        power_rewards: list[torch.Tensor],
        vanilla_rewards: list[torch.Tensor],
    ) -> float:
        if self._calibrated_scale is not None:
            return self._calibrated_scale

        calibration = self._calibration(context.config)
        eps = float(calibration.get("eps", 1e-8))
        min_scale = float(calibration.get("min_scale", 1e-3))
        max_scale = float(calibration.get("max_scale", 1e3))
        masks = context.rollout_data.get("loss_masks")

        power_sum_sq = 0.0
        vanilla_sum_sq = 0.0
        token_count = 0.0
        for index, (power, vanilla) in enumerate(zip(power_rewards, vanilla_rewards, strict=True)):
            if masks is None:
                mask = torch.ones_like(power, dtype=torch.float32)
            else:
                mask = self._aligned_loss_mask(context, masks[index], index, power, dtype=torch.float32)
                if mask.shape != power.shape:
                    raise ValueError(
                        f"PowerOPD calibration loss-mask shape mismatch at sample {index}: "
                        f"mask={tuple(mask.shape)}, reward={tuple(power.shape)}."
                    )
            power_sum_sq += float(((power.float() * mask) ** 2).sum().detach().cpu())
            vanilla_sum_sq += float(((vanilla.float() * mask) ** 2).sum().detach().cpu())
            token_count += float(mask.sum().detach().cpu())

        gathered = context.gather_objects([(power_sum_sq, vanilla_sum_sq, token_count)])
        global_power_sum_sq = sum(float(item[0]) for item in gathered)
        global_vanilla_sum_sq = sum(float(item[1]) for item in gathered)
        global_token_count = sum(float(item[2]) for item in gathered)
        if global_token_count <= 0:
            raise ValueError("PowerOPD first_batch_rms calibration received no active loss tokens.")

        power_rms = math.sqrt(global_power_sum_sq / global_token_count)
        vanilla_rms = math.sqrt(global_vanilla_sum_sq / global_token_count)
        scale = vanilla_rms / max(power_rms, eps)
        self._calibrated_scale = min(max(scale, min_scale), max_scale)
        return self._calibrated_scale

    @staticmethod
    def _aligned_loss_mask(
        context: TokenRewardContext,
        raw_mask: torch.Tensor,
        index: int,
        target: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        mask = torch.as_tensor(raw_mask, device=target.device, dtype=dtype)
        if mask.shape == target.shape:
            return mask
        total_lengths = context.rollout_data.get("total_lengths")
        response_lengths = context.rollout_data.get("response_lengths")
        if total_lengths is not None and response_lengths is not None and mask.shape[0] == response_lengths[index]:
            try:
                from megatron.core import mpu

                from slime.backends.megatron_utils.cp_utils import slice_log_prob_with_cp

                if mpu.model_parallel_is_initialized() and mpu.get_context_parallel_world_size() > 1:
                    mask = slice_log_prob_with_cp(mask, total_lengths[index], response_lengths[index]).to(
                        device=target.device, dtype=dtype
                    )
            except Exception:
                pass
        return mask

    @classmethod
    def _masked_quantiles(
        cls,
        context: TokenRewardContext,
        rewards: list[torch.Tensor],
        quantile: float,
    ) -> list[torch.Tensor]:
        masks = context.rollout_data.get("loss_masks")
        values = []
        for index, reward in enumerate(rewards):
            active = reward.float().reshape(-1)
            if masks is not None:
                mask = cls._aligned_loss_mask(context, masks[index], index, reward, dtype=torch.bool).reshape(-1)
                if mask.shape != active.shape:
                    raise ValueError(
                        f"PowerOPD metric loss-mask shape mismatch at sample {index}: "
                        f"mask={tuple(masks[index].shape)}, reward={tuple(reward.shape)}."
                    )
                active = active[mask]
            value = torch.quantile(active, quantile) if active.numel() else reward.new_tensor(0.0)
            values.append(value.reshape(1).detach())
        return values

    def compute_token_rewards(self, context: TokenRewardContext) -> TokenRewardResult:
        teacher = require_teacher_log_probs(context)
        alpha = self._alpha(context.args, context.config)
        validate_positive(alpha, "PowerOPD alpha")
        reward_scale = self._reward_scale(context.args, context.config)
        validate_positive(reward_scale, "PowerOPD reward_scale")
        calibration = self._calibration(context.config)
        calibration_mode = str(calibration.get("mode", "none") or "none")
        rewards = []
        vanilla_rewards = []
        for student, teacher_item in zip(context.student_log_probs, teacher, strict=True):
            rewards.append(power_reward(student, teacher_item, alpha=alpha))

            vanilla_rewards.append(teacher_item.to(dtype=student.dtype) - student)

        calibration_scale = 1.0
        if calibration_mode == "first_batch_rms":
            calibration_scale = self._first_batch_rms_scale(context, rewards, vanilla_rewards)
        effective_scale = reward_scale * calibration_scale
        scaled_rewards = [
            reward.to(dtype=student.dtype) * effective_scale
            for reward, student in zip(rewards, context.student_log_probs, strict=True)
        ]
        scale_metrics = [reward.new_tensor([effective_scale], dtype=torch.float32).detach() for reward in rewards]
        return TokenRewardResult(
            token_rewards=scaled_rewards,
            metrics={
                "opd/power/pre_scale_sequence_reward": sequence_means(context, rewards),
                "opd/power/sequence_reward": sequence_means(context, scaled_rewards),
                "opd/power/token_reward_p01": self._masked_quantiles(context, scaled_rewards, 0.01),
                "opd/power/token_reward_p50": self._masked_quantiles(context, scaled_rewards, 0.50),
                "opd/power/token_reward_p99": self._masked_quantiles(context, scaled_rewards, 0.99),
                "opd/power/alpha": alpha,
                "opd/power/reward_scale": scale_metrics,
                # Slime rollout logging accepts numeric values only.  Preserve
                # the calibration state as a scalar rather than emitting the
                # descriptive mode string into the metric stream.
                "opd/power/calibration_enabled": float(calibration_mode != "none"),
            },
        )
