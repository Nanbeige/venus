"""Unified On-Policy Distillation (Uni-OPD) strategy.

Balances outcome RL rewards with distillation token rewards via per-prompt
margin calibration so neither signal dominates gradient scale.

Reference:
    Wenjin Hou, Shangpin Peng, Weinong Wang, Zheng Ruan, Yue Zhang, Zhenglin Zhou,
    Mingqi Gao, Yifei Chen, Kaiqi Wang, Hongming Yang, Chengquan Zhang, Zhuotao Tian,
    Han Hu, Yi Yang, Fei Wu, and Hehe Fan.
    *Uni-OPD: Unifying On-Policy Distillation with a Dual-Perspective Recipe* (2026).
    https://arxiv.org/abs/2605.03677
"""

from __future__ import annotations

import math

import torch

from venus.opd.divergences import sampled_reverse_kl_reward
from venus.opd.recipes.uni_opd import TrajectoryRecord, calibrate_margin_by_prompt
from venus.opd.strategy import OPDAuxField, OPDRequirements, TokenRewardContext, TokenRewardResult

from .base import (
    VenusStrategyBase,
    aux_values,
    config_value,
    integer,
    require_sample_count,
    require_teacher_log_probs,
    scalar,
    sequence_means,
    validate_no_power_mix,
)

_CALIBRATION_METHODS = {"none", "shift", "mask"}
_MARGIN_MODES = {"mean", "minmax"}
_SHIFT_DIRECTIONS = {"lift", "suppress", "spread"}


class UniStrategy(VenusStrategyBase):
    def _method(self, args, config=None) -> str:
        source = self.config if config is None else config
        value = str(
            config_value(
                source,
                args,
                ("calibration", "method"),
                "margin_calibration",
                legacy="opd_margin_calibration",
                default="shift",
            )
        ).lower()
        return "shift" if value == "outcome_guided" else value

    def _mode(self, args, config=None) -> str:
        source = self.config if config is None else config
        return str(
            config_value(
                source,
                args,
                ("calibration", "mode"),
                "margin_mode",
                legacy="uni_opd_margin_mode",
                default="mean",
            )
        ).lower()

    def _direction(self, args, config=None) -> str:
        source = self.config if config is None else config
        return str(
            config_value(
                source,
                args,
                ("calibration", "direction"),
                "shift_direction",
                legacy="uni_opd_shift_direction",
                default="spread",
            )
        ).lower()

    def _target_margin(self, args, config=None) -> float:
        source = self.config if config is None else config
        return float(
            config_value(
                source,
                args,
                ("calibration", "target_margin"),
                "target_margin",
                legacy="uni_opd_target_margin",
                default=0.4,
            )
        )

    def _min_retain_ratio(self, args, config=None) -> float:
        source = self.config if config is None else config
        return float(
            config_value(
                source,
                args,
                ("calibration", "min_retain_ratio"),
                "min_retain_ratio",
                legacy="uni_opd_min_retain_ratio",
                default=0.5,
            )
        )

    def _correct_threshold(self, args, config=None) -> float:
        source = self.config if config is None else config
        return float(config_value(source, args, "outcome_correct_threshold", default=0.5))

    def requirements(self, args) -> OPDRequirements:
        return OPDRequirements(
            token_reward=True,
            aux_fields={
                "outcome_reward": OPDAuxField(torch.float32),
                "prompt_group_index": OPDAuxField(torch.int64),
                "trajectory_id": OPDAuxField(torch.int64),
            },
        )

    def validate(self, args) -> None:
        method = self._method(args)
        if method not in _CALIBRATION_METHODS:
            raise ValueError(f"unsupported Uni-OPD calibration method {method!r}.")
        mode = self._mode(args)
        if mode not in _MARGIN_MODES:
            raise ValueError(f"unsupported Uni-OPD margin mode {mode!r}.")
        direction = self._direction(args)
        if direction not in _SHIFT_DIRECTIONS:
            raise ValueError(f"unsupported Uni-OPD shift direction {direction!r}.")
        retain = self._min_retain_ratio(args)
        if not math.isfinite(retain) or not 0.0 <= retain <= 1.0:
            raise ValueError("Uni-OPD min_retain_ratio must be finite and in [0, 1].")
        if not math.isfinite(self._target_margin(args)):
            raise ValueError("Uni-OPD target_margin must be finite.")
        if not math.isfinite(self._correct_threshold(args)):
            raise ValueError("Uni-OPD outcome_correct_threshold must be finite.")
        validate_no_power_mix(self.config, args, "Uni-OPD")

    def compute_token_rewards(self, context: TokenRewardContext) -> TokenRewardResult:
        teacher = require_teacher_log_probs(context)
        vanilla_rewards = [
            sampled_reverse_kl_reward(student, teacher_item).to(dtype=student.dtype)
            for student, teacher_item in zip(context.student_log_probs, teacher, strict=True)
        ]

        # Uni-OPD is outcome guided even when the selected calibration method is
        # `none`; absence of verifier outcomes must never silently recover vanilla.
        outcomes = aux_values(context, "outcome_reward", required=True)
        groups = aux_values(context, "prompt_group_index", required=True)
        trajectory_ids = aux_values(context, "trajectory_id", required=True)
        expected = len(vanilla_rewards)
        require_sample_count(context.objective, "outcome_reward", outcomes, expected)
        require_sample_count(context.objective, "prompt_group_index", groups, expected)
        require_sample_count(context.objective, "trajectory_id", trajectory_ids, expected)
        loss_masks = context.rollout_data.get("loss_masks")
        if loss_masks is not None:
            require_sample_count(context.objective, "loss_masks", loss_masks, expected)

        local_records: list[TrajectoryRecord] = []
        local_ids: list[str | None] = []
        sequence_returns: list[float] = []
        active_samples: list[bool] = []
        threshold = self._correct_threshold(context.args, context.config)
        for index, reward in enumerate(vanilla_rewards):
            active = loss_masks is None or scalar(torch.as_tensor(loss_masks[index], dtype=torch.float32).sum()) > 0
            active_samples.append(active)
            if not active:
                local_ids.append(None)
                sequence_returns.append(0.0)
                continue
            trajectory_id = str(integer(trajectory_ids[index]))
            local_ids.append(trajectory_id)
            sequence_return = scalar(context.sequence_mean(reward, index))
            sequence_returns.append(sequence_return)
            local_records.append(
                TrajectoryRecord(
                    prompt_id=str(integer(groups[index])),
                    trajectory_id=trajectory_id,
                    verifier_correct=scalar(outcomes[index]) >= threshold,
                    sequence_return=sequence_return,
                    response_length=(
                        int(context.rollout_data["response_lengths"][index])
                        if "response_lengths" in context.rollout_data
                        else int(reward.numel())
                    ),
                )
            )

        global_records = context.gather_objects(local_records)
        # Context-parallel ranks intentionally contribute duplicate copies of the
        # same trajectory. Collapse identical copies, but fail if any rank reports
        # conflicting supervision or returns for one trajectory id.
        unique_records: dict[str, TrajectoryRecord] = {}
        for record in global_records:
            previous = unique_records.get(record.trajectory_id)
            if previous is None:
                unique_records[record.trajectory_id] = record
                continue
            consistent = (
                previous.prompt_id == record.prompt_id
                and previous.verifier_correct == record.verifier_correct
                and abs(previous.sequence_return - record.sequence_return) <= 1e-6
            )
            if not consistent:
                raise ValueError(
                    f"Uni-OPD received conflicting CP/DP copies for trajectory_id={record.trajectory_id!r}."
                )
        global_records = list(unique_records.values())

        calibration = calibrate_margin_by_prompt(
            global_records,
            method=self._method(context.args, context.config),
            mode=self._mode(context.args, context.config),
            target_margin=self._target_margin(context.args, context.config),
            shift_direction=self._direction(context.args, context.config),
            min_retain_ratio=self._min_retain_ratio(context.args, context.config),
        )
        calibrated_by_id = {record.trajectory_id: record for record in calibration.trajectories}

        rewards: list[torch.Tensor] = []
        keep_masks: list[torch.Tensor] = []
        deltas: list[torch.Tensor] = []
        for index, (trajectory_id, reward, active) in enumerate(
            zip(local_ids, vanilla_rewards, active_samples, strict=True)
        ):
            if not active:
                rewards.append(torch.zeros_like(reward))
                keep_masks.append(reward.new_tensor([0.0], dtype=torch.float32))
                deltas.append(reward.new_tensor([0.0], dtype=torch.float32))
                continue
            assert trajectory_id is not None
            calibrated = calibrated_by_id.get(trajectory_id)
            if calibrated is None:
                raise ValueError(f"Uni-OPD calibration lost local trajectory_id={trajectory_id!r}.")
            if not calibrated.keep_for_training:
                adjusted = torch.zeros_like(reward)
                keep = 0.0
                delta = -sequence_returns[index]
            else:
                delta = calibrated.active_return - sequence_returns[index]
                # The official Uni-OPD margin calibration shifts the original
                # token-level OPD advantages by one trajectory-level scalar.
                # Preserve token-wise teacher/student credit assignment.
                adjusted = reward + delta
                keep = 1.0
            rewards.append(adjusted)
            keep_masks.append(reward.new_tensor([keep], dtype=torch.float32))
            deltas.append(reward.new_tensor([delta], dtype=torch.float32))

        return TokenRewardResult(
            token_rewards=rewards,
            metrics={
                "opd/uni/sequence_reward": sequence_means(context, rewards),
                "opd/uni/keep_mask": keep_masks,
                "opd/uni/calibration_delta": deltas,
                "opd/uni/comparable_group_count": calibration.comparable_group_count,
                "opd/uni/calibrated_group_count": calibration.calibrated_group_count,
                "opd/uni/masked_count": calibration.masked_count,
                "opd/uni/calibration_strength": calibration.mean_calibration_strength,
                "opd/uni/outcome_margin_before_mean": (
                    0.0 if calibration.mean_margin_before is None else calibration.mean_margin_before
                ),
                "opd/uni/outcome_margin_after_mean": (
                    0.0 if calibration.mean_margin_after is None else calibration.mean_margin_after
                ),
                "opd/uni/order_violation_count_before": calibration.order_violation_count_before,
                "opd/uni/order_violation_count_after": calibration.order_violation_count_after,
            },
        )
