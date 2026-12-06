"""Trust-Region On-Policy Distillation (TrOPD) strategy.

Restricts reverse-KL updates to teacher-reliable trust regions and handles
outlier/prefix tokens with clipping, masking, or top-k forward KL regularization.

Reference:
    Xingrun Xing, Haoqing Wang, Boyan Gao, Ziheng Li, and Yehui Tang.
    *Trust Region On-Policy Distillation* (2026).
    https://arxiv.org/abs/2606.01249
"""

from __future__ import annotations

import math

import torch

from venus.opd.divergences import DistributionNormalization, KLDirection, categorical_kl, sampled_reverse_kl_reward
from venus.opd.strategy import (
    OPDAuxField,
    OPDRequirements,
    PolicyLossContext,
    PolicyLossResult,
    TokenRewardContext,
    TokenRewardResult,
    opd_aux_batch_key,
)

from .base import (
    VenusStrategyBase,
    aux_values,
    config_value,
    constant_metric,
    metric_mean,
    reduce_token_losses,
    require_policy_topk,
    require_response_logits,
    require_sample_count,
    require_teacher_log_probs,
    sequence_means,
    validate_no_power_mix,
    validate_nonnegative,
)

_ROUTING_MODES = {"bernoulli", "threshold", "expectation"}
_OUTLIER_ACTIONS = {"fkl", "mask", "clip"}


class TrOPDStrategy(VenusStrategyBase):
    def _routing(self, args, config=None) -> str:
        source = self.config if config is None else config
        return str(
            config_value(
                source,
                args,
                ("trust", "routing"),
                "trust_routing",
                legacy="tropd_trust_routing",
                default="bernoulli",
            )
        ).lower()

    def _trust_threshold(self, args, config=None) -> float:
        source = self.config if config is None else config
        return float(
            config_value(
                source,
                args,
                ("trust", "threshold"),
                "trust_threshold",
                legacy=("tropd_trust_threshold", "opd_trust_threshold"),
                default=0.5,
            )
        )

    def _outlier_action(self, args, config=None) -> str:
        source = self.config if config is None else config
        action = str(
            config_value(
                source,
                args,
                ("outlier", "action"),
                "outlier_action",
                legacy=("tropd_outlier_objective", "opd_outlier_action"),
                default="fkl",
            )
        ).lower()
        return "fkl" if action == "forward_kl" else action

    def _fkl_coef(self, args, config=None) -> float:
        source = self.config if config is None else config
        return float(
            config_value(
                source,
                args,
                ("outlier", "fkl_coef"),
                "fkl_coef",
                legacy="tropd_fkl_coef",
                default=1.0,
            )
        )

    def _clip_threshold(self, args, config=None) -> float:
        source = self.config if config is None else config
        return float(
            config_value(
                source,
                args,
                ("outlier", "clip_threshold"),
                "clip_threshold",
                legacy="tropd_clip_threshold",
                default=-5.0,
            )
        )

    def _prefix_beta(self, args, config=None) -> float:
        source = self.config if config is None else config
        return float(
            config_value(
                source,
                args,
                ("teacher_prefix", "beta"),
                "prefix_beta",
                legacy="tropd_prefix_beta",
                default=0.0,
            )
        )

    def _prefix_enabled(self, args, config=None) -> bool:
        source = self.config if config is None else config
        return bool(
            config_value(
                source,
                args,
                ("teacher_prefix", "enabled"),
                "teacher_prefix_enabled",
                default=self._prefix_beta(args, source) > 0,
            )
        )

    def requirements(self, args) -> OPDRequirements:
        action = self._outlier_action(args)
        prefix_enabled = self._prefix_enabled(args)
        fkl_enabled = action == "fkl" and self._fkl_coef(args) > 0
        prefix_loss_enabled = prefix_enabled and self._prefix_beta(args) > 0
        aux_fields = {}
        if prefix_enabled:
            aux_fields["teacher_prefix_mask"] = OPDAuxField(torch.float32, response_aligned=True)
        if prefix_loss_enabled:
            aux_fields["teacher_prefix_token_count"] = OPDAuxField(torch.float32)
        return OPDRequirements(
            token_reward=True,
            policy_loss=fkl_enabled or prefix_loss_enabled,
            response_logits=fkl_enabled,
            teacher_topk=fkl_enabled,
            aux_fields=aux_fields,
            derived_batch_keys=(
                "opd_trust_probability",
                "opd_trust_mask",
                "opd_outlier_mask",
            ),
        )

    def validate(self, args) -> None:
        routing = self._routing(args)
        if routing not in _ROUTING_MODES:
            raise ValueError(f"unsupported TrOPD trust routing {routing!r}; expected {sorted(_ROUTING_MODES)}.")
        threshold = self._trust_threshold(args)
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("TrOPD trust threshold must be finite and in [0, 1].")
        action = self._outlier_action(args)
        if action not in _OUTLIER_ACTIONS:
            raise ValueError(f"unsupported TrOPD outlier action {action!r}; expected {sorted(_OUTLIER_ACTIONS)}.")
        validate_nonnegative(self._fkl_coef(args), "TrOPD fkl_coef")
        validate_nonnegative(self._prefix_beta(args), "TrOPD teacher-prefix beta")
        clip_threshold = self._clip_threshold(args)
        if action == "clip" and (not math.isfinite(clip_threshold) or clip_threshold > 0):
            raise ValueError("TrOPD clip_threshold must be finite and <= 0.")
        validate_no_power_mix(self.config, args, "TrOPD")

    def compute_token_rewards(self, context: TokenRewardContext) -> TokenRewardResult:
        teacher = require_teacher_log_probs(context)
        routing = self._routing(context.args, context.config)
        threshold = self._trust_threshold(context.args, context.config)
        action = self._outlier_action(context.args, context.config)
        prefix_enabled = self._prefix_enabled(context.args, context.config)
        prefix_masks = aux_values(context, "teacher_prefix_mask", required=prefix_enabled)
        if prefix_masks is not None:
            require_sample_count(
                context.objective,
                "teacher_prefix_mask",
                prefix_masks,
                len(context.student_log_probs),
            )

        rewards: list[torch.Tensor] = []
        trust_probabilities: list[torch.Tensor] = []
        trust_masks: list[torch.Tensor] = []
        outlier_masks: list[torch.Tensor] = []
        prefix_metric_masks: list[torch.Tensor] = []
        for index, (student, teacher_item) in enumerate(zip(context.student_log_probs, teacher, strict=True)):
            base_reward = sampled_reverse_kl_reward(student.float(), teacher_item.float())
            trust_probability = base_reward.clamp(max=0).exp()
            if routing == "bernoulli":
                routed_trust = torch.bernoulli(trust_probability)
            elif routing == "threshold":
                routed_trust = (trust_probability >= threshold).to(torch.float32)
            elif routing == "expectation":
                routed_trust = trust_probability
            else:
                raise ValueError(f"unsupported TrOPD trust routing {routing!r}.")

            if prefix_masks is None:
                prefix_mask = torch.zeros_like(base_reward)
            else:
                prefix_mask = prefix_masks[index].to(device=student.device, dtype=torch.float32)
                if prefix_mask.shape != base_reward.shape:
                    raise ValueError(
                        f"TrOPD teacher_prefix_mask shape mismatch at sample {index}: "
                        f"mask={tuple(prefix_mask.shape)}, reward={tuple(base_reward.shape)}."
                    )
                if ((prefix_mask < 0) | (prefix_mask > 1)).any():
                    raise ValueError("TrOPD teacher_prefix_mask values must lie in [0, 1].")

            on_policy_mask = 1.0 - prefix_mask
            trust_mask = routed_trust * on_policy_mask
            outlier_mask = (1.0 - routed_trust) * on_policy_mask
            if action in {"mask", "fkl"}:
                reward = trust_mask * base_reward
            elif action == "clip":
                clipped = base_reward.clamp(min=self._clip_threshold(context.args, context.config))
                reward = trust_mask * base_reward + outlier_mask * clipped
            else:
                raise ValueError(f"unsupported TrOPD outlier action {action!r}.")

            rewards.append(reward)
            trust_probabilities.append((trust_probability * on_policy_mask).detach())
            trust_masks.append(trust_mask.detach())
            outlier_masks.append(outlier_mask.detach())
            prefix_metric_masks.append(prefix_mask.detach())

        derived = {
            "opd_trust_probability": trust_probabilities,
            "opd_trust_mask": trust_masks,
            "opd_outlier_mask": outlier_masks,
        }
        return TokenRewardResult(
            token_rewards=rewards,
            derived_batch=derived,
            metrics={
                "opd/tropd/sequence_reward": sequence_means(context, rewards),
                "opd/tropd/trust_probability": metric_mean(trust_probabilities, device=context.device),
                "opd/tropd/trust_ratio": metric_mean(trust_masks, device=context.device),
                "opd/tropd/outlier_ratio": metric_mean(outlier_masks, device=context.device),
                "opd/tropd/teacher_prefix_ratio": metric_mean(prefix_metric_masks, device=context.device),
            },
        )

    def compute_policy_loss(self, context: PolicyLossContext) -> PolicyLossResult | None:
        action = self._outlier_action(context.args, context.config)
        prefix_enabled = self._prefix_enabled(context.args, context.config)
        fkl_enabled = action == "fkl" and self._fkl_coef(context.args, context.config) > 0
        prefix_loss_enabled = prefix_enabled and self._prefix_beta(context.args, context.config) > 0
        public_value = getattr(context.args, "opd_kl_coef", 1.0)
        public_coefficient = 1.0 if public_value is None else float(public_value)
        validate_nonnegative(public_coefficient, "TrOPD opd_kl_coef")
        losses: list[torch.Tensor] = []
        metrics: dict[str, torch.Tensor] = {}

        if fkl_enabled:
            _, _, teacher_ids, teacher_log_probs = require_policy_topk(context, student=False, teacher=True)
            assert teacher_ids is not None and teacher_log_probs is not None
            response_logits = require_response_logits(context)
            outlier_masks = context.batch.get("opd_outlier_mask")
            if outlier_masks is None:
                raise ValueError("TrOPD teacher-topk FKL requires derived batch key 'opd_outlier_mask'.")
            if not (len(response_logits) == len(teacher_ids) == len(teacher_log_probs) == len(outlier_masks)):
                raise ValueError("TrOPD FKL sample counts must match.")

            fkl_terms: list[torch.Tensor] = []
            for index, (logits_item, teacher_id, teacher_lp, outlier_mask) in enumerate(
                zip(
                    response_logits,
                    teacher_ids,
                    teacher_log_probs,
                    outlier_masks,
                    strict=True,
                )
            ):
                teacher_id = teacher_id.to(device=logits_item.device, dtype=torch.long)
                teacher_lp = teacher_lp.to(device=logits_item.device, dtype=torch.float32).detach()
                student_on_teacher = context.score_log_probs_at_ids(logits_item, teacher_id).to(torch.float32)
                if student_on_teacher.shape != teacher_lp.shape:
                    raise ValueError(
                        f"TrOPD teacher-topk FKL shape mismatch at sample {index}: "
                        f"teacher={tuple(teacher_lp.shape)}, student={tuple(student_on_teacher.shape)}."
                    )
                forward_kl = categorical_kl(
                    student_on_teacher,
                    teacher_lp,
                    direction=KLDirection.TEACHER_TO_STUDENT,
                    normalization=DistributionNormalization.TRUNCATE,
                )
                mask = outlier_mask.to(device=forward_kl.device, dtype=torch.float32)
                if mask.shape != forward_kl.shape:
                    raise ValueError(
                        f"TrOPD outlier mask shape mismatch at sample {index}: "
                        f"mask={tuple(mask.shape)}, fkl={tuple(forward_kl.shape)}."
                    )
                # Keep trust/prefix positions as explicit zeros and use the
                # common response-token reducer. This preserves the frequency
                # of outliers and also applies the batch's base loss mask.
                fkl_terms.append(forward_kl * mask)

            raw_fkl = reduce_token_losses(context, fkl_terms)
            fkl_delta = public_coefficient * self._fkl_coef(context.args, context.config) * raw_fkl
            losses.append(fkl_delta)
            metrics["opd/tropd/outlier_fkl_loss"] = raw_fkl.detach()

        if prefix_loss_enabled:
            prefix_masks = context.batch.get(opd_aux_batch_key("teacher_prefix_mask"))
            prefix_counts = context.batch.get(opd_aux_batch_key("teacher_prefix_token_count"))
            teacher_sampled = context.batch.get("teacher_log_probs")
            if prefix_masks is None or prefix_counts is None or teacher_sampled is None:
                raise ValueError(
                    "TrOPD teacher-prefix sampled FKL requires teacher_prefix_mask, "
                    "teacher_prefix_token_count, and teacher_log_probs."
                )
            if not (len(prefix_masks) == len(prefix_counts) == len(teacher_sampled) == len(context.sampled_log_probs)):
                raise ValueError("TrOPD teacher-prefix sample counts must match.")
            prefix_sample_means: list[torch.Tensor] = []
            for index, (student_lp, teacher_lp, prefix_mask, prefix_count) in enumerate(
                zip(
                    context.sampled_log_probs,
                    teacher_sampled,
                    prefix_masks,
                    prefix_counts,
                    strict=True,
                )
            ):
                teacher_lp = teacher_lp.to(device=student_lp.device, dtype=torch.float32).detach()
                student_lp = student_lp.to(dtype=torch.float32)
                prefix_mask = prefix_mask.to(device=student_lp.device, dtype=torch.float32)
                if teacher_lp.shape != student_lp.shape or prefix_mask.shape != student_lp.shape:
                    raise ValueError(f"TrOPD teacher-prefix tensors are misaligned at sample {index}.")
                prefix_count = torch.as_tensor(prefix_count, device=student_lp.device, dtype=torch.float32)
                if prefix_count.numel() != 1 or not torch.isfinite(prefix_count).all() or prefix_count.item() < 0:
                    raise ValueError(
                        f"TrOPD teacher_prefix_token_count must be one finite non-negative scalar at sample {index}."
                    )
                prefix_term = sampled_reverse_kl_reward(student_lp, teacher_lp)
                prefix_sum = (prefix_term * prefix_mask).sum()
                prefix_sample_means.append(
                    prefix_sum
                    if bool(getattr(context.args, "calculate_per_token_loss", False))
                    else prefix_sum / prefix_count.reshape(()).clamp_min(1)
                )
            raw_prefix = torch.stack(prefix_sample_means).sum() if prefix_sample_means else context.logits.sum() * 0.0
            losses.append(public_coefficient * self._prefix_beta(context.args, context.config) * raw_prefix)
            metrics["opd/tropd/teacher_prefix_sampled_fkl_loss"] = raw_prefix.detach()

        if not losses:
            return None
        total = losses[0]
        for item in losses[1:]:
            total = total + item
        metrics["opd/tropd/opd_kl_coef"] = constant_metric(context, public_coefficient)
        metrics["opd/tropd/aux_loss_delta"] = total.detach()
        return PolicyLossResult(loss_delta=total, metrics=metrics)
