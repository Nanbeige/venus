"""Many-Faces On-Policy Distillation strategy.

Computes policy distillation loss directly over teacher top-k token distributions
(supporting reverse-KL, forward-KL, and Jensen-Shannon / hybrid objectives).

Reference:
    Siqi Zhu, Xuyan Ye, Hongyu Lu, Weiye Shi, and Ge Liu.
    *The Many Faces of On-Policy Distillation: Pitfalls, Mechanisms, and Fixes* (2026).
    https://arxiv.org/abs/2605.11182
"""

from __future__ import annotations

import torch

from venus.opd.strategy import OPDRequirements, PolicyLossContext, PolicyLossResult

from .base import (
    VenusStrategyBase,
    config_value,
    constant_metric,
    reduce_token_losses,
    require_policy_topk,
    validate_no_power_mix,
    validate_positive,
    validate_signal_source,
)


class ManyFacesStrategy(VenusStrategyBase):
    """Many Faces Eq. 12 stop-gradient distribution matching on TopK overlap."""

    def requirements(self, args) -> OPDRequirements:
        return OPDRequirements(
            token_reward=False,
            policy_loss=True,
            response_logits=True,
            student_topk=True,
            teacher_topk=True,
        )

    def _stop_gradient_enabled(self, args, config=None) -> bool:
        source = self.config if config is None else config
        return bool(
            config_value(
                source,
                args,
                "stop_gradient_topk",
                legacy=("opd_stop_gradient_topk", "opd_topk_loss_stop_gradient"),
                default=True,
            )
        )

    def _loss_coef(self, args, config=None) -> float:
        source = self.config if config is None else config
        return float(
            config_value(
                source,
                args,
                "topk_loss_coef",
                "loss_coef",
                legacy="opd_topk_loss_coef",
                default=1.0,
            )
        )

    def validate(self, args) -> None:
        if not self._stop_gradient_enabled(args):
            raise ValueError("Many Faces requires the Eq. 12 stop-gradient TopK surrogate.")
        validate_positive(self._loss_coef(args), "Many Faces topk_loss_coef")
        validate_no_power_mix(self.config, args, "Many Faces")
        validate_signal_source(args, "Many Faces", {"self_pi"})

    def compute_policy_loss(self, context: PolicyLossContext) -> PolicyLossResult:
        if not self._stop_gradient_enabled(context.args, context.config):
            raise ValueError("Many Faces requires stop_gradient_topk=true.")

        student_ids, student_log_probs, teacher_ids, teacher_log_probs = require_policy_topk(context)
        assert student_ids is not None and student_log_probs is not None
        assert teacher_ids is not None and teacher_log_probs is not None
        if context.response_logits is None:
            raise ValueError("Many Faces requires response-aligned logits for the differentiable Eq. 12 loss.")

        sample_count = len(student_ids)
        if not (
            len(student_log_probs)
            == len(teacher_ids)
            == len(teacher_log_probs)
            == len(context.response_logits)
            == sample_count
        ):
            raise ValueError("Many Faces teacher/student top-k sample counts must match.")

        token_losses: list[torch.Tensor] = []
        overlap_ratios: list[torch.Tensor] = []
        student_masses: list[torch.Tensor] = []
        teacher_masses: list[torch.Tensor] = []
        for index, (
            student_id,
            student_lp_for_shape,
            teacher_id,
            teacher_lp,
            response_logits,
        ) in enumerate(
            zip(
                student_ids,
                student_log_probs,
                teacher_ids,
                teacher_log_probs,
                context.response_logits,
                strict=True,
            )
        ):
            if student_id.dim() != 2 or student_lp_for_shape.shape != student_id.shape:
                raise ValueError(
                    f"Many Faces student top-k tensors at sample {index} must be aligned [tokens, k]: "
                    f"ids={tuple(student_id.shape)}, log_probs={tuple(student_lp_for_shape.shape)}."
                )
            teacher_id = teacher_id.to(device=response_logits.device, dtype=torch.long)
            teacher_lp = teacher_lp.to(device=response_logits.device, dtype=torch.float32).detach()
            student_id = student_id.to(device=response_logits.device, dtype=torch.long)
            if teacher_id.dim() != 2 or teacher_lp.shape != teacher_id.shape:
                raise ValueError(
                    f"Many Faces teacher top-k tensors at sample {index} must be aligned [tokens, k]: "
                    f"ids={tuple(teacher_id.shape)}, log_probs={tuple(teacher_lp.shape)}."
                )
            if teacher_id.size(0) != student_id.size(0):
                raise ValueError(
                    f"Many Faces top-k response length mismatch at sample {index}: "
                    f"teacher={teacher_id.size(0)}, student={student_id.size(0)}."
                )

            # Match each teacher candidate to the exact student TopK entry.
            matches = teacher_id.unsqueeze(-1) == student_id.unsqueeze(-2)
            overlap = matches.any(dim=-1)
            # TopK values may have been gathered through a non-differentiable TP
            # collective. Re-score the teacher ids from response logits so Eq. 12
            # always has the correct policy gradient; overlap is still defined by
            # the teacher/student TopK ids.
            student_on_teacher = context.score_log_probs_at_ids(response_logits, teacher_id).to(torch.float32)
            if student_on_teacher.shape != teacher_id.shape:
                raise ValueError(
                    "Many Faces score_log_probs_at_ids returned an invalid shape: "
                    f"got {tuple(student_on_teacher.shape)}, expected {tuple(teacher_id.shape)}."
                )
            overlap_f = overlap.to(dtype=torch.float32)
            overlap_count = overlap_f.sum(dim=-1)

            # Paper Eq. 12:
            #   -sum_v p_S(v) [log p_T(v) - stopgrad(log p_S(v))]
            # evaluated on the teacher/student TopK intersection.
            student_probability = student_on_teacher.exp()
            token_loss = -(student_probability * (teacher_lp - student_on_teacher.detach()) * overlap_f).sum(dim=-1)
            token_loss = torch.where(overlap_count > 0, token_loss, torch.zeros_like(token_loss))

            token_losses.append(token_loss)
            overlap_ratios.append((overlap_count / max(teacher_id.size(-1), 1)).detach())
            student_masses.append((student_probability.detach() * overlap_f).sum(dim=-1))
            teacher_masses.append((teacher_lp.exp() * overlap_f).sum(dim=-1).detach())

        raw_loss = reduce_token_losses(context, token_losses)
        coefficient = self._loss_coef(context.args, context.config)
        validate_positive(coefficient, "Many Faces topk_loss_coef")
        public_value = getattr(context.args, "opd_kl_coef", 1.0)
        public_coefficient = 1.0 if public_value is None else float(public_value)
        return PolicyLossResult(
            loss_delta=public_coefficient * coefficient * raw_loss,
            metrics={
                "opd/many_faces/eq12_loss": raw_loss.detach(),
                "opd/many_faces/loss_coef": constant_metric(context, coefficient),
                "opd/many_faces/opd_kl_coef": constant_metric(context, public_coefficient),
                "opd/many_faces/overlap_ratio": context.reduce(torch.cat(overlap_ratios)).detach(),
                "opd/many_faces/student_overlap_mass": context.reduce(torch.cat(student_masses)).detach(),
                "opd/many_faces/teacher_overlap_mass": context.reduce(torch.cat(teacher_masses)).detach(),
            },
        )
