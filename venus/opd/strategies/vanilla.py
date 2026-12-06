"""Vanilla On-Policy Distillation (OPD) strategy.

Assigns each response token the sampled reverse-KL reward ``r_t = log p_teacher(y_t | y_<t) - log p_student(y_t | y_<t)``.

Reference:
    Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos,
    Matthieu Geist, and Olivier Bachem. *On-Policy Distillation of Language Models:
    Learning from Self-Generated Mistakes* (GKD, ICLR 2024).
    https://arxiv.org/abs/2306.13649
"""

from __future__ import annotations

from venus.opd.divergences import sampled_reverse_kl_reward
from venus.opd.strategy import OPDRequirements, TokenRewardContext, TokenRewardResult

from .base import VenusStrategyBase, require_teacher_log_probs, sequence_means


class VanillaStrategy(VenusStrategyBase):
    def requirements(self, args) -> OPDRequirements:
        return OPDRequirements(token_reward=True)

    def compute_token_rewards(self, context: TokenRewardContext) -> TokenRewardResult:
        teacher = require_teacher_log_probs(context)
        rewards = [
            sampled_reverse_kl_reward(student, teacher_item).to(dtype=student.dtype)
            for student, teacher_item in zip(context.student_log_probs, teacher, strict=True)
        ]
        return TokenRewardResult(
            token_rewards=rewards,
            metrics={"opd/vanilla/sequence_reward": sequence_means(context, rewards)},
        )
