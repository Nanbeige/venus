from __future__ import annotations

from typing import Any

from .common import (
    collect_outcome_rewards,
    ensure_opd_aux,
    normalize_training_rewards,
    task_reward,
    train_outcome_reward_enabled,
)


async def reward_func(args: Any, sample: Any, **kwargs):
    """Collect one live teacher signal for vanilla-like OPD objectives."""

    del kwargs
    from .teacher import attach_teacher_signal, score_teacher

    teacher_signal = await score_teacher(args, sample)
    attach_teacher_signal(sample, teacher_signal)
    reward = await task_reward(args, sample)
    ensure_opd_aux(sample)["outcome_reward"] = reward
    return reward


def post_process_rewards(args: Any, samples: list[Any], **kwargs):
    del kwargs
    raw_rewards = collect_outcome_rewards(args, samples)
    training_rewards = raw_rewards if train_outcome_reward_enabled(args) else [0.0] * len(raw_rewards)
    return normalize_training_rewards(args, raw_rewards, training_rewards)
