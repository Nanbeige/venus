from __future__ import annotations

from typing import Any

from .common import collect_outcome_rewards, normalize_training_rewards, sample_reward, train_outcome_reward_enabled


async def reward_func(args: Any, sample: Any, **kwargs) -> float:
    """Return the reward already stored in a fixed Lightning cache record."""

    del kwargs
    if getattr(sample, "teacher_log_probs", None) is None:
        raise ValueError("Offline OPD samples must already contain teacher_log_probs.")
    return sample_reward(args, sample)


def post_process_rewards(args: Any, samples: list[Any], **kwargs):
    del kwargs
    for sample in samples:
        if getattr(sample, "teacher_log_probs", None) is None:
            raise ValueError("Offline OPD samples must already contain teacher_log_probs.")
    raw_rewards = collect_outcome_rewards(args, samples)
    training_rewards = raw_rewards if train_outcome_reward_enabled(args) else [0.0] * len(raw_rewards)
    return normalize_training_rewards(args, raw_rewards, training_rewards)
