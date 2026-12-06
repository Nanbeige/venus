from __future__ import annotations

from typing import Any

from .common import collect_outcome_rewards, normalize_training_rewards, signal_config


def post_process_rewards(args: Any, samples: list[Any], **kwargs):
    """Keep verifier outcomes as calibration anchors, not RL rewards by default."""

    del kwargs
    raw_rewards = collect_outcome_rewards(args, samples)
    train_outcome_reward = bool(signal_config(args).get("train_outcome_reward", False))
    training_rewards = raw_rewards if train_outcome_reward else [0.0] * len(raw_rewards)
    return normalize_training_rewards(args, raw_rewards, training_rewards)
