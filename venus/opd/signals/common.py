from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from typing import Any

from venus.opd.observability import opd_trace_span


def config_mapping(args: Any, name: str) -> dict[str, Any]:
    """Return a JSON/dict CLI config as a plain mapping.

    Native custom config loading may expose ``*_config`` values either as a
    decoded mapping or as the original JSON string, so signal code accepts both
    representations.
    """

    value = getattr(args, name, None)
    if value in (None, ""):
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--{name.replace('_', '-')} must be valid JSON: {exc}") from exc
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping or JSON object, got {type(value).__name__}.")
    return dict(value)


def signal_config(args: Any) -> dict[str, Any]:
    return config_mapping(args, "opd_signal_config")


def strategy_config(args: Any) -> dict[str, Any]:
    return config_mapping(args, "opd_strategy_config")


def train_outcome_reward_enabled(args: Any) -> bool:
    """Whether verifier/task reward is part of the training objective.

    The reproducible OPD implementations use the task reward for evaluation
    and diagnostics, while the default training signal is the token-level
    teacher/student log-probability difference.  Mixing RLVR into OPD is a
    separate ablation and must therefore be requested explicitly.
    """

    return bool(signal_config(args).get("train_outcome_reward", False))


def ensure_opd_aux(sample: Any) -> dict[str, Any]:
    aux = getattr(sample, "opd_aux", None)
    if aux is None:
        aux = {}
        sample.opd_aux = aux
    if not isinstance(aux, dict):
        raise TypeError(f"sample.opd_aux must be a dict, got {type(aux).__name__}.")
    return aux


def flatten_samples(samples: Sequence[Any]) -> list[Any]:
    flat: list[Any] = []
    for sample in samples:
        if isinstance(sample, (list, tuple)):
            flat.extend(sample)
        else:
            flat.append(sample)
    return flat


def sample_reward(args: Any, sample: Any) -> float:
    getter = getattr(sample, "get_reward_value", None)
    value = getter(args) if callable(getter) else getattr(sample, "reward", 0.0)
    if value is None:
        return 0.0
    if isinstance(value, Mapping):
        reward_key = getattr(args, "reward_key", None)
        if reward_key is None:
            if len(value) != 1:
                raise ValueError("A dict reward requires args.reward_key when it contains multiple values.")
            value = next(iter(value.values()))
        else:
            value = value[reward_key]
    return float(value)


async def task_reward(args: Any, sample: Any) -> float:
    """Consume the Task-layer outcome already produced during Venus rollout.

    Venus Harness generation executes the configured business verifier before
    returning a training Sample. Re-entering Slime's RM hub here would either
    recurse into the OPD dispatcher or accidentally call the teacher endpoint
    as if it were a scalar reward model.
    """

    with opd_trace_span(args, sample, "opd.task_reward", service_role="reward"):
        config = getattr(args, "venus_config", {}) or {}
        harness = (config.get("harness") or {}).get("name")
        # An omitted Harness is the ordinary native SGLang completion path.
        # It has not run a Venus agent verifier; execute its configured RM here.
        if harness not in (None, "native-completion"):
            return sample_reward(args, sample)

        from slime.rollout.rm_hub import async_rm

        reward_args = copy.copy(args)
        reward_args.custom_rm_path = None
        reward_sample = copy.copy(sample)
        reward_sample.custom_rm_path = None
        return float(await async_rm(reward_args, reward_sample))


def prompt_group_index(sample: Any) -> Any:
    for value in (
        getattr(sample, "group_index", None),
        getattr(sample, "rollout_id", None),
        getattr(sample, "index", None),
    ):
        if value is not None:
            return value
    metadata = getattr(sample, "metadata", None)
    if isinstance(metadata, Mapping):
        for key in ("prompt_group_index", "group_index", "rollout_id", "prompt_id"):
            if metadata.get(key) is not None:
                return metadata[key]
    return None


def attach_outcome_aux(sample: Any, reward: float, *, trajectory_id: Any = None) -> dict[str, Any]:
    aux = ensure_opd_aux(sample)
    aux["outcome_reward"] = float(reward)
    aux["verifier_correct"] = bool(float(reward) > 0.0)
    aux["prompt_group_index"] = prompt_group_index(sample)
    aux["trajectory_id"] = trajectory_id if trajectory_id is not None else getattr(sample, "index", None)
    metadata = getattr(sample, "metadata", None)
    if metadata is None:
        metadata = {}
        sample.metadata = metadata
    if isinstance(metadata, dict):
        metadata["raw_reward"] = float(reward)
        metadata["verifier_correct"] = aux["verifier_correct"]
    return aux


def collect_outcome_rewards(args: Any, samples: Sequence[Any]) -> list[float]:
    rewards: list[float] = []
    for idx, sample in enumerate(samples):
        aux = ensure_opd_aux(sample)
        reward = float(aux["outcome_reward"]) if aux.get("outcome_reward") is not None else sample_reward(args, sample)
        attach_outcome_aux(sample, reward, trajectory_id=getattr(sample, "index", idx))
        rewards.append(reward)
    return rewards


def normalize_training_rewards(
    args: Any,
    raw_rewards: Sequence[float],
    training_rewards: Sequence[float] | None = None,
) -> tuple[list[float], list[float]]:
    import torch

    raw = [float(value) for value in raw_rewards]
    train = raw if training_rewards is None else [float(value) for value in training_rewards]
    if len(raw) != len(train):
        raise ValueError(f"raw/training reward length mismatch: {len(raw)} != {len(train)}")
    if not train:
        return raw, train

    estimator = str(getattr(args, "advantage_estimator", "") or "")
    if estimator not in {"grpo", "gspo", "cispo", "reinforce_plus_plus_baseline"} or not bool(
        getattr(args, "rewards_normalization", False)
    ):
        return raw, train

    rewards = torch.tensor(train, dtype=torch.float32)
    group_size = int(getattr(args, "n_samples_per_prompt", 0) or 0)
    rollout_batch_size = int(getattr(args, "rollout_batch_size", 0) or 0)
    expected = group_size * rollout_batch_size
    if expected > 0 and rewards.numel() == expected:
        rewards = rewards.reshape(-1, group_size)
    elif group_size > 0 and rewards.numel() % group_size == 0:
        rewards = rewards.reshape(-1, group_size)
    else:
        rewards = rewards.reshape(1, -1)

    rewards = rewards - rewards.mean(dim=-1, keepdim=True)
    if estimator in {"grpo", "gspo", "cispo"} and bool(getattr(args, "grpo_std_normalization", False)):
        rewards = rewards / (rewards.std(dim=-1, keepdim=True, unbiased=False) + 1e-6)
    return raw, rewards.flatten().tolist()
