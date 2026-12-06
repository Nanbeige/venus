"""Native, parameter-driven dispatch for every integrated OPD recipe."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Number
from typing import Any

from venus.opd.arguments import OPD_OBJECTIVE_ALIASES
from venus.opd.observability import opd_trace_span
from venus.opd.signals.common import (
    attach_outcome_aux,
    collect_outcome_rewards,
    ensure_opd_aux,
    flatten_samples,
    normalize_training_rewards,
    signal_config,
    strategy_config,
    task_reward,
)


def _objective(args: Any) -> str:
    raw = (
        str(getattr(args, "opd_objective", None) or strategy_config(args).get("objective", "vanilla"))
        .strip()
        .lower()
        .replace("-", "_")
    )
    return OPD_OBJECTIVE_ALIASES.get(raw, raw)


def _signal_source(args: Any) -> str:
    return str(getattr(args, "opd_signal_source", None) or signal_config(args).get("source", "online_teacher")).lower()


def default_generate_rollout(args: Any, rollout_id: int, data_source: Any, evaluation: bool = False):
    from slime.rollout.sglang_rollout import generate_rollout

    return generate_rollout(args, rollout_id, data_source, evaluation=evaluation)


async def default_generate(args: Any, sample: Any, sampling_params: dict[str, Any]):
    from slime.rollout.sglang_rollout import generate

    return await generate(args, sample, sampling_params)


def lightning_generate_rollout(args: Any, rollout_id: int, data_source: Any, evaluation: bool = False):
    from venus.opd.recipes.lightning_rollout import generate_rollout

    return generate_rollout(args, rollout_id, data_source, evaluation=evaluation)


async def generate_with_teacher_prefix(
    args: Any,
    sample: Any,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
):
    from venus.opd.recipes.tropd_rollout import generate_with_teacher_prefix as generate_tropd

    return await generate_tropd(args, sample, sampling_params, evaluation=evaluation)


def lightning_log_rollout_data(
    rollout_id: int,
    args: Any,
    samples: list[Any],
    rollout_extra_metrics: dict[str, Any],
    rollout_time: float,
) -> bool:
    from venus.opd.recipes.lightning_rollout import log_rollout_data

    return log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time)


def _annotate_rollout_id(samples: Any, rollout_id: int) -> Any:
    if isinstance(samples, (list, tuple)):
        for item in samples:
            _annotate_rollout_id(item, rollout_id)
        return samples
    aux = ensure_opd_aux(samples)
    aux["rollout_id"] = int(rollout_id)
    metadata = getattr(samples, "metadata", None)
    if metadata is None:
        metadata = {}
        samples.metadata = metadata
    if isinstance(metadata, dict):
        metadata.setdefault("opd_rollout_id", int(rollout_id))
        metadata.setdefault("tropd_rollout_id", int(rollout_id))
    return samples


class _RolloutTaggedDataSource:
    def __init__(self, data_source: Any, rollout_id: int):
        self._data_source = data_source
        self._rollout_id = rollout_id

    def get_samples(self, num_samples: int):
        return _annotate_rollout_id(self._data_source.get_samples(num_samples), self._rollout_id)

    def __getattr__(self, name: str):
        return getattr(self._data_source, name)


def default_train_generate_rollout(args: Any, rollout_id: int, data_source: Any):
    return default_generate_rollout(
        args,
        rollout_id,
        _RolloutTaggedDataSource(data_source, rollout_id),
        evaluation=False,
    )


ROLLOUT_SOURCE_REGISTRY = {"offline_cache": lightning_generate_rollout}
GENERATE_OBJECTIVE_REGISTRY: dict[str, Any] = {
    "tropd": generate_with_teacher_prefix,
}
ROLLOUT_LOG_SOURCE_REGISTRY: dict[str, Any] = {
    "offline_cache": lightning_log_rollout_data,
}


def _evaluation_args(args: Any) -> Any:
    """Return args for eval rollouts that score with the task reward, never the teacher.

    GenerateState is a process-wide singleton that keeps the args of its first
    construction and later submits training groups with them. Eval runs before the
    first training rollout, so build it from the training args here; otherwise the
    eval copy (custom_rm_path=None) leaks into training and no sample is scored by
    the teacher.
    """
    from slime.rollout.sglang_rollout import GenerateState

    if not getattr(args, "skip_rollout_model_start", False):
        GenerateState(args)
    eval_args = copy.copy(args)
    eval_args.group_rm = False
    eval_args.custom_rm_path = None
    # Eval dataset configs inherit custom_rm_path from the training args, and the
    # per-sample path wins in async_rm; drop the inherited OPD reward so eval does
    # not call the teacher.
    eval_args.eval_datasets = [
        (
            dataclasses.replace(cfg, custom_rm_path=None)
            if getattr(cfg, "custom_rm_path", None) == args.custom_rm_path
            else cfg
        )
        for cfg in getattr(args, "eval_datasets", None) or []
    ]
    return eval_args


def generate_rollout(args: Any, rollout_id: int, data_source: Any, evaluation: bool = False):
    if evaluation:
        return default_generate_rollout(_evaluation_args(args), rollout_id, data_source, evaluation=True)
    adapter = ROLLOUT_SOURCE_REGISTRY.get(_signal_source(args), default_train_generate_rollout)
    return adapter(args, rollout_id, data_source)


async def generate(args: Any, sample: Any, sampling_params: dict[str, Any], evaluation: bool = False):
    if evaluation:
        metadata = getattr(sample, "metadata", None)
        if metadata is None:
            metadata = {}
            sample.metadata = metadata
        if isinstance(metadata, dict):
            metadata["_venus_opd_evaluation"] = True
        return await default_generate(args, sample, sampling_params)
    with opd_trace_span(args, sample, "opd.actor_rollout", service_role="actor"):
        adapter = GENERATE_OBJECTIVE_REGISTRY.get(_objective(args))
        if adapter is not None:
            return await adapter(args, sample, sampling_params, evaluation=False)
        return await default_generate(args, sample, sampling_params)


async def evaluation_reward_func(args: Any, sample: Any, **kwargs):
    del kwargs
    if isinstance(sample, (list, tuple)):
        return await asyncio.gather(*(evaluation_reward_func(args, item) for item in sample))
    return await task_reward(args, sample)


async def _online_reward(args: Any, sample: Any, **kwargs):
    from venus.opd.signals.online import reward_func

    return await reward_func(args, sample, **kwargs)


async def _offline_reward(args: Any, sample: Any, **kwargs):
    from venus.opd.signals.offline import reward_func

    return await reward_func(args, sample, **kwargs)


async def _gopd_reward(args: Any, sample: Any, **kwargs):
    from venus.opd.signals.gopd import reward_func

    return await reward_func(args, sample, **kwargs)


async def _many_faces_reward(args: Any, sample: Any, **kwargs):
    from venus.opd.signals.many_faces import reward_func

    return await reward_func(args, sample, **kwargs)


def _online_post_process(args: Any, samples: list[Any], **kwargs):
    from venus.opd.signals.online import post_process_rewards

    return post_process_rewards(args, samples, **kwargs)


def _offline_post_process(args: Any, samples: list[Any], **kwargs):
    from venus.opd.signals.offline import post_process_rewards

    return post_process_rewards(args, samples, **kwargs)


def _gopd_post_process(args: Any, samples: list[Any], **kwargs):
    from venus.opd.signals.gopd import post_process_rewards

    return post_process_rewards(args, samples, **kwargs)


def _many_faces_post_process(args: Any, samples: list[Any], **kwargs):
    from venus.opd.signals.many_faces import post_process_rewards

    return post_process_rewards(args, samples, **kwargs)


def _uni_post_process(args: Any, samples: list[Any], **kwargs):
    from venus.opd.signals.uni import post_process_rewards

    return post_process_rewards(args, samples, **kwargs)


async def _rubric_reward(args: Any, sample: Any, **kwargs):
    from venus.opd.recipes.ropd_rewards import reward_func

    return await reward_func(args, sample, **kwargs)


def _rubric_post_process(args: Any, samples: list[Any], **kwargs):
    from venus.opd.recipes.ropd_rewards import post_process_rewards

    return post_process_rewards(args, samples, **kwargs)


async def _outcome_reward(args: Any, sample: Any, **kwargs):
    return await evaluation_reward_func(args, sample, **kwargs)


def _outcome_post_process(args: Any, samples: list[Any], **kwargs):
    del kwargs
    raw_rewards = collect_outcome_rewards(args, samples)
    return normalize_training_rewards(args, raw_rewards, raw_rewards)


RewardAdapter = Callable[..., Any]
PostProcessAdapter = Callable[..., Any]


@dataclass(frozen=True)
class SignalAdapter:
    reward: RewardAdapter
    post_process: PostProcessAdapter


SIGNAL_ADAPTERS: dict[tuple[str, str], SignalAdapter] = {
    ("vanilla", "online_teacher"): SignalAdapter(_online_reward, _online_post_process),
    ("vanilla", "offline_cache"): SignalAdapter(_offline_reward, _offline_post_process),
    ("vanilla", "rubric"): SignalAdapter(_rubric_reward, _rubric_post_process),
    ("vanilla", "outcome"): SignalAdapter(_outcome_reward, _outcome_post_process),
    ("power", "online_teacher"): SignalAdapter(_online_reward, _online_post_process),
    ("gopd", "online_teacher"): SignalAdapter(_gopd_reward, _gopd_post_process),
    ("many_faces", "self_pi"): SignalAdapter(_many_faces_reward, _many_faces_post_process),
    ("tropd", "online_teacher"): SignalAdapter(_online_reward, _online_post_process),
    ("uni", "online_teacher"): SignalAdapter(_online_reward, _uni_post_process),
}


def _signal_adapter(args: Any) -> SignalAdapter:
    key = (_objective(args), _signal_source(args))
    adapter = SIGNAL_ADAPTERS.get(key)
    if adapter is None:
        supported = ", ".join(f"{objective}/{source}" for objective, source in sorted(SIGNAL_ADAPTERS))
        raise ValueError(f"unsupported OPD objective/signal source pair {key[0]!r}/{key[1]!r}; supported: {supported}")
    return adapter


async def reward_func(args: Any, sample: Any, **kwargs):
    metadata = getattr(sample, "metadata", None)
    evaluation = bool(kwargs.pop("evaluation", False)) or (
        isinstance(metadata, dict) and metadata.get("_venus_opd_evaluation", False)
    )
    if evaluation:
        return await evaluation_reward_func(args, sample, **kwargs)
    with opd_trace_span(args, sample, "opd.signal_collect", service_role="orchestrator"):
        return await _signal_adapter(args).reward(args, sample, **kwargs)


def _online_balance_config(args: Any) -> dict[str, Any]:
    value = signal_config(args).get("online_balance") or {}
    if isinstance(value, bool):
        return {"enabled": value}
    if not isinstance(value, dict):
        raise TypeError("opd_signal_config.online_balance must be a mapping or boolean.")
    return dict(value)


def _apply_uni_online_balance(args: Any, samples: list[Any], raw_rewards: list[float]) -> None:
    config = _online_balance_config(args)
    if not bool(config.get("enabled", False)):
        return
    from venus.opd.recipes.uni_opd import TrajectoryRecord, apply_online_correctness_balancing, metrics_to_dict

    records = []
    threshold = float(strategy_config(args).get("outcome_correct_threshold", 0.5))
    for idx, (sample, reward) in enumerate(zip(samples, raw_rewards, strict=True)):
        aux = attach_outcome_aux(sample, reward, trajectory_id=getattr(sample, "index", idx))
        aux["verifier_correct"] = float(reward) >= threshold
        if aux.get("prompt_group_index") is None or aux.get("trajectory_id") is None:
            raise ValueError(
                "Uni-OPD online balancing requires prompt_group_index and trajectory_id for every sample."
            )
        records.append(
            TrajectoryRecord(
                prompt_id=str(aux["prompt_group_index"]),
                trajectory_id=str(aux["trajectory_id"]),
                verifier_correct=bool(aux["verifier_correct"]),
                sequence_return=float(aux.get("sequence_return", 0.0) or 0.0),
                response_length=int(getattr(sample, "response_length", 0) or 0),
            )
        )
    balance = apply_online_correctness_balancing(
        records,
        target_correct_ratio=float(config.get("target_correct_ratio", 0.5)),
        tolerance=float(config.get("tolerance", 0.0)),
        scope=str(config.get("scope", "batch")),
        seed=int(config.get("seed", getattr(args, "rollout_seed", 0)) or 0),
    )
    metrics = metrics_to_dict(balance)
    for sample, record in zip(samples, balance.trajectories, strict=True):
        sample.remove_sample = bool(getattr(sample, "remove_sample", False) or not record.keep_for_training)
        aux = ensure_opd_aux(sample)
        aux["online_balance_keep"] = bool(record.keep_for_training)
        aux["online_balance_bucket"] = record.balancing_bucket
        metadata = getattr(sample, "metadata", None)
        if isinstance(metadata, dict):
            metadata["uni_opd_balancing_bucket"] = record.balancing_bucket
            metadata["uni_opd_removed_by_online_balance"] = not record.keep_for_training
            metadata.update({key.replace("/", "_"): value for key, value in metrics.items()})


def _no_post_process_modifier(args: Any, samples: list[Any], raw_rewards: list[float]) -> None:
    del args, samples, raw_rewards


POST_PROCESS_MODIFIER_REGISTRY = {"uni": _apply_uni_online_balance}


def post_process_rewards(args: Any, samples: list[Any], **kwargs):
    flat_samples = flatten_samples(samples)
    objective = _objective(args)
    with opd_trace_span(args, flat_samples, "opd.signal_postprocess", service_role="orchestrator"):
        raw_rewards, rewards = _signal_adapter(args).post_process(args, flat_samples, **kwargs)
        modifier = POST_PROCESS_MODIFIER_REGISTRY.get(objective, _no_post_process_modifier)
        modifier(args, flat_samples, [float(value) for value in raw_rewards])
        return raw_rewards, rewards


def _opd_rollout_metrics(args: Any, samples: list[Any]) -> dict[str, float]:
    objective = _objective(args)
    metrics: dict[str, list[float]] = {}
    for sample in flatten_samples(samples):
        aux = getattr(sample, "opd_aux", None)
        if not isinstance(aux, dict):
            continue
        for key, value in aux.items():
            if isinstance(value, Number):
                metrics.setdefault(str(key), []).append(float(value))
    return {f"opd/{objective}/{key}": sum(values) / len(values) for key, values in metrics.items() if values}


def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    if rollout_extra_metrics is not None:
        rollout_extra_metrics.update(_opd_rollout_metrics(args, samples))
    adapter = ROLLOUT_LOG_SOURCE_REGISTRY.get(_signal_source(args))
    if adapter is None:
        return False
    return adapter(rollout_id, args, samples, rollout_extra_metrics, rollout_time)


__all__ = [
    "GENERATE_OBJECTIVE_REGISTRY",
    "POST_PROCESS_MODIFIER_REGISTRY",
    "ROLLOUT_SOURCE_REGISTRY",
    "SIGNAL_ADAPTERS",
    "SignalAdapter",
    "default_generate",
    "default_generate_rollout",
    "evaluation_reward_func",
    "generate",
    "generate_rollout",
    "log_rollout_data",
    "post_process_rewards",
    "reward_func",
]
