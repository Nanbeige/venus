from __future__ import annotations

import json
from argparse import Namespace
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Protocol, runtime_checkable

import torch

from slime.utils.misc import load_function

OPD_AUX_PREFIX = "opd_aux_"
DEFAULT_OPD_STRATEGY_PATH = "venus.opd.registry.create_strategy"


def parse_json_object(value: str | Mapping[str, Any] | None) -> dict[str, Any]:
    """Parse one CLI JSON object while also accepting already-decoded mappings."""

    if value is None or value == "":
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"expected a JSON object, got invalid JSON: {value!r}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"expected a JSON object, got {type(parsed).__name__}")
    return parsed


def _torch_dtype(value: torch.dtype | str) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    name = str(value).strip().lower().removeprefix("torch.")
    aliases = {
        "float": "float32",
        "half": "float16",
        "long": "int64",
        "int": "int32",
        "bool": "bool",
    }
    name = aliases.get(name, name)
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unsupported OPD aux dtype: {value!r}")
    return dtype


def opd_aux_batch_key(name: str) -> str:
    if not isinstance(name, str) or not name or name.startswith(OPD_AUX_PREFIX):
        raise ValueError(f"OPD aux field names must be non-empty and omit the {OPD_AUX_PREFIX!r} prefix: {name!r}")
    if not name.replace("_", "").isalnum():
        raise ValueError(f"OPD aux field names may contain only letters, digits, and underscores: {name!r}")
    return f"{OPD_AUX_PREFIX}{name}"


@dataclass(frozen=True)
class OPDAuxField:
    dtype: torch.dtype | str
    response_aligned: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _torch_dtype(self.dtype))


@dataclass(frozen=True)
class OPDRequirements:
    token_reward: bool = False
    policy_loss: bool = False
    response_logits: bool = False
    student_topk: bool = False
    teacher_topk: bool = False
    aux_fields: Mapping[str, OPDAuxField] = field(default_factory=dict)
    derived_batch_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        normalized_aux = {}
        for name, spec in self.aux_fields.items():
            opd_aux_batch_key(name)
            if not isinstance(spec, OPDAuxField):
                raise TypeError(f"OPD aux field {name!r} must be OPDAuxField, got {type(spec).__name__}")
            normalized_aux[name] = spec
        object.__setattr__(self, "aux_fields", normalized_aux)

        normalized_derived = tuple(self.derived_batch_keys)
        for key in normalized_derived:
            if not isinstance(key, str) or not key:
                raise ValueError(f"derived OPD batch keys must be non-empty strings, got {key!r}")
            if key.startswith(OPD_AUX_PREFIX):
                raise ValueError(f"derived OPD batch key {key!r} collides with reserved aux prefix")
        if len(set(normalized_derived)) != len(normalized_derived):
            raise ValueError("derived OPD batch keys must be unique")
        if normalized_derived and not self.token_reward:
            raise ValueError("derived OPD batch keys require token_reward=True")
        object.__setattr__(self, "derived_batch_keys", normalized_derived)

    @property
    def aux_batch_keys(self) -> tuple[str, ...]:
        return tuple(opd_aux_batch_key(name) for name in self.aux_fields)


SequenceMean = Callable[[torch.Tensor, int], torch.Tensor]
GatherObjects = Callable[[list[Any]], list[Any]]
ScoreLogProbsAtIds = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
LossReducer = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class TokenRewardContext:
    args: Namespace
    objective: str
    config: Mapping[str, Any]
    rollout_data: MutableMapping[str, Any]
    student_log_probs: list[torch.Tensor]
    teacher_log_probs: list[torch.Tensor] | None
    device: torch.device | int
    sequence_mean: SequenceMean
    gather_objects: GatherObjects


@dataclass
class TokenRewardResult:
    token_rewards: list[torch.Tensor]
    metrics: Mapping[str, Any] = field(default_factory=dict)
    derived_batch: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class PolicyLossContext:
    args: Namespace
    objective: str
    config: Mapping[str, Any]
    batch: Mapping[str, Any]
    logits: torch.Tensor
    sampled_log_probs: list[torch.Tensor]
    response_logits: list[torch.Tensor] | None
    student_topk_ids: list[torch.Tensor] | None
    student_topk_log_probs: list[torch.Tensor] | None
    teacher_topk_ids: list[torch.Tensor] | None
    teacher_topk_log_probs: list[torch.Tensor] | None
    reduce: LossReducer
    score_log_probs_at_ids: ScoreLogProbsAtIds


@dataclass
class PolicyLossResult:
    loss_delta: torch.Tensor | None = None
    metrics: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class OPDStrategy(Protocol):
    def requirements(self, args: Namespace) -> OPDRequirements: ...

    def validate(self, args: Namespace) -> None: ...

    def compute_token_rewards(self, context: TokenRewardContext) -> TokenRewardResult | None: ...

    def compute_policy_loss(self, context: PolicyLossContext) -> PolicyLossResult | None: ...


class BaseOPDStrategy:
    """Convenience base class for external strategies with no-op hooks."""

    def __init__(self, *, objective: str, config: Mapping[str, Any] | None = None) -> None:
        self.objective = objective
        self.config = dict(config or {})

    def requirements(self, args: Namespace) -> OPDRequirements:
        return OPDRequirements()

    def validate(self, args: Namespace) -> None:
        return None

    def compute_token_rewards(self, context: TokenRewardContext) -> TokenRewardResult | None:
        return None

    def compute_policy_loss(self, context: PolicyLossContext) -> PolicyLossResult | None:
        return None


def _canonical_config(config: Mapping[str, Any] | str | None) -> tuple[dict[str, Any], str]:
    decoded = parse_json_object(config)
    try:
        encoded = json.dumps(decoded, sort_keys=True, separators=(",", ":"))
    except TypeError as exc:
        raise ValueError("--opd-strategy-config must contain only JSON-serializable values") from exc
    return decoded, encoded


def _assert_strategy(strategy: Any, path: str) -> OPDStrategy:
    required_methods = ("requirements", "validate", "compute_token_rewards", "compute_policy_loss")
    missing = [name for name in required_methods if not callable(getattr(strategy, name, None))]
    if missing:
        raise TypeError(f"OPD strategy factory {path!r} returned an invalid object; missing methods: {missing}")
    return strategy


@cache
def _load_strategy_cached(path: str, objective: str, config_json: str) -> OPDStrategy:
    config = json.loads(config_json)
    factory = load_function(path)
    strategy = factory(objective=objective, config=config)
    return _assert_strategy(strategy, path)


def clear_opd_strategy_cache() -> None:
    _load_strategy_cached.cache_clear()


def get_opd_strategy(args: Namespace) -> OPDStrategy:
    objective = str(getattr(args, "opd_objective", "vanilla") or "vanilla")
    path = str(getattr(args, "opd_strategy_path", "") or "") or DEFAULT_OPD_STRATEGY_PATH
    _, config_json = _canonical_config(getattr(args, "opd_strategy_config", None))
    return _load_strategy_cached(path, objective, config_json)


def get_opd_requirements(args: Namespace) -> OPDRequirements:
    if not bool(getattr(args, "use_opd", False)):
        return OPDRequirements()
    requirements = get_opd_strategy(args).requirements(args)
    if not isinstance(requirements, OPDRequirements):
        raise TypeError(f"OPD strategy requirements() must return OPDRequirements, got {type(requirements).__name__}")
    return requirements


def validate_opd_strategy(args: Namespace) -> OPDRequirements:
    strategy = get_opd_strategy(args)
    strategy.validate(args)
    requirements = get_opd_requirements(args)
    monitor_topk = int(getattr(args, "opd_monitor_topk", 0) or 0)
    if (requirements.student_topk or requirements.teacher_topk) and monitor_topk <= 0:
        raise ValueError("OPD strategy requires top-k distributions; set --opd-monitor-topk > 0.")
    return requirements


TEACHER_TOPK_BATCH_KEYS = ("teacher_topk_ids", "teacher_topk_log_probs")


def _all_or_none(name: str, values: Sequence[Any]) -> bool:
    present = sum(value is not None for value in values)
    if present not in (0, len(values)):
        raise ValueError(
            f"OPD field {name!r} is set on {present}/{len(values)} samples; it must be set on all or none."
        )
    return present > 0


def opd_train_data(args: Namespace, samples: Sequence[Any]) -> dict[str, list[Any]]:
    """Copy rollout-side OPD signals that live outside Sample fields into train data.

    Teacher top-k distributions come from ``sample.teacher_topk_*``; declared aux
    fields come from ``sample.opd_aux[name]`` and are stored as ``opd_aux_<name>``.
    """

    requirements = get_opd_requirements(args)
    train_data: dict[str, list[Any]] = {}
    if requirements.teacher_topk:
        for key in TEACHER_TOPK_BATCH_KEYS:
            values = [getattr(sample, key, None) for sample in samples]
            if _all_or_none(key, values):
                train_data[key] = values
    for name, spec in requirements.aux_fields.items():
        values = [(getattr(sample, "opd_aux", None) or {}).get(name) for sample in samples]
        if not _all_or_none(opd_aux_batch_key(name), values):
            continue
        for index, (sample, value) in enumerate(zip(samples, values, strict=True)):
            tensor = torch.as_tensor(value)
            if spec.response_aligned:
                if tensor.ndim < 1 or tensor.shape[0] != sample.response_length:
                    raise ValueError(
                        f"OPD aux field {name!r} at sample {index} has shape {tuple(tensor.shape)}, "
                        f"expected leading dimension {sample.response_length}."
                    )
            elif tensor.numel() != 1:
                raise ValueError(f"OPD aux field {name!r} at sample {index} has {tensor.numel()} values, expected 1.")
        train_data[opd_aux_batch_key(name)] = values
    return train_data


def opd_batch_keys(args: Namespace) -> list[str]:
    """Per-sample OPD keys the training micro-batch must carry for the active strategy."""

    requirements = get_opd_requirements(args)
    keys = list(TEACHER_TOPK_BATCH_KEYS) if requirements.teacher_topk else []
    return [*keys, *requirements.aux_batch_keys, *requirements.derived_batch_keys]


# Stable aliases used by external strategy packages during the plugin rollout.
OPDStrategyBase = BaseOPDStrategy
OPDTokenRewardContext = TokenRewardContext
OPDTokenRewardResult = TokenRewardResult
OPDPolicyLossContext = PolicyLossContext
OPDPolicyLossResult = PolicyLossResult


def opd_metrics_as_sample_fields(
    metrics: Mapping[str, Any], num_samples: int, device: torch.device | int | None = None
) -> dict[str, list[torch.Tensor]]:
    """Turn a strategy's token-reward metrics into per-sample ``(1,)`` fields for ``log_rollout_data``."""

    def as_value(value: Any) -> torch.Tensor:
        return torch.as_tensor(value).detach().to(device=device, dtype=torch.float32).reshape(-1).mean().reshape(1)

    fields: dict[str, list[torch.Tensor]] = {}
    for key, value in metrics.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)) and len(value) == num_samples:
            fields[key] = [as_value(item) for item in value]
            continue
        if isinstance(value, (list, tuple)):
            if not value:
                continue
            value = torch.cat([as_value(item) for item in value]).mean()
        fields[key] = [as_value(value)] * num_samples
    return fields
