"""Immutable six-dimension product schema for Venus Config."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, TypeAlias

Scalar: TypeAlias = str | int | float | bool | None
FrozenValue: TypeAlias = Scalar | tuple["FrozenValue", ...] | Mapping[str, "FrozenValue"]


class FrozenMapping(Mapping[str, FrozenValue]):
    """Small immutable mapping used at validated configuration boundaries."""

    __slots__ = ("_values",)

    def __init__(self, values: Mapping[str, Any] | None = None) -> None:
        items: list[tuple[str, FrozenValue]] = []
        for key, value in (values or {}).items():
            if not isinstance(key, str):
                raise ValueError(f"configuration keys must be strings, got {type(key).__name__}")
            items.append((key, freeze(value)))
        self._values = MappingProxyType(dict(items))

    def __getitem__(self, key: str) -> FrozenValue:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"FrozenMapping({dict(self._values)!r})"


def freeze(value: Any) -> FrozenValue:
    """Recursively copy configuration values into immutable primitives."""
    if isinstance(value, FrozenMapping):
        return value
    if isinstance(value, Mapping):
        return FrozenMapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(f"unsupported configuration value type: {type(value).__name__}")


def thaw(value: FrozenValue) -> Any:
    """Convert immutable configuration values back into JSON/YAML-serializable structures."""
    if isinstance(value, FrozenMapping):
        return {k: thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [thaw(v) for v in value]
    return value


@dataclass(frozen=True)
class TaskConfig:
    dataset: FrozenMapping
    sampling: FrozenMapping = field(default_factory=FrozenMapping)
    reward: FrozenMapping = field(default_factory=FrozenMapping)
    evaluation: tuple[FrozenValue, ...] = ()


@dataclass(frozen=True)
class HarnessConfig:
    name: str | None = None
    workdir: str | None = None
    seed: int = 42
    sandbox: FrozenMapping = field(default_factory=FrozenMapping)
    kwargs: FrozenMapping = field(default_factory=FrozenMapping)
    verifier: FrozenMapping = field(default_factory=FrozenMapping)


@dataclass(frozen=True)
class ModelsConfig:
    actor: FrozenMapping
    teacher: FrozenMapping | None = None
    reference: FrozenMapping | None = None


@dataclass(frozen=True)
class RuntimeConfig:
    working_dir: str = "."
    environment: FrozenMapping = field(default_factory=FrozenMapping)
    timeout_seconds: int | None = None
    sandbox: FrozenMapping = field(default_factory=FrozenMapping)
    observability: FrozenMapping = field(default_factory=FrozenMapping)


@dataclass(frozen=True)
class AlgorithmConfig:
    mode: str = "sync"
    rollout: FrozenMapping = field(default_factory=FrozenMapping)
    update: FrozenMapping = field(default_factory=FrozenMapping)
    optimizer: FrozenMapping = field(default_factory=FrozenMapping)
    advantage: FrozenMapping = field(default_factory=FrozenMapping)
    train_backend: FrozenMapping = field(default_factory=FrozenMapping)
    arguments: FrozenMapping = field(default_factory=FrozenMapping)


@dataclass(frozen=True)
class DeploymentConfig:
    output_dir: str
    resources: FrozenMapping = field(default_factory=FrozenMapping)
    insight: FrozenMapping = field(default_factory=FrozenMapping)
    checkpoint: FrozenMapping = field(default_factory=FrozenMapping)
    slime: FrozenMapping = field(default_factory=FrozenMapping)


@dataclass(frozen=True)
class VenusConfig:
    """Top-level immutable six-dimension Venus configuration."""

    task: TaskConfig
    harness: HarnessConfig
    models: ModelsConfig
    runtime: RuntimeConfig
    algorithm: AlgorithmConfig
    deployment: DeploymentConfig

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": {
                "dataset": thaw(self.task.dataset),
                "sampling": thaw(self.task.sampling),
                "reward": thaw(self.task.reward),
                "evaluation": thaw(self.task.evaluation),
            },
            "harness": {
                "name": self.harness.name,
                "workdir": self.harness.workdir,
                "seed": self.harness.seed,
                "sandbox": thaw(self.harness.sandbox),
                "kwargs": thaw(self.harness.kwargs),
                "verifier": thaw(self.harness.verifier),
            },
            "models": {
                "actor": thaw(self.models.actor),
                "teacher": thaw(self.models.teacher) if self.models.teacher is not None else None,
                "reference": thaw(self.models.reference) if self.models.reference is not None else None,
            },
            "runtime": {
                "working_dir": self.runtime.working_dir,
                "environment": thaw(self.runtime.environment),
                "timeout_seconds": self.runtime.timeout_seconds,
                "sandbox": thaw(self.runtime.sandbox),
                "observability": thaw(self.runtime.observability),
            },
            "algorithm": {
                "mode": self.algorithm.mode,
                "rollout": thaw(self.algorithm.rollout),
                "update": thaw(self.algorithm.update),
                "optimizer": thaw(self.algorithm.optimizer),
                "advantage": thaw(self.algorithm.advantage),
                "train_backend": thaw(self.algorithm.train_backend),
                "arguments": thaw(self.algorithm.arguments),
            },
            "deployment": {
                "output_dir": self.deployment.output_dir,
                "resources": thaw(self.deployment.resources),
                "insight": thaw(self.deployment.insight),
                "checkpoint": thaw(self.deployment.checkpoint),
                "slime": thaw(self.deployment.slime),
            },
        }
