"""Dependency-light schema for the eight V1 Harness lifecycle hooks."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

HOOK_PHASES = (
    "before_sandbox_create",
    "after_sandbox_ready",
    "prepare_workspace",
    "before_harness_install",
    "prepare_harness_run",
    "after_harness_run",
    "before_sandbox_destroy",
    "after_sandbox_destroy",
)
HOOK_PHASE_SET = frozenset(HOOK_PHASES)
DEFAULT_HOOKS = {"prepare_workspace": "venus.harness.harness_hooks.default_prepare_workspace"}
_IMPORT_PATH = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")


@dataclass(frozen=True)
class HookSpec:
    path: str
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kwargs", MappingProxyType(copy.deepcopy(dict(self.kwargs))))


def _parse_hook_entry(value: Any, label: str) -> tuple[str, dict[str, Any]]:
    if isinstance(value, str):
        path, kwargs = value.strip(), {}
    elif isinstance(value, Mapping):
        unknown = sorted(set(value).difference({"path", "kwargs"}))
        if unknown:
            raise ValueError(f"unknown {label} fields: {', '.join(unknown)}")
        path = str(value.get("path") or "").strip()
        raw_kwargs = value.get("kwargs", {})
        if not isinstance(raw_kwargs, Mapping):
            raise ValueError(f"{label}.kwargs must be a mapping")
        kwargs = copy.deepcopy(dict(raw_kwargs))
    else:
        raise ValueError(f"{label} must be an import path or mapping")
    if not _IMPORT_PATH.fullmatch(path):
        raise ValueError(f"{label}.path must be a dotted Python import path")
    return path, kwargs


def _validate_phases(value: Any, label: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    unknown = sorted(set(value).difference(HOOK_PHASE_SET))
    if unknown:
        raise ValueError(f"unknown {label} fields: {', '.join(unknown)}")
    return value


def compile_hooks(value: Any, *, label: str, include_defaults: bool = False) -> dict[str, dict[str, Any]]:
    raw = _validate_phases(value, label)
    result = {phase: {"path": path, "kwargs": {}} for phase, path in DEFAULT_HOOKS.items()} if include_defaults else {}
    for phase, entry in raw.items():
        path, kwargs = _parse_hook_entry(entry, f"{label}.{phase}")
        result[phase] = {"path": path, "kwargs": kwargs}
    return result


def hook_specs(value: Any, *, label: str = "harness hooks") -> Mapping[str, HookSpec]:
    raw = _validate_phases(value, label)
    return MappingProxyType(
        {phase: HookSpec(*_parse_hook_entry(entry, f"{label}.{phase}")) for phase, entry in raw.items()}
    )


__all__ = ["DEFAULT_HOOKS", "HOOK_PHASES", "HOOK_PHASE_SET", "HookSpec", "compile_hooks", "hook_specs"]
