"""Decode task/session configuration once at the Sample metadata boundary."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from venus.config.harness_session import (
    SESSION_FIELDS,
    compile_session_fragment,
    merge_session_config,
    normalize_session_extensions,
    runtime_sandbox_defaults,
)
from venus.config.hook_config import HookSpec, hook_specs
from venus.config.tool_config import extensions_config, normalize_extensions
from venus.config.validate import CLIENT_FIELDS
from venus.harness.spec import builtin_registry, canonical_harness_name

# Per-session execution knobs are derived from the one model-client schema
# (venus.config.validate.CLIENT_FIELDS) so the copy below and
# _EXECUTION_SESSION_FIELDS cannot drift from the rollout allowlists again.
_SESSION_CLIENT_FIELDS = tuple(key for key, meta in CLIENT_FIELDS.items() if meta.get("session"))


@dataclass(frozen=True)
class BusinessTask:
    task_id: str
    instruction: str
    harness: str
    session: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    hooks: Mapping[str, HookSpec] = field(default_factory=lambda: MappingProxyType({}))


class TaskCodec:
    @classmethod
    def from_sample(cls, sample: Any, args: Any) -> BusinessTask:
        envelope, name, session = resolve_task_session(sample, args)
        config = getattr(args, "venus_config", {}) or {}
        config = config if isinstance(config, Mapping) else {}
        normalized = extensions_config(
            normalize_extensions(tools_raw=session.get("tools"), skills_raw=session.get("skills"))
        )
        if normalized["tools"]["mcp"]["servers"]:
            session["tools"] = normalized["tools"]
        else:
            session.pop("tools", None)
        if normalized["skills"]["sources"]:
            session["skills"] = normalized["skills"]
        else:
            session.pop("skills", None)
        rollout = ((config.get("models") or {}).get("actor") or {}).get("rollout") or {}
        if isinstance(rollout, Mapping):
            for key in _SESSION_CLIENT_FIELDS:
                if key in rollout:
                    session[key] = rollout[key]
        canonical = canonical_harness_name(str(name))
        if canonical not in {"direct", "calculator", "fixture"}:
            builtin_registry().validate_options(canonical, session)
        instruction = str(
            envelope.get("instruction")
            or envelope.get("problem_statement")
            or _prompt_text(getattr(sample, "prompt", ""))
        ).strip()
        if not instruction:
            raise ValueError("task instruction must be non-empty")
        task_id = str(envelope.get("task_id") or envelope.get("instance_id") or _fallback_task_id(instruction)).strip()
        return BusinessTask(
            task_id=task_id,
            instruction=instruction,
            harness=canonical,
            session=MappingProxyType(_json_copy(session)),
            metadata=MappingProxyType(_json_copy({k: v for k, v in envelope.items() if k not in _RESERVED})),
            hooks=hook_specs(session.get("hooks"), label="effective harness hooks"),
        )


def resolve_task_session(sample: Any, args: Any) -> tuple[Mapping[str, Any], str, dict[str, Any]]:
    """Resolve layered session config without requiring a runnable instruction."""

    metadata = getattr(sample, "metadata", {})
    metadata = metadata if isinstance(metadata, Mapping) else {}
    envelope = metadata.get("venus")
    if not isinstance(envelope, Mapping):
        entry = metadata.get("entry")
        envelope = entry if isinstance(entry, Mapping) else metadata
    config = getattr(args, "venus_config", {}) or {}
    config = config if isinstance(config, Mapping) else {}
    harness_config = config.get("harness") or {}
    if not isinstance(harness_config, Mapping):
        raise ValueError("venus_config.harness must be an object")
    raw_harness = envelope.get("harness")
    if raw_harness is not None and not isinstance(raw_harness, (str, Mapping)):
        raise ValueError("task metadata harness must be a string or object")
    row_harness = raw_harness if isinstance(raw_harness, Mapping) else {}
    name = (
        str(raw_harness)
        if isinstance(raw_harness, str)
        else str(row_harness.get("name") or harness_config.get("name") or "")
    )
    if not name:
        raise ValueError("task metadata does not select a Harness")
    canonical_name = canonical_harness_name(name)
    session = _session_config(
        harness_config,
        canonical_name,
        row_harness,
        runtime_defaults=runtime_sandbox_defaults(config),
    )
    return envelope, canonical_name, session


def stable_session_id(sample: Any, task: BusinessTask, *, seed: int = 0) -> str:
    explicit = str(getattr(sample, "session_id", "") or "").strip()
    if explicit:
        return explicit
    return stable_session_identity(
        task.task_id,
        task.harness,
        rollout_id=getattr(sample, "rollout_id", None),
        group_index=getattr(sample, "group_index", None),
        sample_index=getattr(sample, "index", None),
        seed=seed,
    )


def stable_session_identity(
    task_id: str,
    harness: str,
    *,
    rollout_id: Any = None,
    group_index: Any = None,
    sample_index: Any = None,
    seed: int = 0,
) -> str:
    """Single identity implementation shared by scheduling and execution."""

    identity = "|".join(str(value) for value in (task_id, harness, rollout_id, group_index, sample_index, seed))
    digest = hashlib.sha256(identity.encode()).hexdigest()[:12]
    prefix = re.sub(r"[^a-zA-Z0-9_-]+", "-", f"{harness}-{task_id}").strip("-")
    return f"{prefix[:72] or 'session'}-{digest}"


def session_fingerprint(task: BusinessTask, *, legacy: bool = False) -> str:
    payload: dict[str, Any] = {"task_id": task.task_id, "harness": task.harness}
    if legacy:
        payload["session"] = dict(task.session)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


_EXECUTION_SESSION_FIELDS = tuple(
    sorted(
        {
            "assets",
            "collection",
            "hooks",
            "kwargs",
            "model",
            "skills",
            "timeout",
            "tools",
            "verifier",
            "version",
            "workdir",
        }
        | set(_SESSION_CLIENT_FIELDS)
    )
)
_EXECUTION_SANDBOX_FIELDS = (
    "platform",
    "environment",
    "image",
    "network_policy",
    "network_policy_auto_allow_adapter",
    "provider",
    "resources",
    "storage",
    "timeout_sec",
)


def session_execution_semantics(task: BusinessTask) -> dict[str, Any]:
    """Return the explicit result-affecting session fields authenticated by v2."""

    semantics = {field: task.session[field] for field in _EXECUTION_SESSION_FIELDS if field in task.session}
    benchmark = task.metadata.get("benchmark")
    if isinstance(benchmark, Mapping) and benchmark:
        semantics["benchmark"] = dict(benchmark)
    sandbox = task.session.get("sandbox")
    if isinstance(sandbox, Mapping):
        selected = {field: sandbox[field] for field in _EXECUTION_SANDBOX_FIELDS if field in sandbox}
        if selected:
            semantics["sandbox"] = selected
    return semantics


def _session_config(
    config: Mapping[str, Any],
    name: str,
    row: Mapping[str, Any],
    *,
    runtime_defaults: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    common = {key: config[key] for key in SESSION_FIELDS if key in config}
    if runtime_defaults:
        common["sandbox"] = {**dict(runtime_defaults), **dict(common.get("sandbox") or {})}
    targets = config.get("targets") or []
    if not isinstance(targets, (list, tuple)):
        raise ValueError("Harness kwargs/targets have invalid types")
    target = next(
        (
            item
            for item in targets
            if isinstance(item, Mapping) and item.get("name") and canonical_harness_name(item.get("name")) == name
        ),
        {},
    )
    common_fragment = compile_session_fragment(common, label="harness", allow_name=True)
    target_fragment = (
        compile_session_fragment(
            target,
            label=f"harness target {name!r}",
            allow_name=True,
            partial_extensions=True,
        )
        if target
        else {}
    )
    row_fragment = compile_session_fragment(row, label="dataset harness", allow_name=True, partial_extensions=True)
    target_fragment.pop("name", None)
    row_fragment.pop("name", None)
    return normalize_session_extensions(merge_session_config(common_fragment, target_fragment, row_fragment))


def _prompt_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        return "\n".join(
            str(item.get("content", "")) for item in prompt if isinstance(item, Mapping) and item.get("role") == "user"
        )
    return str(prompt or "")


def _fallback_task_id(instruction: str) -> str:
    return hashlib.sha256(instruction.encode()).hexdigest()[:24]


def _json_copy(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("Harness session/task metadata must be JSON serializable") from exc


_RESERVED = frozenset({"task_id", "instruction", "harness"})
__all__ = [
    "BusinessTask",
    "TaskCodec",
    "resolve_task_session",
    "session_execution_semantics",
    "session_fingerprint",
    "stable_session_id",
    "stable_session_identity",
]
