"""Normalize and resolve layered V1 Harness session configuration."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any

from venus.config.collection import collection_policy
from venus.config.harness_kwargs import merge_harness_kwargs, validate_harness_kwargs
from venus.config.hook_config import compile_hooks
from venus.config.tool_config import extensions_config, normalize_extensions
from venus.sandbox.network_policy import validate_network_policy

SESSION_FIELDS = frozenset(
    {"kwargs", "tools", "skills", "sandbox", "verifier", "hooks", "version", "assets", "workdir", "collection"}
)
# These two target-local keys were accepted by Merge and are retained as explicit
# compatibility fields instead of leaving structured targets open-ended.
MERGE_TARGET_FIELDS = frozenset({"timeout", "model"})
SESSION_SANDBOX_FIELDS = frozenset(
    {
        "provider",
        "image",
        "timeout_sec",
        "ready_timeout_sec",
        "rpc_retries",
        "max_concurrency",
        "resources",
        "labels",
        "environment",
        "storage",
        "network_policy",
        "network_policy_auto_allow_adapter",
        "platform",
        "max_artifact_bytes",
    }
)
# Sandbox tunables are canonically declared under ``runtime.sandbox``; placing
# them in ``harness.sandbox`` remains supported for backward compatibility.
RUNTIME_SANDBOX_TUNABLES = ("provider", "max_concurrency", "ready_timeout_sec", "rpc_retries")
SANDBOX_RESOURCE_FIELDS = frozenset({"cpu", "memory", "disk", "gpu"})
SANDBOX_STORAGE_FIELDS = frozenset({"name", "mounts"})
SANDBOX_MOUNT_FIELDS = frozenset({"source", "target", "read_only"})


def canonical_harness_name(raw: Any) -> str:
    return str(raw or "").strip().lower().replace("_", "-")


def _compile_extension_fields(value: Mapping[str, Any], result: dict[str, Any], *, partial_extensions: bool) -> None:
    for field in ("tools", "skills"):
        if field not in value:
            continue
        if partial_extensions:
            result[field] = copy.deepcopy(value[field])
            continue
        try:
            extension = extensions_config(
                normalize_extensions(
                    tools_raw=value[field] if field == "tools" else None,
                    skills_raw=value[field] if field == "skills" else None,
                )
            )
        except (ValueError, FileNotFoundError) as exc:
            raise ValueError(str(exc)) from exc
        result[field] = extension[field]


def compile_session_fragment(
    raw: Any,
    *,
    label: str,
    include_hook_defaults: bool = False,
    allow_name: bool = False,
    partial_extensions: bool = False,
) -> dict[str, Any]:
    value = _mapping(raw, label)
    allowed = SESSION_FIELDS | (MERGE_TARGET_FIELDS if allow_name else frozenset())
    if allow_name:
        allowed |= {"name"}
    _reject_unknown(value, allowed, label)
    result: dict[str, Any] = {}
    if "name" in value:
        name = canonical_harness_name(value["name"])
        if not name:
            raise ValueError(f"{label}.name must be non-empty")
        result["name"] = name
    if "kwargs" in value:
        result["kwargs"] = validate_harness_kwargs(value["kwargs"], f"{label}.kwargs")
    for field in MERGE_TARGET_FIELDS:
        if field in value:
            result[field] = copy.deepcopy(value[field])
    _compile_extension_fields(value, result, partial_extensions=partial_extensions)
    if "collection" in value:
        collection_policy(value["collection"])
        result["collection"] = copy.deepcopy(dict(value["collection"]))
    if "sandbox" in value:
        result["sandbox"] = _compile_sandbox(value["sandbox"], f"{label}.sandbox")
    for field in ("verifier", "assets"):
        if field in value:
            result[field] = _mapping(value[field], f"{label}.{field}")
    if "hooks" in value or include_hook_defaults:
        result["hooks"] = compile_hooks(
            value.get("hooks"),
            label=f"{label}.hooks",
            include_defaults=include_hook_defaults,
        )
    if "version" in value:
        result["version"] = copy.deepcopy(value["version"])
    if "workdir" in value:
        if not isinstance(value["workdir"], str) or not value["workdir"].strip():
            raise ValueError(f"{label}.workdir must be a non-empty path")
        result["workdir"] = value["workdir"]
    return result


def merge_session_config(*sources: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for source in sources:
        current = copy.deepcopy(dict(source))
        if "name" in current:
            result["name"] = canonical_harness_name(current["name"])
        if "kwargs" in current:
            kwargs = current["kwargs"]
            result["kwargs"] = merge_harness_kwargs(result.get("kwargs", {}), kwargs)
        if "hooks" in current:
            result["hooks"] = {**dict(result.get("hooks") or {}), **dict(current["hooks"])}
        for field in ("tools", "skills"):
            if field in current:
                result[field] = _deep_merge(result.get(field, {}), current[field])
        if "sandbox" in current:
            if current["sandbox"] == {}:
                result["sandbox"] = {}
            else:
                merged_sb = _deep_merge(result.get("sandbox", {}), current["sandbox"])
                if isinstance(current["sandbox"], Mapping) and "network_policy" in current["sandbox"]:
                    merged_sb["network_policy"] = copy.deepcopy(current["sandbox"]["network_policy"])
                result["sandbox"] = merged_sb
        for field in ("verifier", "assets", "collection"):
            if field in current:
                result[field] = {} if current[field] == {} else _deep_merge(result.get(field, {}), current[field])
        for field in ("version", "workdir", "timeout", "model"):
            if field in current:
                result[field] = current[field]
    return result


def _validate_merged_session(session: dict[str, Any], *, label: str = "harness") -> dict[str, Any]:
    if "collection" in session:
        collection_policy(session["collection"])
    if "sandbox" in session:
        session["sandbox"] = _compile_sandbox(session["sandbox"], f"{label}.sandbox")
    return session


def normalize_session_extensions(session: Mapping[str, Any]) -> dict[str, Any]:
    """Validate extensions and merged sandbox/collection semantics after all fragments are merged."""

    result = copy.deepcopy(dict(session))
    if "tools" in result or "skills" in result:
        extension = extensions_config(
            normalize_extensions(
                tools_raw=result.get("tools"),
                skills_raw=result.get("skills"),
            )
        )
        if "tools" in result:
            result["tools"] = extension["tools"]
        if "skills" in result:
            result["skills"] = extension["skills"]
    return _validate_merged_session(result, label="harness")


def target_session_config(config: Mapping[str, Any], harness_name: str) -> dict[str, Any]:
    """Resolve the runtime, common, and structured-target layers for one Harness."""

    harness = _mapping(config.get("harness"), "harness")
    canonical = canonical_harness_name(harness_name)
    common = {key: harness[key] for key in SESSION_FIELDS if key in harness}
    defaults = _runtime_sandbox_defaults(config)
    if defaults:
        # ``runtime.sandbox`` supplies defaults; sandbox fragments declared on the
        # harness (the legacy placement) still win.
        common["sandbox"] = {**defaults, **dict(common.get("sandbox") or {})}
    target: Mapping[str, Any] = {}
    for item in harness.get("targets", []) or []:
        if isinstance(item, Mapping) and canonical_harness_name(item.get("name")) == canonical:
            target = item
            break
    common_fragment = compile_session_fragment(common, label="harness", allow_name=True)
    target_fragment = (
        compile_session_fragment(
            target,
            label=f"harness target {canonical!r}",
            allow_name=True,
            partial_extensions=True,
        )
        if target
        else {}
    )
    target_fragment.pop("name", None)
    return normalize_session_extensions(merge_session_config(common_fragment, target_fragment))


def resolve_session_config(config: Mapping[str, Any], harness_name: str, row_fragment: Any = None) -> dict[str, Any]:
    """Resolve ``common < target < dataset row`` exactly once."""

    row = (
        compile_session_fragment(
            row_fragment,
            label="dataset harness",
            allow_name=True,
            partial_extensions=True,
        )
        if row_fragment is not None
        else {}
    )
    row.pop("name", None)
    return normalize_session_extensions(merge_session_config(target_session_config(config, harness_name), row))


def row_harness_selections(raw: Any, default_targets: tuple[str, ...]) -> list[tuple[str, dict[str, Any]]]:
    """Decode row-local target selection without leaking options across targets."""

    if raw is None:
        return [(target, {}) for target in default_targets]
    items = raw if isinstance(raw, list) else [raw]
    if not items:
        raise ValueError("dataset harness selection must contain non-empty targets")
    result: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"dataset harness[{index}] must be a structured mapping")
        fragment = compile_session_fragment(
            item,
            label=f"dataset harness[{index}]",
            allow_name=True,
            partial_extensions=True,
        )
        name = canonical_harness_name(fragment.pop("name", None))
        if not name:
            raise ValueError("dataset Harness name must not be empty")
        if name in seen:
            raise ValueError(f"duplicate dataset Harness target: {name}")
        seen.add(name)
        result.append((name, fragment))
    return result


def runtime_sandbox_defaults(config: Mapping[str, Any]) -> dict[str, Any]:
    """Public alias: sandbox tunables declared under ``runtime.sandbox``."""
    return _runtime_sandbox_defaults(config)


def _runtime_sandbox_defaults(config: Mapping[str, Any]) -> dict[str, Any]:
    """Collect sandbox tunables declared under ``runtime.sandbox``."""

    runtime = config.get("runtime")
    sandbox = runtime.get("sandbox") if isinstance(runtime, Mapping) else None
    if not isinstance(sandbox, Mapping):
        return {}
    return {key: sandbox[key] for key in RUNTIME_SANDBOX_TUNABLES if key in sandbox}


def _deep_merge(base: Any, override: Any) -> Any:
    if not isinstance(base, Mapping) or not isinstance(override, Mapping):
        return copy.deepcopy(override)
    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        result[key] = _deep_merge(result[key], value) if key in result else copy.deepcopy(value)
    return result


def _compile_sandbox_provider(sandbox: dict[str, Any], label: str) -> str | None:
    if "provider" in sandbox:
        provider_value = sandbox["provider"]
        if not isinstance(provider_value, str) or not provider_value.strip():
            raise ValueError(f"{label}.provider must be 'local', 'tcloud', or 'none'")
        provider = provider_value.strip().lower()
        if provider not in {"local", "tcloud", "none"}:
            raise ValueError(f"{label}.provider must be 'local', 'tcloud', or 'none'")
        sandbox["provider"] = provider
    else:
        provider = None
    if provider == "local":
        unsupported = sorted(set(sandbox).intersection({"image", "resources", "labels"}))
        if unsupported:
            raise ValueError(f"{label} local provider does not support: {', '.join(unsupported)}")
    platform = sandbox.get("platform", "linux")
    if platform not in {"linux", "windows"}:
        raise ValueError(f"{label}.platform must be linux or windows")
    if provider == "local" and platform != "linux":
        raise ValueError("local sandbox supports only linux")
    return provider


def _compile_sandbox_limits_and_maps(sandbox: dict[str, Any], label: str) -> None:
    if "max_artifact_bytes" in sandbox:
        item = sandbox["max_artifact_bytes"]
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValueError(f"{label}.max_artifact_bytes must be a positive integer")
    if "image" in sandbox and (not isinstance(sandbox["image"], str) or not sandbox["image"].strip()):
        raise ValueError(f"{label}.image must be a non-empty string")
    for field in ("timeout_sec", "ready_timeout_sec", "rpc_retries", "max_concurrency"):
        if field in sandbox:
            _positive_int(sandbox[field], f"{label}.{field}")
    for field in ("labels", "environment"):
        if field in sandbox:
            values = _mapping(sandbox[field], f"{label}.{field}")
            if not all(isinstance(key, str) and key.strip() and isinstance(item, str) for key, item in values.items()):
                raise ValueError(f"{label}.{field} must map non-empty names to strings")
            sandbox[field] = values
    if "resources" in sandbox:
        resources = _mapping(sandbox["resources"], f"{label}.resources")
        _reject_unknown(resources, SANDBOX_RESOURCE_FIELDS, f"{label}.resources")
        for key, item in resources.items():
            _positive_number(item, f"{label}.resources.{key}")
        sandbox["resources"] = resources


def _compile_sandbox(raw: Any, label: str) -> dict[str, Any]:
    sandbox = _mapping(raw, label)
    _reject_unknown(sandbox, SESSION_SANDBOX_FIELDS, label)
    provider = _compile_sandbox_provider(sandbox, label)
    _compile_sandbox_limits_and_maps(sandbox, label)
    if "storage" in sandbox:
        if provider in {"local", "none"}:
            raise ValueError(f"{label}.storage is supported only by the TCloud provider")
        sandbox["storage"] = _compile_storage(
            sandbox["storage"], f"{label}.storage", platform=str(sandbox.get("platform") or "linux")
        )
    if "network_policy" in sandbox:
        if provider in {"local", "none"}:
            raise ValueError(f"{label}.network_policy is supported only by the TCloud provider")
        validate_network_policy(sandbox["network_policy"], f"{label}.network_policy")
    if "network_policy_auto_allow_adapter" in sandbox and not isinstance(
        sandbox["network_policy_auto_allow_adapter"], bool
    ):
        raise ValueError(f"{label}.network_policy_auto_allow_adapter must be a boolean")
    return sandbox


def _compile_storage(raw: Any, label: str, *, platform: str = "linux") -> dict[str, Any]:
    storage = _mapping(raw, label)
    _reject_unknown(storage, SANDBOX_STORAGE_FIELDS, label)
    if not isinstance(storage.get("name"), str) or not storage["name"].strip():
        raise ValueError(f"{label}.name is required")
    mounts = storage.get("mounts")
    if not isinstance(mounts, list):
        raise ValueError(f"{label}.mounts must be a list")
    normalized: list[dict[str, Any]] = []
    targets: set[str] = set()
    for index, raw_mount in enumerate(mounts):
        mount_label = f"{label}.mounts[{index}]"
        mount = _mapping(raw_mount, mount_label)
        _reject_unknown(mount, SANDBOX_MOUNT_FIELDS, mount_label)
        if not isinstance(mount.get("source"), str) or not mount["source"].strip():
            raise ValueError(f"{mount_label}.source must be a non-empty path")
        from venus.sandbox.platform import GuestPlatform

        if not isinstance(mount.get("target"), str):
            raise ValueError(f"{mount_label}.target must be an absolute path")
        mount["target"] = GuestPlatform(platform).path(mount["target"])
        if mount["target"] in targets:
            raise ValueError(f"{label} mount targets must be unique")
        targets.add(mount["target"])
        read_only = mount.get("read_only", False)
        if not isinstance(read_only, bool):
            raise ValueError(f"{mount_label}.read_only must be a boolean")
        normalized.append({"source": mount["source"], "target": mount["target"], "read_only": read_only})
    return {"name": storage["name"], "mounts": normalized}


def _mapping(raw: Any, label: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return copy.deepcopy(dict(raw))


def _reject_unknown(value: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    unknown = sorted(set(value).difference(allowed))
    if unknown:
        raise ValueError(f"unknown {label} fields: {', '.join(unknown)}")


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _positive_number(value: Any, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be positive")
    return float(value)


__all__ = [
    "MERGE_TARGET_FIELDS",
    "SESSION_FIELDS",
    "canonical_harness_name",
    "compile_session_fragment",
    "merge_session_config",
    "normalize_session_extensions",
    "resolve_session_config",
    "row_harness_selections",
    "runtime_sandbox_defaults",
    "target_session_config",
]
