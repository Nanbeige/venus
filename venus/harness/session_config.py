"""Pure validation for effective Harness acquisition and sandbox options."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

from venus.sandbox.network_policy import ensure_network_policy_cluster_label, validate_network_policy

_CREDENTIAL_KEYS = frozenset(
    {
        "api_token",
        "base_url",
        "owner_list",
        "tcloud_sandbox_api_token",
        "tcloud_sandbox_base_url",
        "tcloud_sandbox_owner_list",
    }
)


def validate_session_options(session: Mapping[str, Any], *, harness_name: str, project_bundle: bool = False) -> None:
    """Validate a fully merged session without allocating or reading credentials."""

    if not isinstance(session, Mapping):
        raise ValueError(f"Harness {harness_name!r} session must be an object")
    from venus.config.collection import collection_policy

    collection_policy(session.get("collection"))
    kwargs = session.get("kwargs", {})
    if not isinstance(kwargs, Mapping):
        raise ValueError(f"Harness {harness_name!r} kwargs must be an object")
    version = session.get("version")
    if version is not None and (
        not isinstance(version, (str, int, float)) or isinstance(version, bool) or not str(version).strip()
    ):
        raise ValueError(f"Harness {harness_name!r} version must be a non-empty scalar")
    assets = session.get("assets")
    required_asset = "source_root"
    if project_bundle and (not isinstance(assets, Mapping) or not _nonempty(assets.get(required_asset))):
        raise ValueError(f"Harness {harness_name!r} assets.{required_asset} must be a non-empty path")
    if assets is not None:
        _nonempty_string_mapping(assets, f"Harness {harness_name!r} assets", allow_empty=True)
    if harness_name in {"claude-code", "claude-code-install-from-binary"}:
        _validate_claude_options(kwargs, harness_name)
    if harness_name == "claude-code-install-from-binary":
        _validate_binary_acquisition(kwargs, harness_name)
    _validate_sandbox(session.get("sandbox"), harness_name)


def _validate_claude_options(options: Mapping[str, Any], harness_name: str) -> None:
    permission_mode = options.get("permission_mode")
    if permission_mode is not None and not _nonempty(permission_mode):
        raise ValueError(f"Harness {harness_name!r} kwargs.permission_mode must be non-empty")
    max_turns = options.get("max_turns")
    if max_turns is not None and (not isinstance(max_turns, int) or isinstance(max_turns, bool) or max_turns <= 0):
        raise ValueError(f"Harness {harness_name!r} kwargs.max_turns must be a positive integer")
    for field in ("include_partial_messages", "include_hook_events"):
        if field in options and not isinstance(options[field], bool):
            raise ValueError(f"Harness {harness_name!r} kwargs.{field} must be a boolean")


def _validate_binary_acquisition(options: Mapping[str, Any], harness_name: str) -> None:
    install_file = options.get("install_file")
    install_files = options.get("install_files")
    if (install_file is None) == (install_files is None):
        raise ValueError(
            f"Harness {harness_name!r} requires exactly one of kwargs.install_file or kwargs.install_files"
        )
    if install_file is not None:
        if not _nonempty(install_file):
            raise ValueError(f"Harness {harness_name!r} kwargs.install_file must be a non-empty path")
        return
    if not isinstance(install_files, Mapping):
        raise ValueError(f"Harness {harness_name!r} kwargs.install_files must be an object")
    if set(install_files) != {"x86_64", "aarch64"}:
        raise ValueError(f"Harness {harness_name!r} kwargs.install_files must contain exactly x86_64 and aarch64")
    _nonempty_string_mapping(install_files, f"Harness {harness_name!r} kwargs.install_files")


def _reject_credential_keys(mapping: Mapping[str, Any], label: str) -> None:
    forbidden = sorted({str(key).strip().lower() for key in mapping} & _CREDENTIAL_KEYS)
    if forbidden:
        raise ValueError(f"{label} must not contain TCloud credential field(s): {', '.join(forbidden)}")


def _validate_sandbox_limits(value: Mapping[str, Any], label: str) -> None:
    if "image" in value and not _nonempty(value.get("image")):
        raise ValueError(f"{label}.image must be a non-empty deployment image")
    _reject_credential_keys(value, label)
    environment = value.get("environment", {})
    _nonempty_string_mapping(environment, f"{label}.environment", allow_empty=True)
    _reject_credential_keys(environment, f"{label}.environment")
    for key in ("timeout_sec", "ready_timeout_sec", "rpc_retries", "max_concurrency", "max_artifact_bytes"):
        if key in value and (not isinstance(value[key], int) or isinstance(value[key], bool) or value[key] <= 0):
            raise ValueError(f"{label}.{key} must be a positive integer")
    resources = value.get("resources", {})
    if not isinstance(resources, Mapping):
        raise ValueError(f"{label}.resources must be an object")
    for key, item in resources.items():
        if not _nonempty(key) or not isinstance(item, (str, int, float)) or isinstance(item, bool):
            raise ValueError(f"{label}.resources values must be non-boolean scalars")


def _validate_sandbox(value: Any, harness_name: str) -> None:
    label = f"Harness {harness_name!r} sandbox"
    if value is None:
        return
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object with an explicit provider")
    from venus.sandbox.platform import GuestPlatform

    platform = GuestPlatform(str(value.get("platform") or "linux"))
    if platform.windows and harness_name != "codex":
        raise ValueError("Windows collection currently supports only codex")
    provider = value.get("provider")
    if provider not in {"local", "tcloud"}:
        raise ValueError(f"{label}.provider must be explicitly 'local' or 'tcloud'")
    if platform.windows and provider != "tcloud":
        raise ValueError("Windows requires the TCloud provider")
    if "network_policy" in value and provider != "tcloud":
        raise ValueError(f"{label}.network_policy is supported only by the TCloud provider")
    if "network_policy_auto_allow_adapter" in value and not isinstance(
        value["network_policy_auto_allow_adapter"], bool
    ):
        raise ValueError(f"{label}.network_policy_auto_allow_adapter must be a boolean")
    _validate_sandbox_limits(value, label)
    _nonempty_string_mapping(value.get("labels", {}), f"{label}.labels", allow_empty=True)
    if "network_policy" in value:
        validate_network_policy(value["network_policy"], f"{label}.network_policy")
        ensure_network_policy_cluster_label(value.get("labels"), label)
    if value.get("storage") is not None:
        _validate_storage(value["storage"], label, platform=platform.name)


def _validate_storage(value: Any, label: str, *, platform: str = "linux") -> None:
    if not isinstance(value, Mapping) or not _nonempty(value.get("name")):
        raise ValueError(f"{label}.storage must contain a non-empty name")
    mounts = value.get("mounts")
    if not isinstance(mounts, list) or not 1 <= len(mounts) <= 2:
        raise ValueError(f"{label}.storage.mounts must contain one or two mounts")
    targets: set[str] = set()
    for index, mount in enumerate(mounts):
        prefix = f"{label}.storage.mounts[{index}]"
        if not isinstance(mount, Mapping):
            raise ValueError(f"{prefix} must be an object")
        source, target = mount.get("source"), mount.get("target")
        if (
            not _nonempty(source)
            or PurePosixPath(str(source)).is_absolute()
            or ".." in PurePosixPath(str(source)).parts
        ):
            raise ValueError(f"{prefix}.source must be a safe relative POSIX path")
        from venus.sandbox.platform import GuestPlatform

        if not _nonempty(target):
            raise ValueError(f"{prefix}.target must be a safe absolute path")
        normalized_target = GuestPlatform(platform).path(str(target))
        if normalized_target in targets:
            raise ValueError(f"{label}.storage mount targets must be unique")
        targets.add(normalized_target)
        if "read_only" in mount and not isinstance(mount["read_only"], bool):
            raise ValueError(f"{prefix}.read_only must be a boolean")


def _nonempty_string_mapping(value: Any, label: str, *, allow_empty: bool = False) -> None:
    if not isinstance(value, Mapping) or (not allow_empty and not value):
        raise ValueError(f"{label} must be a non-empty object of string values")
    if any(not _nonempty(key) or not _nonempty(item) for key, item in value.items()):
        raise ValueError(f"{label} keys and values must be non-empty strings")


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


__all__ = ["validate_session_options"]
