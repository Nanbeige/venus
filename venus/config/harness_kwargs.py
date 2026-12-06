"""Validation and field-specific merge rules for Harness launch kwargs."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from typing import Any

PROTECTED_ENV_KEYS = frozenset(
    {
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "OPENAI_API_KEY",
        "OPENAI_HOST",
        "OPENAI_MODEL",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "GEMINI_API_KEY",
        "GOOGLE_GEMINI_BASE_URL",
        "GOOGLE_GENAI_API_VERSION",
        "GOOGLE_GENAI_USE_GCA",
        "GOOGLE_GENAI_USE_VERTEXAI",
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "MSWEA_API_KEY",
        "GOOSE_PROVIDER",
        "GOOSE_MODEL",
        "SESSION_ID",
        "AIDER_API_KEY",
        "LLM_NAME",
        "CODEX_HOME",
        "CLAUDE_CONFIG_DIR",
        "KIMI_CODE_HOME",
        "HERMES_HOME",
        "VIBE_HOME",
    }
)
_ENV_NAME_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")


def validate_harness_kwargs(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    result = copy.deepcopy(dict(value))
    extra_args = result.get("extra_args")
    if extra_args is not None and (
        not isinstance(extra_args, list) or not all(isinstance(item, str) for item in extra_args)
    ):
        raise ValueError(f"{label}.extra_args must be a list of strings")
    if "env" in result:
        env = result["env"]
        if not isinstance(env, Mapping):
            raise ValueError(f"{label}.env must be a mapping")
        if not all(
            isinstance(key, str) and _ENV_NAME_RE.fullmatch(key) and isinstance(item, str) for key, item in env.items()
        ):
            raise ValueError(f"{label}.env must map valid environment variable names to strings")
        forbidden = sorted(PROTECTED_ENV_KEYS.intersection(env))
        if forbidden:
            raise ValueError(f"{label}.env cannot override Venus adapter variables: " + ", ".join(forbidden))
        result["env"] = copy.deepcopy(dict(env))
    return result


def merge_harness_kwargs(*sources: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for source in sources:
        result = _deep_merge(result, source)
    return result


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        current = result.get(key)
        result[key] = (
            _deep_merge(current, value)
            if isinstance(current, Mapping) and isinstance(value, Mapping)
            else copy.deepcopy(value)
        )
    return result


def validate_install_files(harness: str, value: Mapping[str, Any], label: str) -> None:
    if harness != "claude-code-install-from-binary":
        return
    install_file = value.get("install_file")
    install_files = value.get("install_files")
    if install_file is None and install_files is None:
        raise ValueError(f"{label} requires install_file or install_files")
    if install_file is not None and install_files is not None:
        raise ValueError(f"{label}.install_file and {label}.install_files are mutually exclusive")
    if install_file is not None and (not isinstance(install_file, str) or not install_file.startswith("/")):
        raise ValueError(f"{label}.install_file must be an absolute sandbox path")
    if install_files is None:
        return
    if not isinstance(install_files, Mapping):
        raise ValueError(f"{label}.install_files must be a mapping")
    required = {"x86_64", "aarch64"}
    if set(install_files) != required:
        raise ValueError(f"{label}.install_files must contain exactly x86_64 and aarch64")
    for arch, path in install_files.items():
        if not isinstance(path, str) or not path.startswith("/"):
            raise ValueError(f"{label}.install_files.{arch} must be an absolute sandbox path")


__all__ = ["PROTECTED_ENV_KEYS", "merge_harness_kwargs", "validate_harness_kwargs", "validate_install_files"]
