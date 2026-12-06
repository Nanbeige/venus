"""Validated collection policy, independent of training export eligibility."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any


def _normalize_collection_files(files: Any) -> list[str]:
    if not isinstance(files, (list, tuple)):
        raise ValueError("collection.files must contain safe relative file paths (no globs)")
    normalized: list[str] = []
    seen: set[str] = set()
    for path in files:
        if (
            not isinstance(path, str)
            or not path
            or "\\" in path
            or ":" in path
            or any(char in path for char in ("\x00", "*", "?", "["))
        ):
            raise ValueError("collection.files must contain safe relative file paths (no globs)")
        posix = PurePosixPath(path)
        if posix.is_absolute() or ".." in posix.parts or not posix.parts:
            raise ValueError("collection.files must contain safe relative file paths (no globs)")
        norm = posix.as_posix()
        if norm in seen:
            raise ValueError("collection.files must be unique")
        seen.add(norm)
        normalized.append(norm)
    return normalized


def collection_policy(raw: Any = None) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError("collection must be an object")
    unknown = set(raw) - {"workspace", "files", "native_logs", "samples", "journal"}
    if unknown:
        raise ValueError(f"unknown collection fields: {sorted(unknown)}")
    policy = {"workspace": "all", "files": [], "native_logs": True, "samples": True, "journal": False, **raw}
    if policy["workspace"] not in {"none", "files", "all"}:
        raise ValueError("collection.workspace must be none, files, or all")
    for key in ("native_logs", "samples", "journal"):
        if not isinstance(policy[key], bool):
            raise ValueError(f"collection.{key} must be a boolean")
    files = _normalize_collection_files(policy["files"])
    if policy["workspace"] == "files" and not files:
        raise ValueError("collection.workspace=files requires collection.files")
    if policy["workspace"] != "files" and files:
        raise ValueError("collection.files requires collection.workspace=files")
    policy["files"] = files
    return policy
