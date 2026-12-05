"""Redacted event previews and a durable JSONL write-ahead log."""

from __future__ import annotations

import fcntl
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

DEFAULT_PREVIEW_LIMIT = 8192
_SECRET_KEY = re.compile(r"(?:api[_-]?key|authorization|credential|password|secret|token)", re.IGNORECASE)
_CREDENTIAL = re.compile(
    r"(?i)(?:bearer\s+[a-z0-9._~+/=-]{8,}|sk-[a-z0-9_-]{8,}|"
    r"(?:api[_-]?key|password|secret|token)\s*[:=]\s*[^\s,;]+)"
)


class EventSink(Protocol):
    def emit(self, event: Mapping[str, Any]) -> None: ...


def redact(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): "[REDACTED]" if _SECRET_KEY.search(str(key)) else redact(item) for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if isinstance(value, str):
        return _CREDENTIAL.sub("[REDACTED]", value)
    return value


def preview(value: Any, *, limit: int = DEFAULT_PREVIEW_LIMIT) -> str:
    if limit < 1:
        raise ValueError("preview limit must be positive")
    redacted = redact(value)
    if isinstance(redacted, str):
        rendered = redacted
    else:
        try:
            rendered = json.dumps(redacted, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            rendered = _CREDENTIAL.sub("[REDACTED]", repr(redacted))
    if len(rendered) <= limit:
        return rendered
    return rendered[: max(0, limit - 1)] + "…"


class JsonlEventSink:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def emit(self, event: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(dict(event), ensure_ascii=False) + "\n").encode()
        descriptor = os.open(
            self.path,
            os.O_APPEND | os.O_CREAT | os.O_WRONLY,
            0o600,
        )
        try:
            try:
                os.fchmod(descriptor, 0o600)
            except PermissionError:
                pass
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            view = memoryview(payload)
            while view:
                written = os.write(descriptor, view)
                if written <= 0:
                    raise OSError("JSONL sink made no progress")
                view = view[written:]
            os.fsync(descriptor)
        finally:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)


__all__ = [
    "DEFAULT_PREVIEW_LIMIT",
    "EventSink",
    "JsonlEventSink",
    "preview",
    "redact",
]
