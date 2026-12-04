"""Path helpers and lossless readers for normalized trace and SFT sample files."""

from __future__ import annotations

import json
import lzma
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from venus.agent.trace_codec import decode_sft_sample, decode_trace

NORMALIZED_TRACE_PATHS = ("trace/normalized-trace.json", "trace/normalized-trace.json.xz")


def normalized_trace_path(root: Path, relative: str | None = None) -> Path:
    root = Path(root)
    if relative:
        return root / relative
    existing = [root / candidate for candidate in NORMALIZED_TRACE_PATHS if (root / candidate).is_file()]
    if not existing:
        return root / NORMALIZED_TRACE_PATHS[0]
    if len(existing) == 1:
        return existing[0]
    return max(existing, key=lambda path: path.stat().st_mtime_ns)


def read_normalized_trace(path: Path, *, expand: bool = True, resolve_media: bool = True) -> Any:
    """Read a normalized trace as the v2 document consumers expect."""
    path = Path(path)
    opener = lzma.open(path, "rt", encoding="utf-8") if path.suffix == ".xz" else path.open(encoding="utf-8")
    with opener as stream:
        payload = json.load(stream)
    if not expand:
        return payload
    return decode_trace(payload, base_dir=path.parent, resolve_media=resolve_media)


def read_sft_sample(path: Path, *, resolve_media: bool = True) -> Any:
    """Read one ``samples/sample-*.json``, resolving media to the v1 shape."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return decode_sft_sample(payload, base_dir=path.parent, resolve_media=resolve_media)


def checkpoint_trace_relative(hashes: Any, *, normalized_trace: str | None = None) -> str:
    if normalized_trace in NORMALIZED_TRACE_PATHS:
        return str(normalized_trace)
    if isinstance(hashes, Mapping):
        for candidate in NORMALIZED_TRACE_PATHS:
            if candidate in hashes:
                return candidate
    return NORMALIZED_TRACE_PATHS[0]


__all__ = [
    "NORMALIZED_TRACE_PATHS",
    "checkpoint_trace_relative",
    "normalized_trace_path",
    "read_normalized_trace",
    "read_sft_sample",
]
