"""Venus-V1 normalized trace and text SFT materialization."""

from __future__ import annotations

import json
import lzma
import os
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from venus.agent.media_store import (
    MediaBlob,
    blob_resolver,
    collect_media_refs,
    media_manifest,
    replace_media_refs,
    write_media_files,
)
from venus.agent.session import RecordedSession, TrajectorySlice
from venus.agent.trace_codec import SFT_SAMPLE_SCHEMA_V1, SFT_SAMPLE_SCHEMA_V2, TRACE_SCHEMA_V2, encode_trace
from venus.agent.trace_codec import json_chunks as _json_chunks
from venus.agent.trace_paths import (
    NORMALIZED_TRACE_PATHS,
    checkpoint_trace_relative,
    normalized_trace_path,
    read_normalized_trace,
    read_sft_sample,
)

# ``dedup``: v3 normalized trace, SFT samples and ``media/`` files reference
# repeated values and inline media once.  ``inline``: the previous v2 trace and
# v1 samples with media embedded, for readers that parse the files directly.
EVIDENCE_LAYOUTS = ("dedup", "inline")
DEFAULT_EVIDENCE_LAYOUT = "dedup"


# Substrings that only ever appear when the proxy wrote its own bookkeeping into
# the model-visible prompt.  The harness never produces them, so a hit means the
# projection stopped being a function of the harness's request alone.
PROXY_TEXT_MARKERS: tuple[str, ...] = (
    "<|venus-",
    "venus-structured-content-probe",
    "Native custom-tool metadata",
)
# Placeholder tools the proxy used to invent for capabilities the target model
# cannot execute.  Matched on tool names only: the prefix is plausible inside a
# command's output, but never at the head of a declared tool name.
PROXY_TOOL_NAME_PREFIX = "unavailable_"


class ProxyContentLeak(RuntimeError):
    """A projected sample carried proxy-authored text into the prompt."""


def proxy_marker_leaks(payload: Mapping[str, Any]) -> list[str]:
    """Return every proxy marker found in one projected sample.

    Guarding the write path keeps a projector regression from becoming a
    training sample: the model must never learn to answer a fingerprint that no
    real client sends.
    """
    found: list[str] = []
    body = json.dumps(
        {
            "messages": payload.get("messages"),
            "tools": payload.get("tools"),
            "system": payload.get("system"),
            "instructions": payload.get("instructions"),
            "input": payload.get("input"),
            "contents": payload.get("contents"),
            # Slime Sample rows carry the rendered turn in these two fields.
            "prompt": payload.get("prompt"),
            "response": payload.get("response"),
        },
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    for marker in PROXY_TEXT_MARKERS:
        if marker in body:
            found.append(marker)
    for name in _declared_tool_names(payload):
        if name.startswith(PROXY_TOOL_NAME_PREFIX):
            found.append(f"tool name {name!r}")
    return sorted(set(found))


def _tool_def_names(tools: Any) -> list[str]:
    names: list[str] = []
    for tool in tools if isinstance(tools, list) else []:
        if not isinstance(tool, Mapping):
            continue
        function = tool.get("function")
        if isinstance(function, Mapping) and function.get("name") is not None:
            names.append(str(function["name"]))
        elif tool.get("name") is not None:
            names.append(str(tool["name"]))
        for decl_key in ("functionDeclarations", "function_declarations"):
            for decl in tool.get(decl_key) or []:
                if isinstance(decl, Mapping) and decl.get("name") is not None:
                    names.append(str(decl["name"]))
    return names


def _message_tool_names(items: Any) -> list[str]:
    names: list[str] = []
    for message in items if isinstance(items, list) else []:
        if not isinstance(message, Mapping):
            continue
        if message.get("type") in ("function_call", "custom_tool_call") and message.get("name") is not None:
            names.append(str(message["name"]))
        for call in message.get("tool_calls") or []:
            if not isinstance(call, Mapping):
                continue
            function = call.get("function")
            if isinstance(function, Mapping) and function.get("name") is not None:
                names.append(str(function["name"]))
            elif call.get("name") is not None:
                names.append(str(call["name"]))
        content = message.get("content")
        for block in content if isinstance(content, list) else []:
            if isinstance(block, Mapping) and block.get("type") in ("tool_use", "function_call", "custom_tool_call"):
                if block.get("name") is not None:
                    names.append(str(block["name"]))
        for part in message.get("parts") or []:
            if not isinstance(part, Mapping):
                continue
            for fc_key in ("functionCall", "function_call"):
                fc = part.get(fc_key)
                if isinstance(fc, Mapping) and fc.get("name") is not None:
                    names.append(str(fc["name"]))
    return names


def _declared_tool_names(payload: Mapping[str, Any]) -> list[str]:
    """Collect every tool name the sample declares or calls."""
    names = _tool_def_names(payload.get("tools"))
    for key in ("messages", "input", "contents"):
        names.extend(_message_tool_names(payload.get(key)))
    return names


def _check_layout(layout: str) -> None:
    if layout not in EVIDENCE_LAYOUTS:
        raise ValueError(f"evidence layout must be one of {EVIDENCE_LAYOUTS}, got {layout!r}")


def _session_media(session: RecordedSession | None, media: Mapping[str, MediaBlob] | None) -> dict[str, MediaBlob]:
    blobs = dict(getattr(session, "media", None) or {})
    blobs.update(media or {})
    return blobs


def _inline_media(value: Any, blobs: Mapping[str, MediaBlob]) -> Any:
    """Embed every referenced payload again; a missing blob is an error."""
    digests = collect_media_refs(value)
    missing = digests - set(blobs)
    if missing:
        raise ValueError(f"media references without recorded blobs: {sorted(missing)[:3]}")
    return replace_media_refs(value, blob_resolver(blobs)) if digests else value


def _media_for(
    value: Any,
    blobs: Mapping[str, MediaBlob],
    *,
    media_dir: Path,
    relative_to: Path,
) -> dict[str, dict[str, Any]]:
    """Write the media ``value`` references and return their manifest."""
    digests = collect_media_refs(value)
    if not digests:
        return {}
    missing = digests - set(blobs)
    if missing:
        raise ValueError(f"media references without recorded blobs: {sorted(missing)[:3]}")
    selected = {digest: blobs[digest] for digest in digests}
    names = write_media_files(selected, media_dir)
    return media_manifest(selected, None, media_dir=media_dir, names=names, relative_to=relative_to)


def write_normalized_trace(
    session: RecordedSession,
    path: Path,
    *,
    trajectory_slices: Iterable[TrajectorySlice] = (),
    provider_records: Iterable[dict[str, Any]] = (),
    sft_sample_paths: Iterable[Path] = (),
    compression: str | None = None,
    media: Mapping[str, MediaBlob] | None = None,
    media_dir: Path | None = None,
    layout: str = DEFAULT_EVIDENCE_LAYOUT,
) -> Path:
    """Write the normalized trace.

    ``media`` adds blobs not already on ``session.media`` (e.g. provider call
    records); ``media_dir`` defaults to ``<trace dir>/media``.
    """
    _check_layout(layout)
    provider_by_request_id: dict[str, dict[str, Any]] = {}
    for record in provider_records:
        request_id = str(record.get("request_id") or "")
        if not request_id:
            raise ValueError("provider record is missing request_id")
        if request_id in provider_by_request_id:
            raise ValueError(f"duplicate provider request_id: {request_id}")
        provider_by_request_id[request_id] = record

    turns = []
    for turn in session.turns:
        provider = provider_by_request_id.get(turn.turn_id)
        if provider is not None and provider.get("ok"):
            provider_by_request_id.pop(turn.turn_id)
        else:
            provider = None
        turns.append(
            {
                "turn_id": turn.turn_id,
                "request_messages": turn.request_messages,
                "tools": turn.tools,
                "response_message": turn.response_message,
                "finish_reason": turn.finish_reason,
                "usage": turn.usage,
                "metadata": turn.metadata,
                "has_token_evidence": turn.token_evidence is not None,
                "provider": _provider_projection(provider, turn) if provider is not None else None,
            }
        )

    unmatched = list(provider_by_request_id.values())
    payload = {
        "schema_version": TRACE_SCHEMA_V2,
        "session_id": session.session_id,
        "metadata": session.metadata,
        "turns": turns,
        "trajectories": _trajectory_rows(list(trajectory_slices), list(sft_sample_paths), trace_dir=path.parent),
        "provider_failures": [record for record in unmatched if not record.get("ok")],
        "unmatched_provider_calls": [record for record in unmatched if record.get("ok")],
    }
    blobs = _session_media(session, media)
    if layout == "inline":
        written = _atomic_json(path, _inline_media(payload, blobs), compression=compression)
    else:
        encoded = encode_trace(payload)
        # The pool holds each distinct value once, so scanning it (not the v2
        # document) finds every reference cheaply.
        encoded["media"] = _media_for(
            {
                "pool": encoded["pool"],
                "turns": encoded["turns"],
                "provider_failures": encoded["provider_failures"],
                "unmatched_provider_calls": encoded["unmatched_provider_calls"],
                "metadata": encoded.get("metadata"),
            },
            blobs,
            media_dir=media_dir or path.parent / "media",
            relative_to=path.parent,
        )
        written = _atomic_json(path, encoded, compression=compression)
    _remove_stale_trace_sibling(written, compression=compression)
    return written


def _remove_stale_trace_sibling(path: Path, *, compression: str | None) -> None:
    if compression == "xz" or path.suffix == ".xz":
        if path.suffix == ".xz":
            path.with_suffix("").unlink(missing_ok=True)
    else:
        path.with_name(path.name + ".xz").unlink(missing_ok=True)


def _provider_projection(record: dict[str, Any], turn: Any) -> dict[str, Any]:
    result = {
        key: record[key]
        for key in (
            "request_id",
            "started_at",
            "duration_sec",
            "ok",
            "response_text_bytes",
            "error_type",
            "error",
        )
        if key in record
    }
    request = record.get("request")
    if isinstance(request, dict):
        result["request"] = request
    response = record.get("response")
    if isinstance(response, dict):
        result["response"] = response
    if record.get("finish_reason") is not None:
        result["finish_reason"] = record["finish_reason"]
    if record.get("usage") is not None:
        result["usage"] = record["usage"]
    return result


def _trajectory_rows(
    slices: list[TrajectorySlice], sample_paths: list[Path], *, trace_dir: Path
) -> list[dict[str, Any]]:
    expected = sum(bool(item.trainable_message_indices) for item in slices)
    if len(sample_paths) != expected:
        raise ValueError(
            f"SFT sample path count {len(sample_paths)} does not match trainable trajectory count {expected}"
        )
    sample_iter = iter(sample_paths)
    result = []
    for trajectory_slice in slices:
        sample_path = next(sample_iter) if trajectory_slice.trainable_message_indices else None
        row = {
            "branch_id": trajectory_slice.branch_id,
            "segment_index": trajectory_slice.segment_index,
            "turn_ids": trajectory_slice.turn_ids,
            "trainable_message_indices": trajectory_slice.trainable_message_indices,
            "sample_id": sample_path.stem if sample_path is not None else None,
            "sample_path": (
                Path(os.path.relpath(sample_path, trace_dir)).as_posix() if sample_path is not None else None
            ),
        }
        result.append(row)
    return result


def write_sft_samples(
    slices: list[TrajectorySlice],
    root: Path,
    *,
    session_metadata: dict[str, Any] | None = None,
    media: Mapping[str, MediaBlob] | None = None,
    media_dir: Path | None = None,
    layout: str = DEFAULT_EVIDENCE_LAYOUT,
) -> list[Path]:
    """Write one JSON file per trainable slice plus ``manifest.json``.

    A sample whose messages reference media is written as
    ``venus.sft-sample.v2`` with a ``media`` manifest (``inline`` layout:
    media embedded, ``v1``); every other sample stays ``v1``.  ``media_dir``
    defaults to ``<root>/../media``.
    """
    _check_layout(layout)
    blobs = dict(media or {})
    prepared: list[tuple[Path, dict[str, Any]]] = []
    for index, trajectory_slice in enumerate(item for item in slices if item.trainable_message_indices):
        sample_id = f"sample-{index:06d}"
        payload: dict[str, Any] = {
            "schema_version": SFT_SAMPLE_SCHEMA_V1,
            "sample_id": sample_id,
            "messages": trajectory_slice.messages,
            "tools": trajectory_slice.tools,
            "supervision": {
                "trainable_message_indices": trajectory_slice.trainable_message_indices,
                "target_turn_ids": trajectory_slice.turn_ids,
            },
            "source": {
                "branch_id": trajectory_slice.branch_id,
                "segment_index": trajectory_slice.segment_index,
                **dict(session_metadata or {}),
            },
            "metadata": trajectory_slice.metadata,
        }
        # Validate every slice (markers + media completeness) before touching disk.
        markers = proxy_marker_leaks(payload)
        if markers:
            raise ProxyContentLeak(f"{sample_id} would persist proxy-authored prompt text: {', '.join(markers)}")
        missing = collect_media_refs(payload) - set(blobs)
        if missing:
            raise ValueError(f"media references without recorded blobs: {sorted(missing)[:3]}")
        prepared.append((root / f"{sample_id}.json", payload))

    root.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    resolved_media_dir = media_dir or root.parent / "media"
    for path, payload in prepared:
        if layout == "inline":
            payload = _inline_media(payload, blobs)
        else:
            manifest = _media_for(payload, blobs, media_dir=resolved_media_dir, relative_to=root)
            if manifest:
                payload["schema_version"] = SFT_SAMPLE_SCHEMA_V2
                payload["media"] = manifest
        _atomic_json(path, payload)
        paths.append(path)
    keep_names = {p.name for p in paths}
    for stale in sorted(root.glob("sample-*.json")):
        if stale.name not in keep_names:
            stale.unlink(missing_ok=True)
    metadata = dict(session_metadata or {})
    _atomic_json(
        root / "manifest.json",
        {
            "schema_version": "venus.sft-manifest.v1",
            "sample_count": len(paths),
            "samples": [path.name for path in paths],
            # The gate's verdict travels with the samples.  A loader that globs this
            # directory must be able to drop an excluded session without reaching
            # for the export.json one level up.
            **(
                {
                    "eligible": metadata["eligible"],
                    "exclusion_reason": metadata.get("exclusion_reason"),
                }
                if "eligible" in metadata
                else {}
            ),
        },
    )
    return paths


def _atomic_json(path: Path, payload: dict[str, Any], *, compression: str | None = None) -> Path:
    if compression not in (None, "xz"):
        raise ValueError("normalized trace compression must be None or xz")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        opener = (
            lzma.open(
                temporary,
                "wt",
                encoding="utf-8",
                format=lzma.FORMAT_XZ,
                filters=[{"id": lzma.FILTER_LZMA2, "preset": 3, "dict_size": 16 * 1024 * 1024}],
            )
            if compression == "xz"
            else temporary.open("w", encoding="utf-8")
        )
        with opener as stream:
            for chunk in _json_chunks(payload):
                stream.write(chunk)
            stream.write("\n")
        # After close: the xz stream writes its trailer only then.
        _fsync(temporary)
        os.replace(temporary, path)
        _fsync(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path


def mark_sft_samples_ineligible(root: Path, exclusion_reason: str) -> None:
    """Stamp a failed verdict into every ``sample-*.json`` under ``root``.

    For loaders that glob the sample files: one written before its attempt
    failed still says it is eligible.  Only ``source`` changes; the rest of
    the file keeps its content, key order and layout.
    """
    for path in sorted(root.glob("sample-*.json")):
        try:
            sample = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(sample, dict):
            continue
        source = sample.get("source")
        sample["source"] = {
            **(source if isinstance(source, dict) else {}),
            "eligible": False,
            "exclusion_reason": exclusion_reason,
        }
        _atomic_json(path, sample)


def _fsync(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = [
    "DEFAULT_EVIDENCE_LAYOUT",
    "EVIDENCE_LAYOUTS",
    "mark_sft_samples_ineligible",
    "write_normalized_trace",
    "write_sft_samples",
    "NORMALIZED_TRACE_PATHS",
    "normalized_trace_path",
    "read_normalized_trace",
    "read_sft_sample",
    "checkpoint_trace_relative",
]
