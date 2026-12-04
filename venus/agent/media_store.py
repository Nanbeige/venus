"""Content-addressed storage for large inline media in recorded evidence.

Recorded copies of a turn replace large canonical base64 payloads inside
visible media parts with short ``media://sha256/<hex>`` references. Each
distinct payload is stored once per session as decoded bytes, so resending
full multimodal histories every turn costs one copy per distinct asset
instead of O(turns * copies).

Model-bound requests are never modified: interning runs only on private
recording snapshots. This module uses only the Python standard library so
standalone trace readers, exporters, and CPU unit tests can import it without
pulling in GPU training frameworks.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import hashlib
import mimetypes
import os
import re
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MEDIA_REF_PREFIX = "media://sha256/"
MIN_INTERN_CHARS = 4096
_REF_PATTERN = re.compile(r"media://sha256/([0-9a-f]{64})")

MEDIA_PART_TYPES = frozenset(
    {
        "image",
        "image_url",
        "input_image",
        "audio",
        "audio_url",
        "input_audio",
        "video",
        "video_url",
        "input_video",
        "file",
        "input_file",
        "document",
        "pdf",
    }
)
_GEMINI_MEDIA_KEYS = ("inlineData", "inline_data", "fileData", "file_data")
_MESSAGE_LIST_KEYS = ("messages", "input", "contents")
_SYSTEM_KEYS = ("system", "systemInstruction", "system_instruction")
_OUTPUT_ITEM_TYPES = frozenset({"function_call_output", "custom_tool_call_output"})
_CONTAINER_KEYS = frozenset(
    {
        "request_messages",
        "response_message",
        "response",
        "choices",
        "message",
        "candidates",
        "turns",
        "provider_failures",
        "unmatched_provider_calls",
        "ingress_body",
        "resolved_body",
        "protocol_audit",
        "provider",
        "request",
        "metadata",
    }
)

_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", ".png", "image/png"),
    (b"\xff\xd8\xff", ".jpg", "image/jpeg"),
    (b"GIF87a", ".gif", "image/gif"),
    (b"GIF89a", ".gif", "image/gif"),
    (b"%PDF", ".pdf", "application/pdf"),
)


def media_ref(digest: str) -> str:
    return f"{MEDIA_REF_PREFIX}{digest}"


def parse_media_ref(value: Any) -> str | None:
    """Return the digest of an exact media reference string, else ``None``."""
    if isinstance(value, str) and len(value) == len(MEDIA_REF_PREFIX) + 64:
        match = _REF_PATTERN.fullmatch(value)
        if match is not None:
            return match.group(1)
    return None


def string_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical_b64decode(payload: str) -> bytes | None:
    """Decode base64 only when re-encoding reproduces ``payload`` exactly."""
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        return None
    if base64.b64encode(raw).decode("ascii") != payload:
        return None
    return raw


@dataclass(frozen=True)
class MediaBlob:
    """One distinct inline base64 payload stored as decoded bytes."""

    digest: str
    prefix: str
    data: bytes
    mime: str | None = None
    encoding: str = "base64"
    data_digest: str = ""

    def __post_init__(self) -> None:
        if not self.data_digest:
            object.__setattr__(self, "data_digest", hashlib.sha256(self.data).hexdigest())

    @classmethod
    def from_string(cls, value: str, digest: str | None = None) -> MediaBlob | None:
        """Return a blob for a canonical base64 payload, else ``None``."""
        if value.startswith("data:"):
            comma = value.find(",")
            header = value[: comma + 1] if comma > 0 else ""
            if not header or ";base64" not in header.lower():
                return None
            raw = _canonical_b64decode(value[comma + 1 :])
            if raw is None:
                return None
            mime = header[5:].split(";", 1)[0].split(",", 1)[0].strip().lower() or None
            return cls(digest or string_digest(value), header, raw, mime)
        raw = _canonical_b64decode(value)
        if raw is None:
            return None
        return cls(digest or string_digest(value), "", raw, _sniff_mime(raw))

    def original(self) -> str:
        return self.prefix + base64.b64encode(self.data).decode("ascii")

    @property
    def extension(self) -> str:
        for magic, extension, _ in _MAGIC:
            if self.data.startswith(magic):
                return extension
        if self.data[:4] == b"RIFF" and self.data[8:12] == b"WEBP":
            return ".webp"
        if self.data[:4] == b"RIFF" and self.data[8:12] == b"WAVE":
            return ".wav"
        if self.data[4:8] == b"ftyp":
            return ".mp4"
        guessed = mimetypes.guess_extension(self.mime) if self.mime else None
        return guessed or ".bin"

    @property
    def filename(self) -> str:
        return f"{self.data_digest}{self.extension}"

    def manifest_entry(self, path: str) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "path": path,
            "encoding": self.encoding,
            "bytes": len(self.data),
        }
        if self.prefix:
            entry["prefix"] = self.prefix
        if self.mime:
            entry["mime"] = self.mime
        return entry


def _sniff_mime(raw: bytes) -> str | None:
    for magic, _, mime in _MAGIC:
        if raw.startswith(magic):
            return mime
    return None


def _is_media_part(part: Mapping[str, Any]) -> bool:
    kind = part.get("type")
    if isinstance(kind, str) and kind in MEDIA_PART_TYPES:
        return True
    return any(isinstance(part.get(key), Mapping) for key in _GEMINI_MEDIA_KEYS)


def _is_output_item(mapping: Mapping[str, Any]) -> bool:
    return mapping.get("type") in _OUTPUT_ITEM_TYPES or "call_id" in mapping or "tool_call_id" in mapping


class _MediaSlotWalker:
    """Walk only visible media part slots (mirrors ``_Interner`` scope).

    Plain text messages, tool arguments, schemas, and metadata are never
    treated as media slots, so literal ``media://sha256/<64hex>`` strings
    in user text or source code are never misinterpreted as references.
    """

    def __init__(self, visit_str: Callable[[str], str], *, min_chars: int = 0) -> None:
        self.visit_str = visit_str
        self.min_chars = min_chars

    def transform_root(self, value: Any, *, in_place: bool) -> Any:
        return self._transform_container(value, in_place=in_place)

    def _transform_pool(self, value: Any, *, in_place: bool) -> Any:
        if not isinstance(value, dict):
            return value
        if in_place:
            for item in value.values():
                self._transform_container(item, in_place=True)
            return value
        return {k: self._transform_container(item, in_place=False) for k, item in value.items()}

    def _transform_dict_in_place(self, mapping: dict[str, Any]) -> None:
        if _is_media_part(mapping):
            self._transform_strings(mapping, in_place=True)
            return
        if "role" in mapping or "content" in mapping or "parts" in mapping or "output" in mapping:
            self._transform_message(mapping, in_place=True)
        for key, data in mapping.items():
            if key in _MESSAGE_LIST_KEYS and isinstance(data, list):
                for item in data:
                    self._transform_message(item, in_place=True)
            elif key in _SYSTEM_KEYS:
                self._transform_content(data, in_place=True)
            elif key == "pool":
                self._transform_pool(data, in_place=True)
            elif key in _CONTAINER_KEYS:
                self._transform_container(data, in_place=True)

    def _transform_dict_copy(self, mapping: dict[str, Any]) -> dict[str, Any]:
        if _is_media_part(mapping):
            return self._transform_strings(mapping, in_place=False)
        out: dict[str, Any] = {}
        is_output_item = _is_output_item(mapping)
        for key, data in mapping.items():
            if key in _MESSAGE_LIST_KEYS and isinstance(data, list):
                out[key] = [self._transform_message(item, in_place=False) for item in data]
            elif key in _SYSTEM_KEYS or key in ("content", "parts"):
                out[key] = self._transform_content(data, in_place=False)
            elif key == "output" and is_output_item:
                out[key] = self._transform_content(data, in_place=False)
            elif key == "pool":
                out[key] = self._transform_pool(data, in_place=False)
            elif key in _CONTAINER_KEYS:
                out[key] = self._transform_container(data, in_place=False)
            else:
                out[key] = data
        return out

    def _transform_container(self, value: Any, *, in_place: bool) -> Any:
        if isinstance(value, list):
            if in_place:
                for item in value:
                    self._transform_container(item, in_place=True)
                return value
            return [self._transform_container(item, in_place=False) for item in value]
        if isinstance(value, dict):
            if in_place:
                self._transform_dict_in_place(value)
                return value
            return self._transform_dict_copy(value)
        return value

    def _transform_message(self, item: Any, *, in_place: bool) -> Any:
        if not isinstance(item, dict):
            return item
        if _is_media_part(item):
            return self._transform_strings(item, in_place=in_place)
        if in_place:
            for key in ("content", "parts"):
                if key in item:
                    self._transform_content(item[key], in_place=True)
            if "output" in item and _is_output_item(item):
                self._transform_content(item["output"], in_place=True)
            return item
        out = dict(item)
        for key in ("content", "parts"):
            if key in out:
                out[key] = self._transform_content(out[key], in_place=False)
        if "output" in out and _is_output_item(out):
            out["output"] = self._transform_content(out["output"], in_place=False)
        return out

    def _transform_content(self, value: Any, *, in_place: bool) -> Any:
        if isinstance(value, list):
            if in_place:
                for part in value:
                    if isinstance(part, dict):
                        self._transform_part(part, in_place=True)
                return value
            return [self._transform_part(part, in_place=False) if isinstance(part, dict) else part for part in value]
        if isinstance(value, dict):
            return self._transform_part(value, in_place=in_place)
        return value

    def _transform_part(self, part: dict[str, Any], *, in_place: bool) -> dict[str, Any]:
        if _is_media_part(part):
            return self._transform_strings(part, in_place=in_place)
        keys: list[str] = []
        if part.get("type") == "tool_result" and "content" in part:
            keys.append("content")
        if "parts" in part:
            keys.append("parts")
        if "output" in part and _is_output_item(part):
            keys.append("output")
        if not keys:
            return part
        if in_place:
            for key in keys:
                self._transform_content(part[key], in_place=True)
            return part
        out = dict(part)
        for key in keys:
            out[key] = self._transform_content(out[key], in_place=False)
        return out

    def _transform_value(self, value: Any, *, in_place: bool) -> Any:
        if isinstance(value, str) and len(value) >= self.min_chars:
            return self.visit_str(value)
        if isinstance(value, (dict, list)):
            return self._transform_strings(value, in_place=in_place)
        return value

    def _transform_strings(self, node: Any, *, in_place: bool) -> Any:
        if isinstance(node, dict):
            if not in_place:
                return {k: self._transform_value(v, in_place=False) for k, v in node.items()}
            for key, value in node.items():
                node[key] = self._transform_value(value, in_place=True)
            return node
        if isinstance(node, list):
            if not in_place:
                return [self._transform_value(v, in_place=False) for v in node]
            for index, value in enumerate(node):
                node[index] = self._transform_value(value, in_place=True)
            return node
        return node


class SessionMediaStore:
    """Thread-safe per-session blob table with optional per-session memory cap.

    Callers should read blobs via :meth:`blobs` (non-destructive snapshot) and
    reclaim memory explicitly via :meth:`drop` once session finalization
    completes, avoiding dual-``pop`` races when an adapter and provider bridge
    share one store.
    """

    def __init__(
        self,
        *,
        min_chars: int = MIN_INTERN_CHARS,
        max_session_bytes: int | None = None,
    ) -> None:
        if min_chars < len(MEDIA_REF_PREFIX) + 64:
            raise ValueError("min_chars must exceed the reference length")
        if max_session_bytes is not None and max_session_bytes <= 0:
            raise ValueError("max_session_bytes must be positive")
        self.min_chars = min_chars
        self.max_session_bytes = max_session_bytes
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, MediaBlob]] = {}
        self._inline: dict[str, set[str]] = {}
        self._bytes: dict[str, dict[str, bytes]] = {}
        self._session_bytes_used: dict[str, int] = {}

    def intern(self, value: Any, session_id: str, *, digest_cache: dict[int, tuple[str, str]] | None = None) -> Any:
        """Replace large inline media strings in ``value`` in place and return it."""

        def put(text: str) -> str:
            cached = digest_cache.get(id(text)) if digest_cache is not None else None
            if cached is not None and cached[0] is text:
                digest = cached[1]
            else:
                digest = string_digest(text)
                if digest_cache is not None:
                    digest_cache[id(text)] = (text, digest)
            with self._lock:
                if digest in self._sessions.get(session_id, {}):
                    return media_ref(digest)
                if digest in self._inline.get(session_id, ()):
                    return text
            blob = MediaBlob.from_string(text, digest)
            with self._lock:
                if blob is None:
                    self._inline.setdefault(session_id, set()).add(digest)
                    return text
                session_bytes = self._bytes.setdefault(session_id, {})
                existing = session_bytes.get(blob.data_digest)
                if existing is None:
                    used = self._session_bytes_used.get(session_id, 0)
                    if self.max_session_bytes is not None and used + len(blob.data) > self.max_session_bytes:
                        # Keep inline rather than exceeding the configured memory cap.
                        return text
                    session_bytes[blob.data_digest] = blob.data
                    self._session_bytes_used[session_id] = used + len(blob.data)
                    shared = blob.data
                else:
                    shared = existing
                if shared is not blob.data:
                    blob = dataclasses.replace(blob, data=shared)
                self._sessions.setdefault(session_id, {}).setdefault(digest, blob)
            return media_ref(digest)

        _MediaSlotWalker(put, min_chars=self.min_chars).transform_root(value, in_place=True)
        return value

    def blobs(self, session_id: str) -> dict[str, MediaBlob]:
        with self._lock:
            return dict(self._sessions.get(session_id, {}))

    def session_bytes(self, session_id: str) -> int:
        with self._lock:
            return self._session_bytes_used.get(session_id, 0)

    def pop(self, session_id: str) -> dict[str, MediaBlob]:
        with self._lock:
            self._inline.pop(session_id, None)
            self._bytes.pop(session_id, None)
            self._session_bytes_used.pop(session_id, None)
            return self._sessions.pop(session_id, {})

    def drop(self, session_id: str) -> None:
        with self._lock:
            self._inline.pop(session_id, None)
            self._bytes.pop(session_id, None)
            self._session_bytes_used.pop(session_id, None)
            self._sessions.pop(session_id, None)


def collect_media_refs(
    value: Any,
    found: set[str] | None = None,
    *,
    scoped: bool = True,
) -> set[str]:
    """Return every media digest referenced in ``value``.

    When ``scoped=True`` (default), only visible media part slots are scanned
    so literal ``media://sha256/<64hex>`` strings inside plain text messages or
    tool arguments are not misclassified as unresolved media references.
    """
    found = set() if found is None else found
    if scoped:

        def _record(text: str) -> str:
            digest = parse_media_ref(text)
            if digest is not None:
                found.add(digest)
            return text

        _MediaSlotWalker(_record, min_chars=len(MEDIA_REF_PREFIX) + 64).transform_root(value, in_place=False)
        return found

    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            digest = parse_media_ref(node)
            if digest is not None:
                found.add(digest)
        elif isinstance(node, dict):
            stack.extend(node.values())
        elif isinstance(node, (list, tuple)):
            stack.extend(node)
    return found


def replace_media_refs(
    value: Any,
    resolve: Callable[[str], str],
    *,
    scoped: bool = True,
) -> Any:
    """Return a copy of JSON-like ``value`` with media references replaced."""
    if scoped:

        def _replace(text: str) -> str:
            digest = parse_media_ref(text)
            return resolve(digest) if digest is not None else text

        return _MediaSlotWalker(_replace, min_chars=len(MEDIA_REF_PREFIX) + 64).transform_root(value, in_place=False)

    if isinstance(value, str):
        digest = parse_media_ref(value)
        return resolve(digest) if digest is not None else value
    if isinstance(value, dict):
        return {key: replace_media_refs(item, resolve, scoped=False) for key, item in value.items()}
    if isinstance(value, list):
        return [replace_media_refs(item, resolve, scoped=False) for item in value]
    if isinstance(value, tuple):
        return tuple(replace_media_refs(item, resolve, scoped=False) for item in value)
    return value


def blob_resolver(blobs: Mapping[str, MediaBlob]) -> Callable[[str], str]:
    """Resolve references from in-memory blobs; unknown digests stay references."""
    cache: dict[str, str] = {}

    def resolve(digest: str) -> str:
        if digest not in cache:
            blob = blobs.get(digest)
            cache[digest] = blob.original() if blob is not None else media_ref(digest)
        return cache[digest]

    return resolve


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_media_files(blobs: Mapping[str, MediaBlob], directory: Path) -> dict[str, str]:
    """Write each distinct payload once atomically (with ``fsync``) as ``<data_digest><ext>``."""
    names: dict[str, str] = {}
    if not blobs:
        return names
    directory.mkdir(parents=True, exist_ok=True)
    by_data: dict[str, str] = {}
    for digest, blob in blobs.items():
        if blob.data_digest in by_data:
            names[digest] = by_data[blob.data_digest]
            continue
        path = directory / blob.filename
        names[digest] = by_data[blob.data_digest] = path.name
        if path.is_file() and path.stat().st_size == len(blob.data):
            if hashlib.sha256(path.read_bytes()).hexdigest() == blob.data_digest:
                continue
        temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
        try:
            with temporary.open("wb") as stream:
                stream.write(blob.data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    return names


def media_manifest(
    blobs: Mapping[str, MediaBlob],
    digests: set[str] | None,
    *,
    media_dir: Path,
    names: Mapping[str, str],
    relative_to: Path,
) -> dict[str, dict[str, Any]]:
    """Manifest entries for ``digests`` with paths relative to a JSON file's directory."""
    selected = sorted(blobs if digests is None else digests & set(blobs))
    manifest: dict[str, dict[str, Any]] = {}
    for digest in selected:
        path = Path(os.path.relpath(media_dir / names[digest], relative_to)).as_posix()
        manifest[digest] = blobs[digest].manifest_entry(path)
    return manifest


def _resolve_contained_path(base_dir: Path, rel_path: str, allowed_root: Path | None = None) -> Path:
    """Resolve ``base_dir / rel_path`` and reject path traversal outside ``allowed_root``."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("media manifest entry requires a non-empty string 'path'")
    if os.path.isabs(rel_path):
        raise ValueError(f"absolute media path is not allowed: {rel_path!r}")
    root = (allowed_root if allowed_root is not None else base_dir).resolve()
    resolved = (base_dir / rel_path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"media path escapes allowed bundle directory: {rel_path!r}")
    return resolved


def file_resolver(
    manifest: Mapping[str, Mapping[str, Any]],
    base_dir: Path,
    *,
    allowed_root: Path | None = None,
) -> Callable[[str], str]:
    """Resolve references from a manifest with containment and SHA-256 verification."""
    cache: dict[str, str] = {}

    def resolve(digest: str) -> str:
        if digest in cache:
            return cache[digest]
        entry = manifest.get(digest)
        if not isinstance(entry, Mapping):
            raise ValueError(f"media reference {digest} is missing from the media manifest")
        if entry.get("encoding", "base64") != "base64":
            raise ValueError(f"unsupported media encoding for {digest}: {entry.get('encoding')!r}")
        raw_path = entry.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"media reference {digest} is missing a valid 'path' in the media manifest")
        target = _resolve_contained_path(base_dir, raw_path, allowed_root=allowed_root)
        if target.is_dir():
            raise ValueError(f"media path for {digest} points to a directory: {raw_path!r}")
        data = target.read_bytes()
        text = str(entry.get("prefix") or "") + base64.b64encode(data).decode("ascii")
        if string_digest(text) != digest:
            raise ValueError(f"media file for {digest} does not reproduce its digest")
        cache[digest] = text
        return text

    return resolve


__all__ = [
    "MEDIA_PART_TYPES",
    "MEDIA_REF_PREFIX",
    "MIN_INTERN_CHARS",
    "MediaBlob",
    "SessionMediaStore",
    "blob_resolver",
    "collect_media_refs",
    "file_resolver",
    "media_manifest",
    "media_ref",
    "parse_media_ref",
    "replace_media_refs",
    "string_digest",
    "write_media_files",
]
