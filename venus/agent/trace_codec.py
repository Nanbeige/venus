"""Deduplicated (v3) layout for normalized traces and its lossless decoder.

v3 moves repeated values into a content-addressed ``pool`` and encodes per-turn
message lists as prefix deltas declared explicitly in ``$codec`` (JSON Pointer
-> kind). Large inline media remain ``media://sha256/<hex>`` references backed
by a ``media`` manifest next to the trace.

Standard library only. CLI::

    python -m venus.agent.trace_codec trace/normalized-trace.json | jq '.turns[0]'
    python -m venus.agent.trace_codec samples/sample-000000.json --keep-media
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

from venus.agent.media_store import collect_media_refs, file_resolver, replace_media_refs

TRACE_SCHEMA_V2 = "venus.normalized-trace.v2"
TRACE_SCHEMA_V3 = "venus.normalized-trace.v3"
SFT_SAMPLE_SCHEMA_V1 = "venus.sft-sample.v1"
SFT_SAMPLE_SCHEMA_V2 = "venus.sft-sample.v2"

CODEC_KEY = "$codec"
_MESSAGE_LIST_KEYS = ("messages", "input", "contents")
_AUDIT_BODIES = ("ingress_body", "resolved_body")
_POOL_MIN_CHARS = 256


def _exact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def json_chunks(value: Any, depth: int = 2) -> Iterator[str]:
    """Yield the exact text of ``json.dumps(value, ensure_ascii=False)`` in pieces.

    ``json.dump`` streams but always takes the pure-Python encoder, and
    ``json.dumps`` is fast but holds the whole document: an inline trace of a
    long multimodal session is several GB. Containers down to ``depth`` are
    therefore written member by member, each member in one C-encoder pass, so
    the peak is one turn (or pool entry, or sample message) rather than the
    file.
    """
    if depth > 0 and isinstance(value, dict) and value and all(type(key) is str for key in value):
        opening = "{"
        for key, item in value.items():
            yield f"{opening}{json.dumps(key, ensure_ascii=False)}: "
            yield from json_chunks(item, depth - 1)
            opening = ", "
        yield "}"
    elif depth > 0 and isinstance(value, (list, tuple)) and value:
        opening = "["
        for item in value:
            yield opening
            yield from json_chunks(item, depth - 1)
            opening = ", "
        yield "]"
    else:
        yield json.dumps(value, ensure_ascii=False)


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _unescape(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def _clone(value: Any) -> Any:
    """Fresh containers for a JSON tree; immutable leaves are shared."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return value


class _Encoder:
    def __init__(self) -> None:
        self.pool: dict[str, Any] = {}
        self.channels: dict[str, list[str]] = {}

    def pool_id(self, value: Any, text: str | None = None) -> str:
        text = _exact_json(value) if text is None else text
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]
        self.pool.setdefault(key, value)
        return key

    def ids(self, values: list[Any]) -> list[str]:
        return [self.pool_id(value) for value in values]

    def delta(self, channel: str, values: list[Any]) -> dict[str, Any]:
        ids = self.ids(values)
        previous = self.channels.get(channel, [])
        keep = 0
        limit = min(len(previous), len(ids))
        while keep < limit and previous[keep] == ids[keep]:
            keep += 1
        self.channels[channel] = ids
        return {"keep": keep, "add": ids[keep:]}

    def body(
        self,
        body: Mapping[str, Any],
        pointer: str,
        channel: str | None,
        codec: dict[str, str],
    ) -> dict[str, Any]:
        encoded = dict(body)
        for key, value in body.items():
            path = f"{pointer}/{_escape(key)}"
            if key in _MESSAGE_LIST_KEYS and isinstance(value, list):
                if channel is None:
                    encoded[key] = self.ids(value)
                    codec[path] = "ids"
                else:
                    name = f"{channel}/{_escape(key)}"
                    encoded[key] = self.delta(name, value)
                    codec[path] = f"delta:{name}"
            elif isinstance(value, (list, dict, str)) and value:
                text = _exact_json(value)
                if len(text) >= _POOL_MIN_CHARS:
                    encoded[key] = self.pool_id(value, text)
                    codec[path] = "pool"
        return encoded

    def provider_record(self, record: Mapping[str, Any], channel: str | None) -> dict[str, Any]:
        encoded = dict(record)
        codec: dict[str, str] = {}
        request = record.get("request")
        if isinstance(request, Mapping):
            encoded["request"] = self.body(request, "/request", f"{channel}/request" if channel else None, codec)
        if codec:
            encoded[CODEC_KEY] = codec
        return encoded

    def turn(self, turn: Mapping[str, Any]) -> dict[str, Any]:
        encoded = dict(turn)
        codec: dict[str, str] = {}
        if isinstance(turn.get("request_messages"), list):
            encoded["request_messages"] = self.delta("request_messages", turn["request_messages"])
            codec["/request_messages"] = "delta:request_messages"
        if isinstance(turn.get("tools"), list):
            encoded["tools"] = self.pool_id(turn["tools"])
            codec["/tools"] = "pool"
        metadata = turn.get("metadata")
        audit = metadata.get("protocol_audit") if isinstance(metadata, Mapping) else None
        if isinstance(audit, Mapping):
            new_audit = dict(audit)
            for name in _AUDIT_BODIES:
                body = audit.get(name)
                if isinstance(body, Mapping):
                    new_audit[name] = self.body(
                        body, f"/metadata/protocol_audit/{name}", f"protocol_audit/{name}", codec
                    )
            encoded["metadata"] = {**metadata, "protocol_audit": new_audit}
        provider = turn.get("provider")
        if isinstance(provider, Mapping):
            encoded_provider = self.provider_record(provider, "provider")
            for path, kind in encoded_provider.pop(CODEC_KEY, {}).items():
                codec[f"/provider{path}"] = kind
            encoded["provider"] = encoded_provider
        if codec:
            encoded[CODEC_KEY] = codec
        return encoded


def encode_trace(payload: Mapping[str, Any], *, media: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Encode a v2 normalized trace document as v3."""
    if payload.get("schema_version") != TRACE_SCHEMA_V2:
        raise ValueError("encode_trace expects a v2 normalized trace document")
    encoder = _Encoder()
    result: dict[str, Any] = {}
    for key, value in payload.items():
        if key == "schema_version":
            result[key] = TRACE_SCHEMA_V3
        elif key == "turns":
            result[key] = [encoder.turn(turn) for turn in value]
        elif key in ("provider_failures", "unmatched_provider_calls"):
            result[key] = [encoder.provider_record(record, None) for record in value]
        else:
            result[key] = value
    result["pool"] = encoder.pool
    result["media"] = dict(media or {})
    return result


def _decode_delta(
    value: Any,
    channel: str,
    channels: dict[str, list[str]],
    pool: Mapping[str, Any],
) -> list[Any]:
    if not isinstance(value, Mapping) or "keep" not in value or "add" not in value:
        raise ValueError(f"invalid delta entry for channel {channel!r} in v3 normalized trace")
    prev = channels.get(channel, [])
    keep = value["keep"]
    if isinstance(keep, bool) or not isinstance(keep, int) or keep < 0 or keep > len(prev):
        raise ValueError(f"invalid delta keep count {keep!r} for channel {channel!r} (previous length {len(prev)})")
    add = value["add"]
    if not isinstance(add, list):
        raise ValueError(f"invalid delta add list for channel {channel!r}")
    ids = prev[:keep] + list(add)
    channels[channel] = ids
    return [_clone(pool[item]) for item in ids]


def _decode_record(record: Mapping[str, Any], pool: Mapping[str, Any], channels: dict[str, list[str]]) -> dict:
    decoded = _clone({key: value for key, value in record.items() if key != CODEC_KEY})
    codec = record.get(CODEC_KEY) or {}
    if not isinstance(codec, Mapping):
        raise ValueError("invalid $codec in v3 normalized trace")
    for pointer, kind in codec.items():
        tokens = [_unescape(token) for token in str(pointer).split("/")[1:]]
        if not tokens:
            raise ValueError("invalid $codec pointer in v3 normalized trace")
        parent: Any = decoded
        for token in tokens[:-1]:
            parent = parent[token]
        slot = tokens[-1]
        value = parent[slot]
        if kind == "pool":
            parent[slot] = _clone(pool[value])
        elif kind == "ids":
            parent[slot] = [_clone(pool[item]) for item in value]
        elif isinstance(kind, str) and kind.startswith("delta:"):
            parent[slot] = _decode_delta(value, kind[len("delta:") :], channels, pool)
        else:
            raise ValueError(f"unknown $codec kind in v3 normalized trace: {kind!r}")
    return decoded


def decode_trace(
    payload: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
    resolve_media: bool = True,
    resolver: Callable[[str], str] | None = None,
    allowed_root: Path | None = None,
) -> Any:
    """Rebuild the exact v2 document from a v3 trace (v2 input is returned as is).

    When ``resolve_media=True``, any unresolved ``media://sha256/`` reference in
    media slots raises ``ValueError`` even if the ``media`` manifest is empty.
    """
    if not isinstance(payload, Mapping) or payload.get("schema_version") != TRACE_SCHEMA_V3:
        return payload
    pool = payload.get("pool") or {}
    channels: dict[str, list[str]] = {}
    result: dict[str, Any] = {}
    for key, value in payload.items():
        if key in ("pool", "media"):
            continue
        if key == "schema_version":
            result[key] = TRACE_SCHEMA_V2
        elif key == "turns":
            result[key] = [_decode_record(turn, pool, channels) for turn in value]
        elif key in ("provider_failures", "unmatched_provider_calls"):
            result[key] = [_decode_record(record, pool, {}) for record in value]
        else:
            result[key] = _clone(value)
    media = payload.get("media") or {}
    if resolve_media:
        refs = collect_media_refs(result)
        if refs or resolver is not None:
            if resolver is None:
                if base_dir is None:
                    raise ValueError("resolving media references requires the trace directory")
                media_root = (
                    allowed_root
                    if allowed_root is not None
                    else (base_dir.parent if base_dir.name == "trace" else base_dir)
                )
                resolver = file_resolver(media, base_dir, allowed_root=media_root)
            result = replace_media_refs(result, resolver)
    return result


def decode_sft_sample(
    payload: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
    resolve_media: bool = True,
    allowed_root: Path | None = None,
) -> Any:
    """Return the v1 view of an SFT sample, resolving media references."""
    if not isinstance(payload, Mapping) or payload.get("schema_version") != SFT_SAMPLE_SCHEMA_V2:
        return payload
    if not resolve_media:
        return payload
    if base_dir is None:
        raise ValueError("resolving media references requires the sample directory")
    media_root = (
        allowed_root if allowed_root is not None else (base_dir.parent if base_dir.name == "samples" else base_dir)
    )
    resolver = file_resolver(payload.get("media") or {}, base_dir, allowed_root=media_root)
    result = {key: value for key, value in payload.items() if key != "media"}
    result = replace_media_refs(result, resolver)
    result["schema_version"] = SFT_SAMPLE_SCHEMA_V1
    return result


def _load(path: Path) -> Any:
    opener = lzma.open(path, "rt", encoding="utf-8") if path.suffix == ".xz" else path.open(encoding="utf-8")
    with opener as stream:
        return json.load(stream)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m venus.agent.trace_codec",
        description=(
            "Print a normalized trace (v2 view) or SFT sample (v1 view) as JSON on stdout. "
            "v2 traces and v1 samples are printed unchanged."
        ),
    )
    parser.add_argument("path", type=Path, help="normalized-trace.json[.xz] or samples/sample-*.json")
    parser.add_argument(
        "--keep-media",
        action="store_true",
        help="keep media://sha256/ references instead of inlining the base64 payloads",
    )
    parser.add_argument("--indent", type=int, default=None, help="pretty-print with this indentation")
    args = parser.parse_args(argv)
    payload = _load(args.path)
    resolve = not args.keep_media
    if isinstance(payload, Mapping) and payload.get("schema_version") == SFT_SAMPLE_SCHEMA_V2:
        decoded = decode_sft_sample(payload, base_dir=args.path.parent, resolve_media=resolve)
    else:
        decoded = decode_trace(payload, base_dir=args.path.parent, resolve_media=resolve)
    if args.indent is None:
        for chunk in json_chunks(decoded):
            sys.stdout.write(chunk)
    else:
        json.dump(decoded, sys.stdout, ensure_ascii=False, indent=args.indent)
    sys.stdout.write("\n")
    return 0


__all__ = [
    "SFT_SAMPLE_SCHEMA_V1",
    "SFT_SAMPLE_SCHEMA_V2",
    "TRACE_SCHEMA_V2",
    "TRACE_SCHEMA_V3",
    "decode_sft_sample",
    "decode_trace",
    "encode_trace",
    "json_chunks",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
