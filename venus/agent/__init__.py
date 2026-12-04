"""Venus multimodal agent recording, backend contract, and v3 trace codec."""

from __future__ import annotations

from venus.agent.adapter_mixin import VenusSessionMixin
from venus.agent.adapters import make_venus_adapter_class
from venus.agent.backend import ModelBackend, ModelTurnResult
from venus.agent.media_store import (
    MEDIA_PART_TYPES,
    MEDIA_REF_PREFIX,
    MIN_INTERN_CHARS,
    MediaBlob,
    SessionMediaStore,
    blob_resolver,
    collect_media_refs,
    file_resolver,
    media_manifest,
    media_ref,
    parse_media_ref,
    replace_media_refs,
    string_digest,
    write_media_files,
)
from venus.agent.session import RecordedSession, RecordedTurn, SessionMaterialization, TrajectorySlice
from venus.agent.trace_codec import (
    SFT_SAMPLE_SCHEMA_V1,
    SFT_SAMPLE_SCHEMA_V2,
    TRACE_SCHEMA_V2,
    TRACE_SCHEMA_V3,
    decode_sft_sample,
    decode_trace,
    encode_trace,
)
from venus.agent.trace_paths import (
    NORMALIZED_TRACE_PATHS,
    checkpoint_trace_relative,
    normalized_trace_path,
    read_normalized_trace,
    read_sft_sample,
)

__all__ = [
    "MEDIA_PART_TYPES",
    "MEDIA_REF_PREFIX",
    "MIN_INTERN_CHARS",
    "MediaBlob",
    "ModelBackend",
    "VenusSessionMixin",
    "make_venus_adapter_class",
    "ModelTurnResult",
    "NORMALIZED_TRACE_PATHS",
    "RecordedSession",
    "RecordedTurn",
    "SFT_SAMPLE_SCHEMA_V1",
    "SFT_SAMPLE_SCHEMA_V2",
    "SessionMaterialization",
    "SessionMediaStore",
    "TRACE_SCHEMA_V2",
    "TRACE_SCHEMA_V3",
    "TrajectorySlice",
    "blob_resolver",
    "checkpoint_trace_relative",
    "collect_media_refs",
    "decode_sft_sample",
    "decode_trace",
    "encode_trace",
    "file_resolver",
    "media_manifest",
    "media_ref",
    "normalized_trace_path",
    "parse_media_ref",
    "read_normalized_trace",
    "read_sft_sample",
    "replace_media_refs",
    "string_digest",
    "write_media_files",
]
