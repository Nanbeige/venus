"""Production Harness session lifecycle: checkpoint/resume, media verification, and evidence commit."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from venus.agent.media_store import blob_resolver, collect_media_refs, file_resolver, replace_media_refs
from venus.agent.session import RecordedSession, SessionMaterialization
from venus.agent.trace_codec import TRACE_SCHEMA_V3
from venus.agent.trace_paths import checkpoint_trace_relative, read_normalized_trace
from venus.harness.session import SessionStatus
from venus.harness.sft import (
    DEFAULT_EVIDENCE_LAYOUT,
    EVIDENCE_LAYOUTS,
    mark_sft_samples_ineligible,
    write_normalized_trace,
    write_sft_samples,
)
from venus.harness.verifier import BusinessVerification, BusinessVerifier
from venus.sandbox.protocol import EXIT_TIME_BUDGET_EXCEEDED, Sandbox


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def _safe_bundle_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\x00" in relative or "\\" in relative:
        raise ValueError(f"Harness completed artifact path is unsafe: {relative!r}")
    rel_path = PurePosixPath(relative)
    if rel_path.is_absolute() or ".." in rel_path.parts or not rel_path.parts:
        raise ValueError(f"Harness completed artifact path escapes bundle root: {relative!r}")
    resolved_root = root.resolve()
    candidate = (resolved_root / rel_path.as_posix()).resolve()
    if candidate == resolved_root or resolved_root not in candidate.parents:
        raise ValueError(f"Harness completed artifact path escapes bundle root: {relative!r}")
    return candidate


def verify_trace_media(root: Path, trace_relative: str) -> None:
    """Verify every media file referenced by a deduplicated v3 trace manifest."""
    trace = _safe_bundle_path(root, trace_relative)
    try:
        raw = read_normalized_trace(trace, expand=False)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Harness completed artifact failed integrity verification: {trace_relative}") from exc
    if not isinstance(raw, Mapping) or raw.get("schema_version") != TRACE_SCHEMA_V3:
        return
    manifest = raw.get("media")
    manifest_map = manifest if isinstance(manifest, Mapping) else {}
    referenced = collect_media_refs({k: v for k, v in raw.items() if k != "media"})
    missing = referenced - set(manifest_map)
    if missing:
        raise ValueError(
            f"Harness completed artifact failed integrity verification: {trace_relative} missing media {sorted(missing)[0]}"
        )
    for media_digest, entry in manifest_map.items():
        try:
            file_resolver({media_digest: entry}, trace.parent, allowed_root=root)(media_digest)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            location = entry.get("path") if isinstance(entry, Mapping) else media_digest
            raise ValueError(
                f"Harness completed artifact failed integrity verification: {trace_relative} media {location}"
            ) from exc


def verify_checkpoint_artifacts(
    root: Path,
    hashes: Mapping[str, str],
    *,
    normalized_trace: str | None = None,
) -> None:
    """Authenticate checkpoint artifact digests and verify any deduplicated trace media files."""
    if not isinstance(hashes, Mapping) or not hashes:
        raise ValueError("Harness checkpoint is missing artifact hashes")
    if normalized_trace is not None:
        _safe_bundle_path(root, normalized_trace)
    trace_key = checkpoint_trace_relative(hashes, normalized_trace=normalized_trace)
    for relative, digest in hashes.items():
        path = _safe_bundle_path(root, relative)
        if not path.is_file() or _sha256_file(path) != digest:
            raise ValueError(f"Harness completed artifact failed integrity verification: {relative}")
    if trace_key in hashes:
        verify_trace_media(root, trace_key)


def commit_failed_bundle(
    staging: Path,
    *,
    exclusion_reason: str,
    status: SessionStatus = SessionStatus.TOOL_ERROR,
    error: str = "",
) -> Path:
    """Mark a failed session bundle ineligible in both manifest and per-sample JSON files."""
    samples_dir = staging / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = samples_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest = loaded
        except (OSError, ValueError):
            manifest = {}
    if not manifest:
        manifest = {"schema_version": "venus.sft-manifest.v1", "sample_count": 0, "samples": []}
    _atomic_json(manifest_path, {**manifest, "eligible": False, "exclusion_reason": exclusion_reason})
    mark_sft_samples_ineligible(samples_dir, exclusion_reason)
    (samples_dir / "slime-samples.json").unlink(missing_ok=True)
    return _atomic_json(
        staging / "checkpoint.json",
        {
            "schema_version": "venus.harness-checkpoint.v1",
            "status": status.value,
            "eligible": False,
            "exclusion_reason": exclusion_reason,
            "error": error,
        },
    )


@dataclass
class LifecycleContext:
    """Inputs required to run and checkpoint one sandboxed harness session."""

    task_id: str
    session_id: str
    output_dir: Path
    harness: Any
    prompt: str
    workdir: str = "/workspace"
    time_budget_sec: int = 600
    evidence_layout: str = DEFAULT_EVIDENCE_LAYOUT
    native_trace_compression: str | None = None
    verifier: BusinessVerifier | None = None
    verifier_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.evidence_layout not in EVIDENCE_LAYOUTS:
            raise ValueError(f"evidence_layout must be one of {EVIDENCE_LAYOUTS}, got {self.evidence_layout!r}")
        if self.native_trace_compression not in (None, "xz"):
            raise ValueError("native_trace_compression must be None or 'xz'")


@dataclass(frozen=True)
class LifecycleResult:
    """Structured outcome of a checkpointed harness lifecycle run."""

    task_id: str
    session_id: str
    status: SessionStatus
    reward: float
    exit_code: int
    duration_s: float
    output_dir: Path
    resumed: bool = False
    trace_path: Path | None = None
    sample_paths: tuple[Path, ...] = ()
    verification: BusinessVerification | None = None
    error: str = ""


def _proxy_messages(recorded: RecordedSession | None, media: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    if recorded is None:
        return []
    messages: list[dict[str, Any]] = []
    for turn in recorded.turns:
        req = [dict(row) for row in turn.request_messages]
        resp = dict(turn.response_message)
        if not messages or (len(req) >= len(messages) and req[: len(messages)] == messages):
            messages = [*req, resp]
        else:
            common = 0
            limit = min(len(messages), len(req))
            while common < limit and messages[common] == req[common]:
                common += 1
            messages.extend(req[common:])
            messages.append(resp)
    if media:
        messages = replace_media_refs(messages, blob_resolver(media))
    return messages


def try_resume_checkpoint(context: LifecycleContext) -> LifecycleResult | None:
    """Resume a previously completed session if all checkpoint artifacts and media pass integrity verification."""
    ckpt_path = context.output_dir / "checkpoint.json"
    if not ckpt_path.is_file():
        return None
    try:
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if not isinstance(ckpt, Mapping):
            return None
        if ckpt.get("status") != SessionStatus.SUCCEEDED.value:
            return None
        if ckpt.get("task_id") != context.task_id or ckpt.get("session_id") != context.session_id:
            return None
        hashes = ckpt.get("artifact_hashes") or {}
        verify_checkpoint_artifacts(
            context.output_dir,
            hashes,
            normalized_trace=ckpt.get("normalized_trace"),
        )
        raw_samples = ckpt.get("sample_paths") or ()
        sample_paths: list[Path] = []
        for rel in raw_samples:
            safe = _safe_bundle_path(context.output_dir, str(rel))
            if str(rel) not in hashes:
                return None
            sample_paths.append(safe)
        trace_rel = ckpt.get("normalized_trace")
        trace_path = _safe_bundle_path(context.output_dir, str(trace_rel)) if trace_rel else None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return LifecycleResult(
        task_id=context.task_id,
        session_id=context.session_id,
        status=SessionStatus.SUCCEEDED,
        reward=float(ckpt.get("reward", 0.0)),
        exit_code=int(ckpt.get("exit_code", 0)),
        duration_s=0.0,
        output_dir=context.output_dir,
        resumed=True,
        trace_path=trace_path,
        sample_paths=tuple(sample_paths),
    )


async def _invoke_verifier(
    verifier: Any,
    sb: Sandbox,
    *,
    context: LifecycleContext,
    messages: list[dict[str, Any]],
) -> BusinessVerification:
    verify_fn = getattr(verifier, "verify", None)
    if callable(verify_fn):
        call_kwargs: dict[str, Any] = {
            "workdir": context.workdir,
            "messages": messages,
            "kwargs": context.verifier_kwargs,
        }
        try:
            params = inspect.signature(verify_fn).parameters
            if "session_artifact_root" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            ):
                call_kwargs["session_artifact_root"] = context.output_dir
        except (TypeError, ValueError):
            pass
        return await verify_fn(sb, **call_kwargs)
    raise AttributeError(f"Verifier {type(verifier).__name__!r} has no callable verify() method")


def _commit_evidence_sync(
    *,
    context: LifecycleContext,
    out_dir: Path,
    trace_rel: str,
    recorded: RecordedSession | None,
    slices: list[Any],
    media_blobs: Mapping[str, Any],
    exit_code: int,
    reward: float,
    succeeded: bool,
    status: SessionStatus,
    exclusion_reason: str | None,
) -> tuple[list[Path], Path | None]:
    session_meta: dict[str, Any] = {
        "task_id": context.task_id,
        "session_id": context.session_id,
        "eligible": succeeded,
        "reward": reward,
    }
    if not succeeded and exclusion_reason:
        session_meta["exclusion_reason"] = exclusion_reason
    sample_paths = write_sft_samples(
        slices,
        out_dir / "samples",
        media=media_blobs,
        media_dir=out_dir / "media",
        layout=context.evidence_layout,
        session_metadata=session_meta,
    )
    trace_path: Path | None = None
    artifact_hashes: dict[str, str] = {}
    if recorded is not None:
        trace_path = write_normalized_trace(
            recorded,
            out_dir / trace_rel,
            trajectory_slices=slices,
            sft_sample_paths=sample_paths,
            compression=context.native_trace_compression,
            media=media_blobs,
            media_dir=out_dir / "media",
            layout=context.evidence_layout,
        )
        artifact_hashes[trace_rel] = _sha256_file(trace_path)
    for sample_path in sample_paths:
        artifact_hashes[sample_path.relative_to(out_dir).as_posix()] = _sha256_file(sample_path)
    manifest_path = out_dir / "samples/manifest.json"
    if manifest_path.is_file():
        artifact_hashes["samples/manifest.json"] = _sha256_file(manifest_path)

    checkpoint: dict[str, Any] = {
        "schema_version": "venus.harness-checkpoint.v1",
        "task_id": context.task_id,
        "session_id": context.session_id,
        "status": status.value,
        "eligible": succeeded,
        "exit_code": exit_code,
        "reward": reward,
        "normalized_trace": trace_rel if trace_path is not None else None,
        "sample_paths": [p.relative_to(out_dir).as_posix() for p in sample_paths],
        "artifact_hashes": artifact_hashes,
    }
    if not succeeded and exclusion_reason:
        checkpoint["exclusion_reason"] = exclusion_reason
    _atomic_json(out_dir / "checkpoint.json", checkpoint)
    return sample_paths, trace_path


async def run_lifecycle(
    context: LifecycleContext,
    *,
    sandbox: Sandbox,
    adapter_url: str,
    finalize_session: Callable[[], Awaitable[SessionMaterialization]] | None = None,
    prepare_workspace: Callable[[Sandbox, str], Awaitable[None]] | None = None,
) -> LifecycleResult:
    """Execute one checkpointed harness attempt with verification and atomic evidence materialization."""
    resumed = try_resume_checkpoint(context)
    if resumed is not None:
        return resumed

    t0 = time.monotonic()
    out_dir = context.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_rel = (
        "trace/normalized-trace.json.xz" if context.native_trace_compression == "xz" else "trace/normalized-trace.json"
    )

    try:
        async with sandbox as sb:
            if prepare_workspace is not None:
                await prepare_workspace(sb, context.workdir)
            exit_code = int(
                await context.harness.run(
                    sb,
                    workdir=context.workdir,
                    session_id=context.session_id,
                    adapter_url=adapter_url,
                    time_budget_sec=context.time_budget_sec,
                    prompt=context.prompt,
                )
            )
            materialized = await finalize_session() if finalize_session is not None else None
            recorded = materialized.recorded_session if materialized is not None else None
            slices = list(materialized.trajectory_slices) if materialized is not None else []
            media_blobs = dict(getattr(recorded, "media", None) or {})
            messages = _proxy_messages(recorded, media_blobs)

            verification: BusinessVerification | None = None
            reward = 0.0
            if context.verifier is not None:
                verification = await _invoke_verifier(context.verifier, sb, context=context, messages=messages)
                reward = float(verification.reward)

            succeeded = exit_code == 0
            if succeeded:
                status = SessionStatus.SUCCEEDED
                exclusion_reason = None
            elif exit_code in (-1, EXIT_TIME_BUDGET_EXCEEDED):
                status = SessionStatus.TIMED_OUT
                exclusion_reason = "timeout"
            else:
                status = SessionStatus.TOOL_ERROR
                exclusion_reason = f"harness_exit_{exit_code}"

            sample_paths, trace_path = await asyncio.to_thread(
                _commit_evidence_sync,
                context=context,
                out_dir=out_dir,
                trace_rel=trace_rel,
                recorded=recorded,
                slices=slices,
                media_blobs=media_blobs,
                exit_code=exit_code,
                reward=reward,
                succeeded=succeeded,
                status=status,
                exclusion_reason=exclusion_reason,
            )
            return LifecycleResult(
                task_id=context.task_id,
                session_id=context.session_id,
                status=status,
                reward=reward,
                exit_code=exit_code,
                duration_s=round(time.monotonic() - t0, 3),
                output_dir=out_dir,
                trace_path=trace_path,
                sample_paths=tuple(sample_paths),
                verification=verification,
                error="" if succeeded else f"harness exited with code {exit_code}",
            )
    except asyncio.CancelledError:
        commit_failed_bundle(out_dir, exclusion_reason="cancelled", status=SessionStatus.CANCELLED, error="cancelled")
        raise
    except Exception as exc:
        commit_failed_bundle(out_dir, exclusion_reason="lifecycle_error", error=str(exc))
        return LifecycleResult(
            task_id=context.task_id,
            session_id=context.session_id,
            status=SessionStatus.TOOL_ERROR,
            reward=0.0,
            exit_code=1,
            duration_s=round(time.monotonic() - t0, 3),
            output_dir=out_dir,
            error=str(exc),
        )
    except BaseException as exc:
        commit_failed_bundle(
            out_dir,
            exclusion_reason="interrupted",
            status=SessionStatus.CANCELLED,
            error=type(exc).__name__,
        )
        raise


__all__ = [
    "LifecycleContext",
    "LifecycleResult",
    "commit_failed_bundle",
    "run_lifecycle",
    "try_resume_checkpoint",
    "verify_checkpoint_artifacts",
    "verify_trace_media",
]
