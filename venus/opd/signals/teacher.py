from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from venus.opd.observability import opd_trace_span
from venus.opd.rollout.teacher_client import get_teacher_client


@dataclass(frozen=True)
class TeacherSignal:
    response: dict[str, Any]
    log_probs: torch.Tensor
    topk_ids: torch.Tensor | None = None
    topk_log_probs: torch.Tensor | None = None


def _encoded_images(sample: Any) -> list[Any] | None:
    multimodal_inputs = getattr(sample, "multimodal_inputs", None)
    images = multimodal_inputs.get("images") if isinstance(multimodal_inputs, dict) else None
    if not images:
        return None
    from slime.utils.processing_utils import encode_image_for_rollout_engine

    return [encode_image_for_rollout_engine(image) for image in images]


async def score_teacher(
    args: Any,
    sample: Any,
    *,
    url: str | None = None,
    input_ids: Sequence[int] | None = None,
    topk: int | None = None,
    timeout: float | None = None,
    service_role: str = "teacher",
) -> TeacherSignal:
    response_length = int(getattr(sample, "response_length", 0) or 0)
    if topk is None:
        topk = int(getattr(args, "opd_monitor_topk", 0) or 0)
    endpoint = str(url or getattr(args, "rm_url", "") or "")
    client = get_teacher_client(
        endpoint,
        timeout_seconds=float(
            timeout if timeout is not None else getattr(args, "opd_teacher_timeout_seconds", 3600.0)
        ),
        max_connections=int(getattr(args, "opd_teacher_max_connections", 64)),
        retries=int(getattr(args, "opd_teacher_retries", 3)),
    )
    stage = "opd.reference_inference" if service_role == "reference" else "opd.teacher_inference"
    with opd_trace_span(
        args,
        sample,
        stage,
        service_role=service_role,
        endpoint=endpoint,
    ) as span:
        audit_started = time.time()
        score = await client.score_tokens(
            sample.tokens if input_ids is None else input_ids,
            response_length=response_length,
            topk=topk,
            image_data=_encoded_images(sample),
        )
        response = score.response if isinstance(score.response, dict) else {}
        audit_dir = os.environ.get("VENUS_ONPOLICY_TEACHER_AUDIT_DIR")
        if audit_dir:
            tokens = [int(x) for x in (sample.tokens if input_ids is None else input_ids)]
            row = {
                "sample_index": getattr(sample, "index", None),
                "group_index": getattr(sample, "group_index", None),
                "weight_versions": getattr(sample, "weight_versions", None),
                "teacher_artifact_sha256": os.environ.get("VENUS_ONPOLICY_TEACHER_SHA256"),
                "endpoint": endpoint,
                "started": audit_started,
                "finished": time.time(),
                "input_ids": tokens,
                "response_length": response_length,
                "input_ids_sha256": hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest(),
                "teacher_log_probs": score.log_probs,
                "raw_response": response,
                "mode": "live teacher scores current quantized-student sampled tokens; no offline cache",
            }
            root = Path(audit_dir)
            root.mkdir(parents=True, exist_ok=True)
            with (root / (str(os.getpid()) + ".jsonl")).open("a") as f:
                f.write(json.dumps(row) + "\n")
            if hasattr(span, "set"):
                span.set("student_tokens_sha256", row["input_ids_sha256"])
                span.set("teacher_artifact_sha256", row["teacher_artifact_sha256"])
                span.set("teacher_scored_response_tokens", response_length)
                span.set("teacher_input_tokens", len(tokens))
        request_id = response.get("id") or response.get("request_id")
        if request_id is not None and hasattr(span, "set"):
            span.set("request_id", str(request_id)[:256])
    return TeacherSignal(
        response=dict(score.response),
        log_probs=torch.tensor(score.log_probs, dtype=torch.float32),
        topk_ids=(None if score.topk_ids is None else torch.tensor(score.topk_ids, dtype=torch.long)),
        topk_log_probs=(
            None if score.topk_log_probs is None else torch.tensor(score.topk_log_probs, dtype=torch.float32)
        ),
    )


def attach_teacher_signal(sample: Any, signal: TeacherSignal) -> None:
    sample.teacher_log_probs = signal.log_probs
    if signal.topk_ids is not None:
        sample.teacher_topk_ids = signal.topk_ids
        sample.teacher_topk_log_probs = signal.topk_log_probs
