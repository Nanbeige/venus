"""Shared OPD observability stage vocabulary and tracing helpers."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any
from urllib.parse import urlsplit

from slime.observability.trace_utils import trace_span
from venus.opd.stages import (
    OPD_STAGE_BY_NAME,
    OPD_STAGES,
    OPD_TIMER_STAGES,
    OpdStage,
    is_opd_stage,
    opd_stage_for_timer,
)


def _config_mapping(args: Any, name: str) -> dict[str, Any]:
    value = getattr(args, name, None)
    return dict(value) if isinstance(value, dict) else {}


def _endpoint_identity(endpoint: str | None) -> str | None:
    if not endpoint:
        return None
    value = str(endpoint).strip()
    parsed = urlsplit(value if "://" in value else f"//{value}")
    if parsed.hostname:
        return f"{parsed.hostname}:{parsed.port}" if parsed.port else parsed.hostname
    return None


def opd_trace_attrs(
    args: Any,
    sample: Any,
    stage: str,
    *,
    service_role: str | None = None,
    endpoint: str | None = None,
    request_id: Any = None,
    detail: str | None = None,
    attrs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = getattr(sample, "metadata", None)
    signal = _config_mapping(args, "opd_signal_config")
    strategy = _config_mapping(args, "opd_strategy_config")
    stage_info = OPD_STAGE_BY_NAME.get(stage)
    result: dict[str, Any] = {
        "objective": str(getattr(args, "opd_objective", None) or strategy.get("objective") or "vanilla"),
        "signal_source": str(getattr(args, "opd_signal_source", None) or signal.get("source") or "online_teacher"),
        "service_role": service_role or (stage_info.service_role if stage_info else "orchestrator"),
        "rollout_id": (metadata.get("opd_rollout_id") if isinstance(metadata, dict) else None),
        "group_id": getattr(sample, "group_index", None),
        "sample_id": getattr(sample, "index", None),
    }
    endpoint_id = _endpoint_identity(endpoint)
    if endpoint_id:
        result["server_id"] = endpoint_id
    if request_id is not None:
        result["request_id"] = str(request_id)[:256]
    if detail:
        result["detail"] = str(detail)[:128]
    if attrs:
        result.update(attrs)
    return {key: value for key, value in result.items() if value is not None}


@contextmanager
def opd_trace_span(
    args: Any,
    target: Any,
    stage: str,
    *,
    service_role: str | None = None,
    endpoint: str | None = None,
    request_id: Any = None,
    detail: str | None = None,
    attrs: dict[str, Any] | None = None,
):
    """Trace one canonical OPD stage without changing call semantics."""
    if not bool(getattr(args, "use_opd", False)):
        yield target
        return
    with trace_span(
        target,
        stage,
        attrs=opd_trace_attrs(
            args,
            target,
            stage,
            service_role=service_role,
            endpoint=endpoint,
            request_id=request_id,
            detail=detail,
            attrs=attrs,
        ),
    ) as span:
        yield span


__all__ = [
    "OPD_STAGES",
    "OPD_STAGE_BY_NAME",
    "OPD_TIMER_STAGES",
    "OpdStage",
    "is_opd_stage",
    "opd_stage_for_timer",
    "opd_trace_attrs",
    "opd_trace_span",
]
