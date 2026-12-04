"""Zero-overhead optional bridge to an already-active ``venus_insight`` runtime."""

from __future__ import annotations

import json
import logging
import sys
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class RuntimeEventCategory(str, Enum):
    INFRA = "infra"


class RuntimeEventPhase(str, Enum):
    START = "start"
    END = "end"
    INSTANT = "instant"


def emit_runtime_event(
    category: str | RuntimeEventCategory,
    event_type: str,
    phase: str | RuntimeEventPhase = RuntimeEventPhase.INSTANT,
    *,
    step: int | None = None,
    outcome: str | None = None,
    resource_id: str = "",
    detail: Any = None,
) -> None:
    """Emit a runtime event when ``venus_insight`` is already active in-process.

    Never imports ``venus_insight`` eagerly and never disrupts training on failure.
    """
    rt = sys.modules.get("venus_insight.integrations.slime.runtime")
    if rt is None or not hasattr(rt, "log_engine_event"):
        return
    cat = category.value if isinstance(category, Enum) else str(category)
    ph = phase.value if isinstance(phase, Enum) else str(phase)
    payload: dict[str, Any] = {"category": cat}
    if step is not None:
        payload["step"] = int(step)
    if outcome is not None:
        payload["outcome"] = str(outcome)
    if detail is not None:
        payload["detail"] = detail
    try:
        rt.log_engine_event(
            event_type,
            resource_id=resource_id or cat,
            phase=ph,
            detail=json.dumps(payload, sort_keys=True, default=str),
        )
    except Exception:
        logger.debug("Optional venus_insight emit failed for %s", event_type, exc_info=True)


def log_r3_routing(args: Any, *, step: int, rollout_routed_experts: Any) -> None:
    """Optionally forward R3 routing experts to an active ``venus_insight`` integration."""
    if not getattr(args, "use_insight", False):
        return
    try:
        from venus_insight.integrations.slime import log_r3_routing as _log_r3_routing

        _log_r3_routing(args, step=step, rollout_routed_experts=rollout_routed_experts)
    except Exception:
        logger.debug("Optional venus_insight log_r3_routing failed at step %s", step, exc_info=True)


__all__ = ["RuntimeEventCategory", "RuntimeEventPhase", "emit_runtime_event", "log_r3_routing"]
