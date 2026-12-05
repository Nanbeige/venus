"""Session terminal statuses, error classification, and batch failure isolation."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from venus.harness.fanout import FanoutPlan


class SessionStatus(str, Enum):  # noqa: UP042
    SUCCEEDED = "succeeded"
    MODEL_ERROR = "model_error"
    TOOL_ERROR = "tool_error"
    VERIFIER_ERROR = "verifier_error"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


class SessionError(RuntimeError):
    def __init__(self, status: SessionStatus, message: str) -> None:
        if status is SessionStatus.SUCCEEDED:
            raise ValueError("SessionError cannot use succeeded status")
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class SessionOutput:
    messages: tuple[Mapping[str, Any], ...]
    score: float
    artifacts: Mapping[str, bytes | str] = field(default_factory=dict)
    metrics: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SessionResult:
    session_id: str
    task_id: str
    harness: str
    status: SessionStatus
    started_at: float
    finished_at: float
    messages: tuple[Mapping[str, Any], ...] = ()
    score: float | None = None
    error: str | None = None
    artifacts: Mapping[str, bytes | str] = field(default_factory=dict)
    metrics: Mapping[str, float] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.status is SessionStatus.SUCCEEDED


Executor = Callable[[FanoutPlan], SessionOutput]


def run_session(plan: FanoutPlan, executor: Executor, *, clock: Callable[[], float] = time.time) -> SessionResult:
    started_at = clock()
    try:
        output = executor(plan)
        messages, score, artifacts, metrics = _validate_and_coerce_output(output)
    except SessionError as exc:
        return _failure(plan, exc.status, str(exc), started_at, clock())
    except TimeoutError as exc:
        return _failure(plan, SessionStatus.TIMED_OUT, str(exc) or "session timed out", started_at, clock())
    except Exception as exc:  # Isolate unexpected harness failures so sibling sessions in the batch keep running.
        return _failure(plan, SessionStatus.MODEL_ERROR, f"{type(exc).__name__}: {exc}", started_at, clock())
    return SessionResult(
        session_id=plan.session_id,
        task_id=plan.task.task_id,
        harness=plan.harness.name,
        status=SessionStatus.SUCCEEDED,
        started_at=started_at,
        finished_at=clock(),
        messages=messages,
        score=score,
        artifacts=artifacts,
        metrics=metrics,
    )


def run_sessions(plans: Sequence[FanoutPlan], executor: Executor) -> tuple[SessionResult, ...]:
    """Capture failures per session so one error does not abort sibling outputs."""

    return tuple(run_session(plan, executor) for plan in plans)


def _validate_and_coerce_output(
    output: Any,
) -> tuple[tuple[dict[str, Any], ...], float, dict[str, bytes | str], dict[str, float]]:
    if not isinstance(output, SessionOutput):
        raise TypeError("Harness executor must return SessionOutput")
    if not output.messages:
        raise SessionError(SessionStatus.MODEL_ERROR, "Harness produced no messages")
    if not all(isinstance(message, Mapping) for message in output.messages):
        raise SessionError(SessionStatus.MODEL_ERROR, "Harness messages must be mapping objects")
    if (
        isinstance(output.score, bool)
        or not isinstance(output.score, (int, float))
        or not math.isfinite(float(output.score))
    ):
        raise SessionError(SessionStatus.VERIFIER_ERROR, "Verifier score must be a finite non-boolean number")
    if not isinstance(output.artifacts, Mapping):
        raise SessionError(SessionStatus.TOOL_ERROR, "Session artifacts must be a mapping")
    if not isinstance(output.metrics, Mapping):
        raise SessionError(SessionStatus.VERIFIER_ERROR, "Session metrics must be a mapping")
    metrics: dict[str, float] = {}
    for key, value in output.metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise SessionError(SessionStatus.VERIFIER_ERROR, f"Metric {key!r} must be a finite non-boolean number")
        metrics[str(key)] = float(value)
    return (
        tuple(dict(message) for message in output.messages),
        float(output.score),
        dict(output.artifacts),
        metrics,
    )


def _failure(
    plan: FanoutPlan,
    status: SessionStatus,
    error: str,
    started_at: float,
    finished_at: float,
) -> SessionResult:
    return SessionResult(
        session_id=plan.session_id,
        task_id=plan.task.task_id,
        harness=plan.harness.name,
        status=status,
        started_at=started_at,
        finished_at=finished_at,
        error=error,
    )


__all__ = [
    "Executor",
    "SessionError",
    "SessionOutput",
    "SessionResult",
    "SessionStatus",
    "run_session",
    "run_sessions",
]
