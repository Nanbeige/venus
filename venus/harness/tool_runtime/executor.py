"""Reliable tool execution shared by native tools and the MCP Gateway.

Enforces per-invocation wall-clock timeouts, idempotency-gated retries (`READ_ONLY`
or non-empty `KEYED`), structured failure state classification (`FAILED`, `TIMED_OUT`,
`UNKNOWN`, `CANCELLED`), and best-effort event-sink emission.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .contracts import (
    SCHEMA_VERSION,
    ToolIdempotency,
    ToolImplementationResult,
    ToolInvocation,
    ToolResult,
    ToolState,
    UnknownToolOutcomeError,
)
from .events import EventSink, preview

_TIMEOUT_ERRORS = (TimeoutError, asyncio.TimeoutError)  # noqa: UP041


@dataclass(slots=True)
class _EventFields:
    """Structured lifecycle payload emitted to the event sink for one state transition."""

    state: ToolState
    attempt: int
    started_at: float | None = None
    ended_at: float | None = None
    output: Any = None
    error_type: str | None = None
    error_message: str | None = None
    exit_code: int | None = None
    retryable: bool | None = None
    stdout: str | None = None
    stderr: str | None = None


class ToolExecutor:
    def __init__(self, sink: EventSink | None = None, *, logger=None) -> None:
        self.sink = sink
        self.logger = logger or logging.getLogger(__name__)

    async def execute(
        self,
        invocation: ToolInvocation,
        implementation: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> ToolResult:
        started_at = time.time()
        self._emit(invocation, _EventFields(state=ToolState.ACCEPTED, attempt=0))
        last_exception: BaseException | None = None

        for attempt in range(1, invocation.policy.max_attempts + 1):
            done, result, exc = await self._run_attempt(invocation, implementation, attempt, started_at, args, kwargs)
            if done:
                assert result is not None
                return result
            last_exception = exc
            if invocation.policy.backoff_sec:
                try:
                    await asyncio.sleep(invocation.policy.backoff_sec * attempt)
                except asyncio.CancelledError:
                    self._emit(
                        invocation,
                        _EventFields(
                            state=ToolState.CANCELLED,
                            attempt=attempt,
                            started_at=started_at,
                            ended_at=time.time(),
                            retryable=False,
                        ),
                    )
                    raise

        if last_exception is not None:
            raise AssertionError("tool executor exhausted attempts without a result") from last_exception
        raise AssertionError("tool executor ran no attempts")

    async def _run_attempt(
        self,
        invocation: ToolInvocation,
        implementation: Callable[..., Any],
        attempt: int,
        started_at: float,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[bool, ToolResult | None, BaseException | None]:
        attempt_started = time.time()
        self._emit(invocation, _EventFields(state=ToolState.RUNNING, attempt=attempt, started_at=attempt_started))
        try:
            value = await asyncio.wait_for(
                self._invoke(implementation, *args, **kwargs),
                timeout=invocation.policy.timeout_sec,
            )
        except asyncio.CancelledError:
            self._emit(
                invocation,
                _EventFields(
                    state=ToolState.CANCELLED,
                    attempt=attempt,
                    started_at=attempt_started,
                    ended_at=time.time(),
                    retryable=False,
                ),
            )
            raise
        except UnknownToolOutcomeError as exc:
            result = self._failure_result(
                invocation, ToolState.UNKNOWN, attempt, started_at, time.time(), exc, retryable=False
            )
            self._emit_result(invocation, result, attempt_started)
            return True, self._maybe_raise(invocation, result, exc), exc
        except (*_TIMEOUT_ERRORS, Exception) as exc:
            state = ToolState.TIMED_OUT if isinstance(exc, _TIMEOUT_ERRORS) else ToolState.FAILED
            retryable = self._retry_allowed(invocation, attempt)
            result = self._failure_result(
                invocation, state, attempt, started_at, time.time(), exc, retryable=retryable
            )
            self._emit_result(invocation, result, attempt_started)
            if not retryable:
                return True, self._maybe_raise(invocation, result, exc), exc
            return False, None, exc

        structured = value if isinstance(value, ToolImplementationResult) else ToolImplementationResult(output=value)
        result = ToolResult(
            state=ToolState.SUCCEEDED,
            invocation_id=invocation.invocation_id,
            attempts=attempt,
            started_at=started_at,
            ended_at=time.time(),
            output=structured.output,
            exit_code=structured.exit_code,
        )
        self._emit_result(invocation, result, attempt_started, stdout=structured.stdout, stderr=structured.stderr)
        return True, result, None

    @staticmethod
    async def _invoke(implementation: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        is_async = inspect.iscoroutinefunction(implementation) or (
            callable(implementation)
            and not inspect.isfunction(implementation)
            and not inspect.ismethod(implementation)
            and inspect.iscoroutinefunction(implementation.__call__)
        )
        if is_async:
            return await implementation(*args, **kwargs)
        value = await asyncio.to_thread(implementation, *args, **kwargs)
        if inspect.isawaitable(value):
            return await value
        return value

    @staticmethod
    def _retry_allowed(invocation: ToolInvocation, attempt: int) -> bool:
        if attempt >= invocation.policy.max_attempts:
            return False
        if invocation.policy.idempotency is ToolIdempotency.READ_ONLY:
            return True
        if invocation.policy.idempotency is ToolIdempotency.KEYED:
            return bool(str(invocation.idempotency_key or "").strip())
        return False

    @staticmethod
    def _failure_result(
        invocation: ToolInvocation,
        state: ToolState,
        attempts: int,
        started_at: float,
        ended_at: float,
        error: BaseException,
        *,
        retryable: bool,
    ) -> ToolResult:
        return ToolResult(
            state=state,
            invocation_id=invocation.invocation_id,
            attempts=attempts,
            started_at=started_at,
            ended_at=ended_at,
            error_type=type(error).__name__,
            error_message=str(error) or state.value,
            retryable=retryable,
        )

    @staticmethod
    def _maybe_raise(invocation: ToolInvocation, result: ToolResult, error: Exception) -> ToolResult:
        if invocation.policy.propagate_exceptions:
            raise error
        return result

    def _emit_result(
        self,
        invocation: ToolInvocation,
        result: ToolResult,
        attempt_started: float,
        *,
        stdout: str | None = None,
        stderr: str | None = None,
    ) -> None:
        self._emit(
            invocation,
            _EventFields(
                state=result.state,
                attempt=result.attempts,
                started_at=attempt_started,
                ended_at=result.ended_at,
                output=result.output,
                error_type=result.error_type,
                error_message=result.error_message,
                exit_code=result.exit_code,
                retryable=result.retryable,
                stdout=stdout,
                stderr=stderr,
            ),
        )

    def _emit(self, invocation: ToolInvocation, fields: _EventFields) -> None:
        event: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "invocation_id": invocation.invocation_id,
            "tool_call_id": invocation.tool_call_id,
            "session_id": invocation.session_id,
            "harness": invocation.harness,
            "sandbox_id": invocation.sandbox_id,
            "upstream_server": invocation.upstream_server,
            "tool_name": invocation.tool_name,
            "attempt": fields.attempt,
            "state": fields.state.value,
            "started_at": fields.started_at,
            "ended_at": fields.ended_at,
            "arguments_preview": preview(dict(invocation.arguments)),
            "result_preview": None if fields.output is None else preview(fields.output),
            "stdout_preview": None if fields.stdout is None else preview(fields.stdout),
            "stderr_preview": None if fields.stderr is None else preview(fields.stderr),
            "error_type": fields.error_type,
            "error_preview": None if fields.error_message is None else preview(fields.error_message),
            "exit_code": fields.exit_code,
            "retryable": fields.retryable,
        }
        self._safe_emit(event)

    def _safe_emit(self, event: Mapping[str, Any]) -> None:
        if self.sink is None:
            return
        try:
            self.sink.emit(event)
        except Exception as exc:
            self.logger.warning("tool event sink failed: %s", preview(str(exc), limit=512))


__all__ = ["ToolExecutor"]
