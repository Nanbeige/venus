"""Stable contracts for managed Harness tool execution."""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

SCHEMA_VERSION = "venus.tool-runtime.v1"


class ToolState(str, Enum):  # noqa: UP042
    ACCEPTED = "accepted"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


class ToolIdempotency(str, Enum):  # noqa: UP042
    UNSAFE = "unsafe"
    WORKSPACE_MUTATION = "workspace_mutation"
    READ_ONLY = "read_only"
    KEYED = "keyed"


@dataclass(frozen=True)
class ToolPolicy:
    timeout_sec: float = 120.0
    max_attempts: int = 1
    backoff_sec: float = 0.0
    idempotency: ToolIdempotency = ToolIdempotency.UNSAFE
    propagate_exceptions: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.timeout_sec, bool)
            or not isinstance(self.timeout_sec, (int, float))
            or not math.isfinite(self.timeout_sec)
            or self.timeout_sec <= 0
        ):
            raise ValueError("tool timeout_sec must be a finite positive number")
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or self.max_attempts < 1:
            raise ValueError("tool max_attempts must be an integer >= 1")
        if (
            isinstance(self.backoff_sec, bool)
            or not isinstance(self.backoff_sec, (int, float))
            or not math.isfinite(self.backoff_sec)
            or self.backoff_sec < 0
        ):
            raise ValueError("tool backoff_sec must be a finite non-negative number")


@dataclass(frozen=True)
class ToolInvocation:
    tool_name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    policy: ToolPolicy = field(default_factory=ToolPolicy)
    invocation_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    tool_call_id: str | None = None
    idempotency_key: str | None = None
    session_id: str | None = None
    harness: str | None = None
    sandbox_id: str | None = None
    upstream_server: str | None = None

    def __post_init__(self) -> None:
        if not self.tool_name.strip():
            raise ValueError("tool_name must not be empty")
        if not isinstance(self.arguments, Mapping):
            raise TypeError("tool arguments must be a mapping")
        if (
            self.policy.idempotency is ToolIdempotency.KEYED
            and self.policy.max_attempts > 1
            and not str(self.idempotency_key or "").strip()
        ):
            raise ValueError("keyed retries require a non-empty idempotency_key")


@dataclass(frozen=True)
class ToolImplementationResult:
    """Optional structured result returned by a native implementation."""

    output: Any = None
    exit_code: int | None = None
    stdout: str | None = None
    stderr: str | None = None


@dataclass(frozen=True)
class ToolResult:
    state: ToolState
    invocation_id: str
    attempts: int
    started_at: float
    ended_at: float
    output: Any = None
    error_type: str | None = None
    error_message: str | None = None
    exit_code: int | None = None
    retryable: bool = False
    schema_version: str = SCHEMA_VERSION


class UnknownToolOutcomeError(RuntimeError):
    """The request may have executed, but no authoritative result arrived."""


__all__ = [
    "SCHEMA_VERSION",
    "ToolIdempotency",
    "ToolImplementationResult",
    "ToolInvocation",
    "ToolPolicy",
    "ToolResult",
    "ToolState",
    "UnknownToolOutcomeError",
]
