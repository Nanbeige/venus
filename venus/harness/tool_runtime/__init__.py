"""Execution runtime used by the fixed terminal-loop native tool."""

from .builtins import create_builtin_native_registry, execute_bash
from .contracts import (
    SCHEMA_VERSION,
    ToolIdempotency,
    ToolImplementationResult,
    ToolInvocation,
    ToolPolicy,
    ToolResult,
    ToolState,
    UnknownToolOutcomeError,
)
from .events import EventSink, JsonlEventSink, preview, redact
from .executor import ToolExecutor
from .native import NativeToolContext, NativeToolDefinition, NativeToolRegistry

__all__ = [
    "SCHEMA_VERSION",
    "EventSink",
    "JsonlEventSink",
    "NativeToolContext",
    "NativeToolDefinition",
    "NativeToolRegistry",
    "ToolExecutor",
    "ToolIdempotency",
    "ToolImplementationResult",
    "ToolInvocation",
    "ToolPolicy",
    "ToolResult",
    "ToolState",
    "UnknownToolOutcomeError",
    "create_builtin_native_registry",
    "execute_bash",
    "preview",
    "redact",
]
