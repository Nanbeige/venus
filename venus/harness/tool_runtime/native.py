"""Code-side registry for trusted native Harness tools."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .contracts import ToolPolicy

NativeToolHandler = Callable[["NativeToolContext", Mapping[str, Any]], Awaitable[Any]]
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class NativeToolContext:
    session_id: str | None = None
    harness: str | None = None
    sandbox_id: str | None = None
    workdir: str | None = None


@dataclass(frozen=True)
class NativeToolDefinition:
    name: str
    description: str
    input_schema: Mapping[str, Any]
    handler: NativeToolHandler
    policy: ToolPolicy = field(default_factory=ToolPolicy)

    def __post_init__(self) -> None:
        if not _TOOL_NAME.fullmatch(self.name):
            raise ValueError(f"invalid native tool name: {self.name!r}")
        if not self.description.strip():
            raise ValueError("native tool description must not be empty")
        if not isinstance(self.input_schema, Mapping):
            raise TypeError("native tool input_schema must be a mapping")
        if not callable(self.handler):
            raise TypeError("native tool handler must be callable")

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.input_schema),
            },
        }


class NativeToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, NativeToolDefinition] = {}
        self._frozen = False

    def register(self, definition: NativeToolDefinition) -> None:
        if self._frozen:
            raise RuntimeError("native tool registry is frozen")
        if definition.name in self._tools:
            raise ValueError(f"duplicate native tool registration: {definition.name}")
        self._tools[definition.name] = definition

    def freeze(self) -> None:
        self._frozen = True

    def resolve(self, name: str) -> NativeToolDefinition:
        try:
            return self._tools[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._tools))
            raise ValueError(f"unknown native tool {name!r}; registered: {available}") from exc

    def definitions(self) -> MappingProxyType[str, NativeToolDefinition]:
        return MappingProxyType(dict(self._tools))


__all__ = [
    "NativeToolContext",
    "NativeToolDefinition",
    "NativeToolHandler",
    "NativeToolRegistry",
]
