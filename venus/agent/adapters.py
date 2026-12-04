"""Concrete Venus-extended Slime protocol adapters.

Bound lazily via ``__getattr__`` so importing :mod:`venus.agent` or
:mod:`venus.agent.adapters` remains free of ``slime``/GPU runtime dependencies.
"""

from __future__ import annotations

import importlib
from functools import cache
from typing import TYPE_CHECKING, Any

from venus.agent.adapter_mixin import VenusSessionMixin

if TYPE_CHECKING:
    from slime.agent.adapters.anthropic import AnthropicAdapter
    from slime.agent.adapters.openai import OpenAIAdapter
    from slime.agent.adapters.responses import ResponsesAdapter

    class VenusOpenAIAdapter(VenusSessionMixin, OpenAIAdapter): ...

    class VenusAnthropicAdapter(VenusSessionMixin, AnthropicAdapter): ...

    class VenusResponsesAdapter(VenusSessionMixin, ResponsesAdapter): ...


_ADAPTER_BASES: dict[str, tuple[str, str]] = {
    "VenusOpenAIAdapter": ("slime.agent.adapters.openai", "OpenAIAdapter"),
    "VenusAnthropicAdapter": ("slime.agent.adapters.anthropic", "AnthropicAdapter"),
    "VenusResponsesAdapter": ("slime.agent.adapters.responses", "ResponsesAdapter"),
}


def _anthropic_session_error(self: Any, status: int, message: str) -> Any:
    """Format strict-session rejections using the Anthropic Messages API error envelope."""
    del self
    from aiohttp import web

    error_type = "authentication_error" if status == 401 else "not_found_error"
    return web.json_response(
        {"type": "error", "error": {"type": error_type, "message": message}},
        status=status,
    )


_ADAPTER_OVERRIDES: dict[str, dict[str, Any]] = {
    "VenusAnthropicAdapter": {"_session_error": _anthropic_session_error},
}


@cache
def make_venus_adapter_class(name: str) -> type[Any]:
    """Compose :class:`VenusSessionMixin` with the named upstream Slime adapter on demand."""
    if name not in _ADAPTER_BASES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, base_name = _ADAPTER_BASES[name]
    base_cls = getattr(importlib.import_module(module_name), base_name)
    namespace: dict[str, Any] = {
        "__module__": __name__,
        "__doc__": (
            f"Venus-enabled ``{base_name}`` layering session recording, media deduplication, "
            "strict session credentials, and pluggable ``ModelBackend`` support."
        ),
        **_ADAPTER_OVERRIDES.get(name, {}),
    }
    return type(name, (VenusSessionMixin, base_cls), namespace)


def __getattr__(name: str) -> Any:
    if name in _ADAPTER_BASES:
        value = make_venus_adapter_class(name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *_ADAPTER_BASES])


__all__ = sorted(["make_venus_adapter_class", *_ADAPTER_BASES])
