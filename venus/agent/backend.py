"""Tokenizer-independent model backend contract for protocol adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ModelTurnResult:
    """Normalized turn output produced by any :class:`ModelBackend`."""

    parsed: Any
    finish_reason: str
    token_evidence: Any = None
    input_tokens: int = 0
    output_tokens: int = 0
    usage: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class ModelBackend(Protocol):
    """Protocol allowing adapters to target SGLang, external APIs, or test fakes."""

    async def generate(
        self,
        *,
        request_id: str,
        session_id: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        body: dict[str, Any],
        session: Any,
    ) -> ModelTurnResult: ...


__all__ = ["ModelBackend", "ModelTurnResult"]
