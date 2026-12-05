"""Immutable Venus-v1 Harness compatibility catalog."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

AdapterProtocol = Literal[
    "openai_chat",
    "openai_responses",
    "anthropic_messages",
    "gemini_generate_content",
    "structured_jsonrpc",
    "fixture",
]
McpTransportName = Literal["stdio", "streamable-http", "sse"]


@dataclass(frozen=True)
class HarnessCatalogEntry:
    harness: str
    export_name: str
    adapter: str | None
    protocol: AdapterProtocol
    mcp_transports: frozenset[McpTransportName] = frozenset()
    skills: bool = False
    project_bundle: bool = False


def _entry(
    module: str,
    export: str,
    adapter: str | None = "VenusOpenAIAdapter",
    protocol: AdapterProtocol = "openai_chat",
    *,
    mcp: tuple[McpTransportName, ...] = (),
    skills: bool = False,
    project_bundle: bool = False,
) -> HarnessCatalogEntry:
    return HarnessCatalogEntry(
        f"venus.harnesses.{module}:{export}",
        export,
        f"venus.agent.adapters:{adapter}" if adapter else None,
        protocol,
        frozenset(mcp),
        skills,
        project_bundle,
    )


_ALL = ("stdio", "streamable-http", "sse")
_HTTP = ("stdio", "streamable-http")
HARNESS_CATALOG = MappingProxyType(
    {
        "aider": _entry("aider", "AiderHarness", mcp=("stdio",), skills=True),
        "claude-code": _entry(
            "claude_code", "ClaudeCodeHarness", "VenusAnthropicAdapter", "anthropic_messages", mcp=_ALL, skills=True
        ),
        "claude-code-install-from-binary": _entry(
            "claude_code_install_from_binary",
            "ClaudeCodeInstallFromBinaryHarness",
            "VenusAnthropicAdapter",
            "anthropic_messages",
            mcp=_ALL,
            skills=True,
        ),
        "cline-cli": _entry(
            "cline_cli", "ClineCliHarness", "VenusResponsesAdapter", "openai_responses", mcp=_ALL, skills=True
        ),
        "codex": _entry("codex", "CodexHarness", "VenusResponsesAdapter", "openai_responses", mcp=_HTTP, skills=True),
        "gemini-cli": _entry("gemini_cli", "GeminiCliHarness", None, "gemini_generate_content", mcp=_ALL, skills=True),
        "gdpval-stirrup": _entry("gdpval_stirrup", "GdpvalStirrupHarness", mcp=_ALL, skills=True),
        "goose": _entry("goose", "GooseHarness", mcp=_HTTP, skills=True),
        "hermes": _entry("hermes", "HermesHarness", mcp=_ALL, skills=True),
        "kimi-cli": _entry("kimi_cli", "KimiCliHarness", mcp=_HTTP, skills=True),
        "mimo": _entry("mimo", "MimoHarness", "VenusResponsesAdapter", "openai_responses", mcp=_ALL, skills=True),
        "mini-swe-agent": _entry(
            "mini_swe_agent",
            "MiniSweAgentHarness",
            "VenusResponsesAdapter",
            "openai_responses",
            mcp=("stdio",),
            skills=True,
        ),
        "openclaw": _entry("openclaw", "OpenClawHarness", mcp=_ALL, skills=True),
        "opencode": _entry(
            "opencode", "OpenCodeHarness", "VenusResponsesAdapter", "openai_responses", mcp=_ALL, skills=True
        ),
        "openhands": _entry("openhands", "OpenHandsHarness", mcp=_ALL, skills=True),
        "pi": _entry("pi", "PiHarness", "VenusResponsesAdapter", "openai_responses", mcp=_HTTP, skills=True),
        "qwen-coder": _entry("qwen_coder", "QwenCoderHarness", mcp=_ALL, skills=True),
        "stirrup": _entry(
            "stirrup", "StirrupHarness", "VenusResponsesAdapter", "openai_responses", mcp=_ALL, skills=True
        ),
        "swe-agent": _entry("swe_agent", "SweAgentHarness", mcp=("stdio",), skills=True),
        "terminal-loop": _entry("terminal_loop", "TerminalLoopHarness", mcp=("stdio",), skills=True),
        "trae-agent": _entry(
            "trae_agent", "TraeAgentHarness", "VenusResponsesAdapter", "openai_responses", mcp=("stdio",), skills=True
        ),
        "vibe": _entry("vibe", "VibeHarness", mcp=_HTTP, skills=True),
    }
)
HARNESS_SPECS = HARNESS_CATALOG

__all__ = [
    "AdapterProtocol",
    "HARNESS_CATALOG",
    "HARNESS_SPECS",
    "HarnessCatalogEntry",
    "McpTransportName",
]
