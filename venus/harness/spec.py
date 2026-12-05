"""Authoritative metadata and registry for production Harnesses."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from types import MappingProxyType
from typing import Any

from venus.config.tool_config import HarnessExtensions
from venus.harness.catalog import HARNESS_CATALOG, AdapterProtocol


@dataclass(frozen=True)
class HarnessCapabilities:
    tools: bool
    native_trace: bool
    token_supervision: bool = False


@dataclass(frozen=True)
class HarnessSpec:
    name: str
    protocol: AdapterProtocol
    factory: Callable[..., Any]
    capabilities: HarnessCapabilities
    adapter_path: str | None = None
    _adapter_cls: type[Any] | None = None
    mcp_transports: frozenset[str] = frozenset()
    skills: bool = False
    project_bundle: bool = False
    subagents: bool = False
    option_validator: Callable[..., None] | None = None

    @property
    def adapter_cls(self) -> type[Any] | None:
        """Resolve the concrete protocol adapter lazily so metadata/validation stays torch-free."""
        if self._adapter_cls is not None:
            return self._adapter_cls
        return _symbol(self.adapter_path) if self.adapter_path else None


class HarnessRegistry:
    def __init__(self, specs: Mapping[str, HarnessSpec] | None = None) -> None:
        self._specs = {canonical_harness_name(spec.name): spec for spec in (specs or {}).values()}

    def register(self, spec: HarnessSpec) -> None:
        name = canonical_harness_name(spec.name)
        if name in self._specs:
            raise ValueError(f"Harness already registered: {name}")
        self._specs[name] = spec

    def resolve(self, name: str) -> HarnessSpec:
        canonical = canonical_harness_name(name)
        try:
            return self._specs[canonical]
        except KeyError as exc:
            raise ValueError(f"unknown Harness: {canonical}") from exc

    def validate_options(self, name: str, options: Mapping[str, Any]) -> None:
        """Dispatch effective option validation through authoritative metadata."""

        spec = self.resolve(name)
        validator = spec.option_validator
        if validator is None:
            from venus.harness.session_config import validate_session_options

            validator = validate_session_options
        validator(options, harness_name=spec.name, project_bundle=spec.project_bundle)

    @property
    def specs(self) -> Mapping[str, HarnessSpec]:
        return MappingProxyType(self._specs)


def canonical_harness_name(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Harness name must be non-empty")
    return value.strip().lower().replace("_", "-")


def validate_extensions(spec: HarnessSpec, extensions: HarnessExtensions) -> None:
    """Fail before runtime allocation when a Harness cannot honor extensions."""

    unsupported = sorted(
        {
            server.transport.value
            for server in extensions.tools.mcp_servers
            if server.transport.value not in spec.mcp_transports
        }
    )
    if unsupported:
        raise ValueError(f"Harness {spec.name!r} does not support MCP transport(s): " + ", ".join(unsupported))
    if extensions.skills.sources and not spec.skills:
        raise ValueError(f"Harness {spec.name!r} does not support Skills")


def _symbol(path: str) -> Any:
    module, separator, name = path.partition(":")
    if not separator:
        raise ValueError(f"invalid import path: {path!r}")
    return getattr(import_module(module), name)


def builtin_registry() -> HarnessRegistry:
    """Build the authoritative registry of all built-in Venus Harnesses."""

    specs: dict[str, HarnessSpec] = {}
    for name, entry in HARNESS_CATALOG.items():
        specs[name] = HarnessSpec(
            name=name,
            protocol=entry.protocol,
            factory=_symbol(entry.harness),
            adapter_path=entry.adapter,
            capabilities=HarnessCapabilities(
                tools=bool(entry.mcp_transports),
                native_trace=True,
                token_supervision=False,
            ),
            mcp_transports=frozenset(entry.mcp_transports),
            skills=entry.skills,
            project_bundle=entry.project_bundle,
            subagents=False,
        )
    return HarnessRegistry(specs)


__all__ = [
    "AdapterProtocol",
    "HarnessCapabilities",
    "HarnessRegistry",
    "HarnessSpec",
    "canonical_harness_name",
    "builtin_registry",
    "validate_extensions",
]
