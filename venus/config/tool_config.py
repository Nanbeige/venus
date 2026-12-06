"""Typed Harness tool configuration and task-level Skill configuration."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any


_MCP_SERVER_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


class McpTransport(str, Enum):  # noqa: UP042
    STDIO = "stdio"
    STREAMABLE_HTTP = "streamable-http"
    SSE = "sse"


@dataclass(frozen=True)
class StdioProvision:
    shell: str
    user: str | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    timeout_sec: float = 900.0

    def __post_init__(self) -> None:
        if not self.shell.strip():
            raise ValueError("direct stdio install.shell must not be empty")
        if self.user is not None and not self.user.strip():
            raise ValueError("direct stdio install.user must not be empty")
        if (
            isinstance(self.timeout_sec, bool)
            or not isinstance(self.timeout_sec, (int, float))
            or not math.isfinite(self.timeout_sec)
            or self.timeout_sec <= 0
        ):
            raise ValueError("direct stdio install.timeout_sec must be positive")
        object.__setattr__(self, "env", MappingProxyType(dict(self.env)))


@dataclass(frozen=True)
class McpServerSpec:
    name: str
    transport: McpTransport
    command: str | None = None
    args: tuple[str, ...] = ()
    url: str | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    headers: Mapping[str, str] = field(default_factory=dict)
    timeout_sec: float = 120.0
    install: StdioProvision | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not _MCP_SERVER_NAME_RE.fullmatch(self.name)
            or ".." in self.name
            or "__" in self.name
        ):
            raise ValueError(f"invalid MCP server name: {self.name!r}")
        if (
            isinstance(self.timeout_sec, bool)
            or not isinstance(self.timeout_sec, (int, float))
            or not math.isfinite(self.timeout_sec)
            or self.timeout_sec <= 0
        ):
            raise ValueError("MCP server timeout_sec must be positive")
        if self.transport is McpTransport.STDIO:
            if not str(self.command or "").strip():
                raise ValueError(f"stdio MCP server {self.name!r} requires command")
            if self.url is not None:
                raise ValueError(f"stdio MCP server {self.name!r} cannot define url")
        else:
            if not str(self.url or "").strip():
                raise ValueError(f"remote MCP server {self.name!r} requires url")
            if self.command is not None or self.args:
                raise ValueError(f"remote MCP server {self.name!r} cannot define command or args")
        object.__setattr__(self, "env", MappingProxyType(dict(self.env)))
        object.__setattr__(self, "headers", MappingProxyType(dict(self.headers)))


@dataclass(frozen=True)
class ToolConfig:
    mcp_servers: tuple[McpServerSpec, ...] = ()


@dataclass(frozen=True)
class SkillSource:
    path: Path

    def __post_init__(self) -> None:
        if not self.path.is_dir():
            raise FileNotFoundError(self.path)


@dataclass(frozen=True)
class SkillConfig:
    sources: tuple[SkillSource, ...] = ()


@dataclass(frozen=True)
class HarnessExtensions:
    tools: ToolConfig = ToolConfig()
    skills: SkillConfig = SkillConfig()


def parse_tool_config(raw: Any, *, label: str = "harness.tools") -> ToolConfig:
    if isinstance(raw, ToolConfig):
        return raw
    value = _mapping(raw, label)
    unknown = set(value).difference({"mcp"})
    if unknown:
        raise ValueError(f"unknown {label} fields: {', '.join(sorted(unknown))}")
    mcp = _mapping(value.get("mcp", {}), f"{label}.mcp")
    mcp_unknown = set(mcp).difference({"servers"})
    if mcp_unknown:
        raise ValueError(f"unknown {label}.mcp fields: {', '.join(sorted(mcp_unknown))}")
    servers_raw = _mapping(mcp.get("servers", {}), f"{label}.mcp.servers")
    servers = tuple(
        _parse_mcp_server(str(name), spec, f"{label}.mcp.servers.{name}") for name, spec in servers_raw.items()
    )
    return ToolConfig(servers)


def parse_skill_config(raw: Any, *, label: str = "harness.skills") -> SkillConfig:
    value = _mapping(raw, label)
    unknown = set(value).difference({"sources"})
    if unknown:
        raise ValueError(f"unknown {label} fields: {', '.join(sorted(unknown))}")
    sources_raw = value.get("sources", []) or []
    if not isinstance(sources_raw, list):
        raise ValueError(f"{label}.sources must be a list")
    sources: list[SkillSource] = []
    seen: set[Path] = set()
    skill_origins: dict[str, Path] = {}
    for index, item in enumerate(sources_raw):
        item_map = _mapping(item, f"{label}.sources[{index}]")
        if set(item_map) != {"path"}:
            raise ValueError(f"{label}.sources[{index}] must contain only path")
        path = Path(os.path.expandvars(str(item_map["path"]))).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"{label}.sources[{index}].path must be an existing directory: {path}")
        if path in seen:
            raise ValueError(f"duplicate Skill source: {path}")
        seen.add(path)
        discovered = 0
        for skill_path in sorted(path.iterdir()):
            if not skill_path.is_dir() or not (skill_path / "SKILL.md").is_file():
                continue
            discovered += 1
            previous = skill_origins.get(skill_path.name)
            if previous is not None:
                raise ValueError(f"duplicate Skill name {skill_path.name!r}: {previous} and {skill_path}")
            skill_origins[skill_path.name] = skill_path
        if discovered == 0:
            raise ValueError(f"{label}.sources[{index}].path contains no child Skill directory with SKILL.md")
        sources.append(SkillSource(path))
    return SkillConfig(tuple(sources))


def normalize_extensions(
    *,
    tools_raw: Any = None,
    skills_raw: Any = None,
) -> HarnessExtensions:
    tools = parse_tool_config(tools_raw) if tools_raw is not None else ToolConfig()
    skills = parse_skill_config(skills_raw) if skills_raw is not None else SkillConfig()
    return HarnessExtensions(tools, skills)


def extensions_fingerprint(extensions: HarnessExtensions) -> dict[str, Any]:
    tools = extensions.tools
    return {
        "tools": {
            "mcp_servers": [
                {
                    "name": server.name,
                    "transport": server.transport.value,
                    "command": server.command,
                    "args": list(server.args),
                    "url": server.url,
                    "env": dict(sorted(server.env.items())),
                    "headers": dict(sorted(server.headers.items())),
                    "timeout_sec": server.timeout_sec,
                    "install": (
                        None
                        if server.install is None
                        else {
                            "shell": server.install.shell,
                            "user": server.install.user,
                            "env": dict(sorted(server.install.env.items())),
                            "timeout_sec": server.install.timeout_sec,
                        }
                    ),
                }
                for server in sorted(tools.mcp_servers, key=lambda item: item.name)
            ],
        },
        "skills": {"sources": sorted(str(source.path) for source in extensions.skills.sources)},
    }


def extensions_config(extensions: HarnessExtensions) -> dict[str, Any]:
    """Return the canonical public, JSON/YAML-serializable extension shape."""

    servers: dict[str, Any] = {}
    for server in extensions.tools.mcp_servers:
        item: dict[str, Any] = {
            "transport": server.transport.value,
            "timeout_sec": server.timeout_sec,
        }
        if server.transport is McpTransport.STDIO:
            item.update({"command": server.command, "args": list(server.args)})
            if server.env:
                item["env"] = dict(server.env)
            if server.install is not None:
                item["install"] = {
                    "shell": server.install.shell,
                    "timeout_sec": server.install.timeout_sec,
                }
                if server.install.user is not None:
                    item["install"]["user"] = server.install.user
                if server.install.env:
                    item["install"]["env"] = dict(server.install.env)
        else:
            item["url"] = server.url
            if server.headers:
                item["headers"] = dict(server.headers)
        servers[server.name] = item
    return {
        "tools": {"mcp": {"servers": servers}},
        "skills": {"sources": [{"path": str(source.path)} for source in extensions.skills.sources]},
    }


def _parse_mcp_server(name: str, raw: Any, label: str) -> McpServerSpec:
    value = _mapping(raw, label)
    allowed = {"transport", "type", "command", "args", "url", "env", "headers", "timeout_sec", "install"}
    unknown = set(value).difference(allowed)
    if unknown:
        raise ValueError(f"unknown {label} fields: {', '.join(sorted(unknown))}")
    transport_raw = value.get("transport", value.get("type"))
    if transport_raw is None:
        transport_raw = "stdio" if value.get("command") else "streamable-http"
    transport_value = {"http": "streamable-http", "shttp": "streamable-http"}.get(
        str(transport_raw), str(transport_raw)
    )
    try:
        transport = McpTransport(transport_value)
    except ValueError as exc:
        raise ValueError(f"unsupported MCP transport at {label}: {transport_raw!r}") from exc
    args = value.get("args", []) or []
    if not isinstance(args, list):
        raise ValueError(f"{label}.args must be a list")
    if transport is not McpTransport.STDIO and "install" in value:
        raise ValueError(f"{label}.install is only valid for stdio MCP servers")
    install = (
        _parse_direct_stdio_install(value.get("install"), f"{label}.install")
        if transport is McpTransport.STDIO and value.get("install") is not None
        else None
    )
    raw_timeout = value.get("timeout_sec", 120.0)
    if isinstance(raw_timeout, bool):
        raise ValueError(f"{label}.timeout_sec must be positive")
    try:
        timeout_sec = float(raw_timeout)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}.timeout_sec must be positive") from exc
    return McpServerSpec(
        name=name,
        transport=transport,
        command=None if value.get("command") is None else str(value["command"]),
        args=tuple(str(item) for item in args),
        url=None if value.get("url") is None else str(value["url"]),
        env=_parse_values(value.get("env", {}), f"{label}.env"),
        headers=_parse_values(value.get("headers", {}), f"{label}.headers"),
        timeout_sec=timeout_sec,
        install=install,
    )


def _parse_direct_stdio_install(raw: Any, label: str) -> StdioProvision | None:
    if raw is None:
        return None
    value = _mapping(raw, label)
    unknown = set(value).difference({"shell", "user", "env", "timeout_sec"})
    if unknown:
        raise ValueError(f"unknown {label} fields: {', '.join(sorted(unknown))}")
    if "shell" not in value or not isinstance(value["shell"], str):
        raise ValueError(f"{label}.shell must be a non-empty string")
    user = value.get("user")
    if user is not None and not isinstance(user, str):
        raise ValueError(f"{label}.user must be a string")
    env = _parse_values(value.get("env", {}), f"{label}.env")
    raw_timeout = value.get("timeout_sec", 900.0)
    if isinstance(raw_timeout, bool):
        raise ValueError(f"{label}.timeout_sec must be positive")
    try:
        timeout_sec = float(raw_timeout)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}.timeout_sec must be positive") from exc
    return StdioProvision(value["shell"], user, env, timeout_sec)


def _parse_values(raw: Any, label: str) -> dict[str, str]:
    value = _mapping(raw, label)
    result: dict[str, str] = {}
    for key, item in value.items():
        if isinstance(item, Mapping) or isinstance(item, (list, tuple, set)):
            raise ValueError(f"{label}.{key} must be a stringifiable scalar")
        result[str(key)] = str(item)
    return result


def _mapping(raw: Any, label: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return dict(raw)


__all__ = [
    "HarnessExtensions",
    "McpServerSpec",
    "McpTransport",
    "SkillConfig",
    "SkillSource",
    "StdioProvision",
    "ToolConfig",
    "extensions_config",
    "extensions_fingerprint",
    "normalize_extensions",
    "parse_skill_config",
    "parse_tool_config",
]
