"""Sandbox-side runner for the Stirrup Harness."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel
from stirrup import Agent
from stirrup.clients import OpenResponsesClient
from stirrup.tools import LocalCodeExecToolProvider, default_tools

if TYPE_CHECKING:
    from stirrup.tools.mcp import MCPToolProvider


class WorkspaceCodeExecToolProvider(LocalCodeExecToolProvider):
    """Execute within the outer sandbox, retaining workspace artifact checks."""

    def __init__(self, workdir: Path) -> None:
        super().__init__()
        self._workdir = workdir.resolve(strict=True)
        if not self._workdir.is_dir():
            raise NotADirectoryError(str(self._workdir))

    async def __aenter__(self):
        self._temp_dir = self._workdir
        return self.get_code_exec_tool(description=self._description)

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self._temp_dir = None

    def _check_absolute_paths(self, argv: list[str] | None, cmd: str) -> None:
        """The outer sandbox, not a shell-path heuristic, isolates execution."""
        return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(dataclasses.asdict(cast(Any, value)))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


async def _run(args: argparse.Namespace) -> None:
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    client = OpenResponsesClient(
        model=args.model,
        base_url=os.environ["OPENAI_BASE_URL"],
        api_key=os.environ["OPENAI_API_KEY"],
        max_tokens=args.max_tokens,
        context_window_tokens=args.context_window_tokens,
        reasoning_effort=args.reasoning_effort,
    )
    tools = [
        WorkspaceCodeExecToolProvider(Path(args.workdir)) if isinstance(tool, LocalCodeExecToolProvider) else tool
        for tool in default_tools()
    ]
    if args.mcp_config:
        mcp_provider = _load_mcp_provider(Path(args.mcp_config))
        if mcp_provider is not None:
            tools.append(mcp_provider)
    agent = Agent(client=client, name="stirrup", max_turns=args.max_turns, tools=tools)
    async with agent.session(
        output_dir=output,
        skills_dir=Path(args.skills_dir) if args.skills_dir else None,
    ) as session:
        prompt = Path(args.prompt_file).read_text()
        finish, history, metadata = await session.run(prompt)
    Path(args.trace_file).write_text(
        json.dumps(
            {
                "history": _jsonable(history),
                "metadata": _jsonable(metadata),
                "finish": _jsonable(finish),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    Path(args.final_file).write_text(json.dumps(_jsonable(finish), ensure_ascii=False, indent=2) + "\n")


def _load_mcp_provider(path: Path) -> MCPToolProvider | None:
    servers = {}
    raw_servers = json.loads(path.read_text())
    if not raw_servers:
        return None
    from stirrup.tools.mcp import (
        MCPConfig,
        MCPToolProvider,
        SseServerConfig,
        StdioServerConfig,
        StreamableHttpServerConfig,
    )

    for raw in raw_servers:
        transport = raw["transport"]
        if transport == "stdio":
            server = StdioServerConfig(
                command=raw["command"],
                args=list(raw.get("args") or []),
                env=dict(raw.get("env") or {}) or None,
            )
        elif transport == "sse":
            server = SseServerConfig(
                url=raw["url"],
                headers=dict(raw.get("headers") or {}) or None,
                timeout=float(raw.get("timeout_sec") or 120),
            )
        else:
            server = StreamableHttpServerConfig(
                url=raw["url"],
                headers=dict(raw.get("headers") or {}) or None,
                timeout=float(raw.get("timeout_sec") or 120),
            )
        servers[raw["name"]] = server
    config = MCPConfig.model_validate({"mcpServers": servers})
    return MCPToolProvider(config=config)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--trace-file", required=True)
    parser.add_argument("--final-file", required=True)
    parser.add_argument("--model", default="slime-actor")
    parser.add_argument("--max-turns", type=int, default=250)
    parser.add_argument("--max-tokens", type=int, default=65536)
    parser.add_argument("--context-window-tokens", type=int, default=200000)
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--mcp-config")
    parser.add_argument("--skills-dir")
    asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
