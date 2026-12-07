"""Pi coding-agent Harness."""

from __future__ import annotations

import json
import shlex

from venus.harness.base import BaseHarness, HarnessContext
from venus.sandbox.protocol import Sandbox

from .base_assets import (
    configured_mcp_servers,
    execution_kwargs,
    extra_arguments,
    harness_environment,
    install_npm_package,
    run_agent,
    upload_skill_sources,
)

_PI_MCP_ADAPTER_VERSION = "2.26.0"


class PiHarness(BaseHarness):
    name = "pi"

    async def install_cli(self, sb: Sandbox) -> None:
        await install_npm_package(
            sb,
            registry_package="@mariozechner/pi-coding-agent",
            check_cmd="pi --version",
            version=execution_kwargs().get("version"),
        )
        if configured_mcp_servers():
            await sb.exec(
                f"pi install npm:pi-mcp-adapter@{_PI_MCP_ADAPTER_VERSION}",
                user="agent",
                env={"HOME": "/home/agent"},
                check=True,
                timeout=300,
                # `pi install` mutates the extension registry and is not safe to
                # replay after an ambiguous transport failure.
                idempotent=False,
            )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        await sb.exec(
            "mkdir -p /logs/agent/pi/sessions /home/agent/.agents/skills "
            "/home/agent/.pi/agent && chown -R agent:agent /logs/agent "
            "/home/agent/.agents /home/agent/.pi",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await upload_skill_sources(sb, "/home/agent/.agents/skills")
        mcp_servers = configured_mcp_servers()
        if mcp_servers:
            await sb.write_file(
                "/home/agent/.pi/agent/mcp.json",
                json.dumps(
                    _pi_mcp_config(mcp_servers),
                    ensure_ascii=False,
                    indent=2,
                ),
                user="agent",
            )
        model = {
            "id": ctx.model_label,
            "name": ctx.model_label,
            "reasoning": False,
            "input": ["text"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": int(ctx.kwargs.get("context_window", 128000)),
            "maxTokens": int(ctx.kwargs.get("max_tokens", 4096)),
        }
        config = {
            "providers": {
                "venus": {
                    "baseUrl": f"{ctx.adapter_url}/v1",
                    "api": "openai-responses",
                    "apiKey": "$OPENAI_API_KEY",
                    "models": [model],
                }
            }
        }
        await sb.write_file(
            "/home/agent/.pi/agent/models.json",
            json.dumps(config, ensure_ascii=False, indent=2),
            user="agent",
        )

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        resume = "--continue " if ctx.kwargs.get("resume") else ""
        thinking = f"--thinking {shlex.quote(str(ctx.kwargs['thinking']))} " if ctx.kwargs.get("thinking") else ""
        extra = extra_arguments(ctx.kwargs)
        command = (
            "pi --print --mode json --session-dir /logs/agent/pi/sessions "
            f"{resume}--provider venus --model {shlex.quote(ctx.model_label)} "
            f'{thinking}--api-key "$OPENAI_API_KEY" ' + (f"{extra} " if extra else "") + f"-- {shlex.quote(prompt)} "
            '2>&1 </dev/null | awk \'index($0, "\\"type\\":\\"message_update\\"") == 0\' | '
            "stdbuf -oL tee /logs/agent/pi.txt"
        )
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(
                {
                    "OPENAI_API_KEY": ctx.session_id,
                    "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
                    "HOME": "/home/agent",
                },
                ctx.kwargs.get("env"),
            ),
            time_budget_sec=time_budget_sec,
        )


def _pi_mcp_config(servers: dict[str, dict]) -> dict:
    """Translate common MCP servers for Pi's pinned MCP extension.

    The extension's URL transport is Streamable HTTP (with legacy fallback), so
    accepting an explicitly configured SSE server would change its semantics.
    """

    native_servers: dict[str, dict] = {}
    for name, server in servers.items():
        transport = str(server.get("transport") or "stdio")
        timeout_ms = int(float(server.get("timeout_sec", 120)) * 1000)
        if transport == "stdio":
            native: dict = {
                "command": server["command"],
                "args": list(server.get("args") or []),
                "requestTimeoutMs": timeout_ms,
                "directTools": True,
            }
            if server.get("env"):
                native["env"] = dict(server["env"])
        elif transport == "streamable-http":
            native = {
                "url": server["url"],
                "requestTimeoutMs": timeout_ms,
                "directTools": True,
            }
            if server.get("headers"):
                native["headers"] = dict(server["headers"])
        else:
            raise ValueError(f"Pi MCP adapter does not support {transport!r} transport exactly")
        native_servers[name] = native
    return {"mcpServers": native_servers}


__all__ = ["PiHarness", "_pi_mcp_config"]
