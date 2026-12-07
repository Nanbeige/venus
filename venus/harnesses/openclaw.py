"""OpenClaw Harness using the OpenAI Chat protocol."""

from __future__ import annotations

import json
import shlex

from venus.harness.base import BaseHarness, HarnessContext
from venus.sandbox.protocol import Sandbox

from .base_assets import (
    McpDialect,
    configured_mcp_servers,
    deep_merge,
    execution_kwargs,
    extra_arguments,
    format_mcp_servers,
    harness_environment,
    install_npm_package,
    run_agent,
    upload_skill_sources,
)


class OpenClawHarness(BaseHarness):
    name = "openclaw"

    async def install_cli(self, sb: Sandbox) -> None:
        await install_npm_package(
            sb,
            registry_package="openclaw",
            node_minimum_version="24.16.0",
            check_cmd="openclaw --version",
            version=execution_kwargs().get("version"),
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        config: dict = {
            "agents": {"defaults": {"workspace": "."}},
            "gateway": {"mode": "local"},
            "models": {
                "providers": {
                    "openai": {
                        "baseUrl": f"{ctx.adapter_url}/v1",
                        "models": [{"id": ctx.model_label, "name": ctx.model_label}],
                    }
                }
            },
            "tools": {"deny": ["message"]},
        }
        if ctx.kwargs.get("openclaw_config") is not None:
            deep_merge(config, ctx.kwargs["openclaw_config"])
        mcp_servers = _openclaw_mcp_servers(configured_mcp_servers())
        if mcp_servers:
            mcp_config = config.setdefault("mcp", {})
            vendor_servers = mcp_config.setdefault("servers", {})
            vendor_servers.update(mcp_servers)
        await sb.exec(
            "mkdir -p /home/agent/.openclaw/skills /logs/agent && "
            "chown -R agent:agent /home/agent/.openclaw /logs/agent",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await sb.write_file(
            "/home/agent/.openclaw/openclaw.json",
            json.dumps(config, ensure_ascii=False, indent=2),
            user="agent",
        )
        await upload_skill_sources(sb, "/home/agent/.openclaw/skills")

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        extra = extra_arguments(ctx.kwargs)
        command = (
            "openclaw agent --local --json --agent main "
            f"--thinking {shlex.quote(str(ctx.kwargs.get('thinking', 'off')))} "
            f"--model {shlex.quote('openai/' + ctx.model_label)} "
            + (f"{extra} " if extra else "")
            + f"--message {shlex.quote(prompt)} 2>&1 </dev/null | "
            "stdbuf -oL tee /logs/agent/openclaw.jsonl"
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


_OPENCLAW_MCP_DIALECT = McpDialect(
    stdio_type_field="transport",
    remote_type_field="transport",
    http_type="streamable-http",
    sse_type="sse",
    timeout_key="timeout",
    timeout_unit="sec",
    default_timeout_sec=120.0,
)


def _openclaw_mcp_servers(servers: dict[str, dict]) -> dict[str, dict]:
    return format_mcp_servers(servers, _OPENCLAW_MCP_DIALECT)


__all__ = ["OpenClawHarness"]
