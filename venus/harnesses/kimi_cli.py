"""Kimi CLI Harness."""

from __future__ import annotations

import json
import shlex

from venus.harness.base import BaseHarness, HarnessContext
from venus.sandbox.protocol import Sandbox

from .base_assets import (
    McpDialect,
    configured_mcp_servers,
    extra_arguments,
    format_mcp_servers,
    harness_environment,
    install_npm_package,
    run_agent,
    upload_skill_sources,
    write_json,
)


class KimiCliHarness(BaseHarness):
    name = "kimi-cli"

    async def install_cli(self, sb: Sandbox) -> None:
        await install_npm_package(
            sb,
            registry_package="@moonshot-ai/kimi-code",
            check_cmd="kimi --version",
            node_minimum_version="22.19.0",
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        configured_servers = configured_mcp_servers()
        config = (
            'default_model = "slime"\n'
            "[providers.venus]\n"
            'type = "openai"\n'
            f"base_url = {json.dumps(ctx.adapter_url + '/v1')}\n"
            f"api_key = {json.dumps(ctx.session_id)}\n"
            "[models.slime]\n"
            'provider = "venus"\n'
            f"model = {json.dumps(ctx.model_label)}\n"
            f"max_context_size = {int(ctx.kwargs.get('max_context_size', 262144))}\n"
        )
        await sb.exec(
            "mkdir -p /home/agent/.kimi-code /home/agent/.kimi-code/skills "
            "/logs/agent/kimi && chown -R agent:agent "
            "/home/agent/.kimi-code /logs/agent",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await sb.write_file("/home/agent/.kimi-code/config.toml", config, user="agent")
        mcp_servers = _kimi_mcp_servers(configured_servers)
        if mcp_servers:
            await write_json(
                sb,
                "/home/agent/.kimi-code/mcp.json",
                {"mcpServers": mcp_servers},
            )
        await upload_skill_sources(sb, "/home/agent/.kimi-code/skills")

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        resume = "--continue " if ctx.kwargs.get("resume") else ""
        extra = extra_arguments(ctx.kwargs)
        command = (
            "kimi --output-format stream-json "
            f"{resume}" + (f"{extra} " if extra else "") + f"--prompt {shlex.quote(prompt)} "
            "2>>/logs/agent/kimi/stderr.log | "
            "stdbuf -oL tee /logs/agent/kimi/trace.jsonl"
        )
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(
                {"HOME": "/home/agent", "KIMI_CODE_HOME": "/home/agent/.kimi-code"},
                ctx.kwargs.get("env"),
            ),
            time_budget_sec=time_budget_sec,
        )


_KIMI_MCP_DIALECT = McpDialect(
    stdio_type_field="transport",
    remote_type_field="transport",
    http_type="http",
    sse_type="http",
    timeout_key="toolTimeoutMs",
    timeout_unit="ms",
)


def _kimi_mcp_servers(servers: dict[str, dict]) -> dict[str, dict]:
    return format_mcp_servers(servers, _KIMI_MCP_DIALECT)


__all__ = ["KimiCliHarness"]
