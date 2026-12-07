"""Qwen Code Harness with audit-only session capture."""

from __future__ import annotations

import json
import shlex

from venus.harness.base import BaseHarness, HarnessContext
from venus.sandbox.protocol import Sandbox

from .base_assets import (
    McpDialect,
    configured_mcp_servers,
    execution_kwargs,
    extra_arguments,
    format_mcp_servers,
    harness_environment,
    install_npm_package,
    run_agent,
    upload_skill_sources,
)


class QwenCoderHarness(BaseHarness):
    name = "qwen-coder"

    async def install_cli(self, sb: Sandbox) -> None:
        await install_npm_package(
            sb,
            registry_package="@qwen-code/qwen-code",
            check_cmd="qwen --version",
            version=execution_kwargs().get("version"),
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        settings = {}
        mcp_servers = _qwen_mcp_servers(configured_mcp_servers())
        if mcp_servers:
            settings["mcpServers"] = mcp_servers
        await sb.exec(
            "mkdir -p /home/agent/.qwen/skills /logs/agent/qwen-sessions && "
            "chown -R agent:agent /home/agent/.qwen /logs/agent",
            check=True,
            timeout=30,
            idempotent=True,
        )
        if settings:
            await sb.write_file(
                "/home/agent/.qwen/settings.json",
                json.dumps(settings, ensure_ascii=False, indent=2),
                user="agent",
            )
        await upload_skill_sources(sb, "/home/agent/.qwen/skills")

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        resume = "--continue " if ctx.kwargs.get("resume") else ""
        extra = extra_arguments(ctx.kwargs)
        command = (
            'qwen --yolo --auth-type openai --openai-api-key "$OPENAI_API_KEY" '
            '--openai-base-url "$OPENAI_BASE_URL" --chat-recording '
            f"{resume}" + (f"{extra} " if extra else "") + f"--prompt={shlex.quote(prompt)} 2>&1 | "
            "stdbuf -oL tee /logs/agent/qwen-code.txt; status=${PIPESTATUS[0]}; "
            "cp -r /home/agent/.qwen/projects/. /logs/agent/qwen-sessions/ "
            "2>/dev/null || true; exit $status"
        )
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(
                {
                    "OPENAI_API_KEY": ctx.session_id,
                    "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
                    "OPENAI_MODEL": ctx.model_label,
                    "HOME": "/home/agent",
                },
                ctx.kwargs.get("env"),
            ),
            time_budget_sec=time_budget_sec,
        )


_QWEN_MCP_DIALECT = McpDialect(
    http_url_key="httpUrl", timeout_key="timeout", timeout_unit="ms", default_timeout_sec=120.0
)


def _qwen_mcp_servers(servers: dict[str, dict]) -> dict[str, dict]:
    return format_mcp_servers(servers, _QWEN_MCP_DIALECT)


__all__ = ["QwenCoderHarness"]
