"""Gemini CLI Harness using the Gemini generateContent wire protocol."""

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


class GeminiCliHarness(BaseHarness):
    name = "gemini-cli"

    async def install_cli(self, sb: Sandbox) -> None:
        await install_npm_package(
            sb,
            check_cmd="gemini --version",
            registry_package="@google/gemini-cli",
            version=execution_kwargs().get("version"),
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        settings: dict = {}
        if ctx.kwargs.get("gemini_config") is not None:
            settings.update(ctx.kwargs["gemini_config"])
        experimental = dict(settings.get("experimental") or {})
        experimental["skills"] = True
        settings["experimental"] = experimental
        mcp_servers = _gemini_mcp_servers(configured_mcp_servers())
        if mcp_servers:
            custom_mcp = settings.get("mcpServers", {})
            settings["mcpServers"] = {**custom_mcp, **mcp_servers}
        settings["security"] = {"auth": {"selectedType": "gateway", "useExternal": True}}
        await sb.exec(
            "mkdir -p /home/agent/.gemini/skills /logs/agent && chown -R agent:agent /home/agent/.gemini /logs/agent",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await sb.write_file(
            "/home/agent/.gemini/settings.json",
            json.dumps(settings, ensure_ascii=False, indent=2),
            user="agent",
        )
        await upload_skill_sources(sb, "/home/agent/.gemini/skills")

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        model = ctx.model_label.rsplit("/", 1)[-1]
        extra = extra_arguments(ctx.kwargs)
        command = (
            f"gemini --yolo --model={shlex.quote(model)} "
            + (f"{extra} " if extra else "")
            + f"--prompt={shlex.quote(prompt)} --output-format=stream-json "
            "2>&1 </dev/null | stdbuf -oL tee /logs/agent/gemini-cli.jsonl"
        )
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(
                {
                    "HOME": "/home/agent",
                    "GEMINI_CLI_TRUST_WORKSPACE": "true",
                    "GEMINI_API_KEY": ctx.session_id,
                    "GOOGLE_GEMINI_BASE_URL": ctx.adapter_url,
                    "GOOGLE_GENAI_API_VERSION": "v1beta",
                    "GOOGLE_GENAI_USE_GCA": "false",
                    "GOOGLE_GENAI_USE_VERTEXAI": "false",
                },
                ctx.kwargs.get("env"),
            ),
            time_budget_sec=time_budget_sec,
        )


_GEMINI_MCP_DIALECT = McpDialect(
    remote_type_field="type",
    sse_type="sse",
    http_url_key="httpUrl",
    include_sse_type_only=True,
    timeout_key="timeout",
    timeout_unit="ms",
)


def _gemini_mcp_servers(servers: dict[str, dict]) -> dict[str, dict]:
    return format_mcp_servers(servers, _GEMINI_MCP_DIALECT)


__all__ = ["GeminiCliHarness"]
