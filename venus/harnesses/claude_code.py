"""Claude Code Harness using the Anthropic Messages wire protocol."""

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
    prepare_control_dir,
    run_agent,
    upload_skill_sources,
)

_CLAUDE_CONFIG_DIR = "/home/agent/.claude"


class ClaudeCodeHarness(BaseHarness):
    name = "claude-code"

    async def install_cli(self, sb: Sandbox) -> None:
        version = execution_kwargs().get("version")
        await install_npm_package(
            sb,
            check_cmd="claude --version",
            registry_package="@anthropic-ai/claude-code",
            version=version,
            # A pinned version demands that exact build; no pin means no
            # version requirement, so an existing CLI satisfies it.
            precheck_cmd=(
                f"claude --version | awk 'NR == 1 {{ print $1 }}' | grep -Fx {shlex.quote(str(version))}"
                if version
                else "claude --version"
            ),
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        settings: dict[str, object] = {
            "hasCompletedOnboarding": True,
            "bypassPermissionsModeAccepted": True,
        }
        mcp_servers = _claude_mcp_servers(configured_mcp_servers())
        if mcp_servers:
            settings["mcpServers"] = mcp_servers
        encoded = json.dumps(settings)
        await sb.exec(
            f"mkdir -p {_CLAUDE_CONFIG_DIR} && chown -R agent:agent {_CLAUDE_CONFIG_DIR}",
            check=True,
            timeout=60,
            idempotent=True,
        )
        await sb.write_file(f"{_CLAUDE_CONFIG_DIR}/.claude.json", encoded, user="agent")
        await sb.write_file(f"{_CLAUDE_CONFIG_DIR}/settings.json", encoded, user="agent")
        await upload_skill_sources(sb, f"{_CLAUDE_CONFIG_DIR}/skills")

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        extra = extra_arguments(ctx.kwargs)
        transport = ctx.kwargs.get("prompt_transport", "argv")
        if transport not in {"argv", "stdin", "file"}:
            raise ValueError("Claude Code prompt_transport must be argv, stdin or file")
        command = f"claude -p {shlex.quote(prompt)}"
        if transport != "argv":
            # Explicit file transfer avoids Linux's per-argument limit, including UTF-8.
            if transport == "file":
                prompt_path = ctx.workdir.rstrip("/") + "/task-instructions.md"
                await sb.write_file(prompt_path, prompt, user="agent")
                entry = (
                    f"Complete the task specified in {prompt_path}. "
                    "Read that file in bounded chunks; it contains the full task and reference information. "
                    "Use targeted lookups for large reference lists and workbook data instead of dumping them. "
                    "Follow its requested output path and requirements."
                )
                command = "claude -p " + shlex.quote(entry)
            else:
                control_dir = await prepare_control_dir(sb, ctx.session_id)
                prompt_path = f"{control_dir}/prompt.txt"
                await sb.write_file(prompt_path, prompt, user="agent")
                command = "claude -p < " + shlex.quote(prompt_path)
        if ctx.kwargs.get("resume"):
            command += " --continue"
        permission_mode = str(ctx.kwargs.get("permission_mode", "bypassPermissions"))
        command += f" --permission-mode {shlex.quote(permission_mode)} --output-format stream-json"
        if ctx.kwargs.get("include_partial_messages", True):
            command += " --include-partial-messages"
        if ctx.kwargs.get("include_hook_events", True):
            command += " --include-hook-events"
        if ctx.kwargs.get("max_turns") is not None:
            command += f" --max-turns {int(ctx.kwargs['max_turns'])}"
        command += " --verbose"
        if extra:
            command += " " + extra
        model_deadline = float(ctx.kwargs.get("request_timeout_sec", 1200))
        cleanup_margin = float(ctx.kwargs.get("client_cleanup_margin_sec", 60))
        requested_client_timeout = max(1, int((model_deadline + cleanup_margin) * 1000))
        enclosing_timeout = max(1, int(time_budget_sec * 1000))
        if (
            "request_timeout_sec" in ctx.kwargs
            and "client_cleanup_margin_sec" in ctx.kwargs
            and enclosing_timeout < requested_client_timeout
        ):
            raise ValueError(
                "Claude Code time budget must be at least request_timeout_sec + client_cleanup_margin_sec"
            )
        api_timeout_ms = min(requested_client_timeout, enclosing_timeout)
        required = {
            "ANTHROPIC_BASE_URL": ctx.adapter_url,
            "ANTHROPIC_AUTH_TOKEN": ctx.session_id,
            "ANTHROPIC_MODEL": ctx.model_label,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": ctx.model_label,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": ctx.model_label,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": ctx.model_label,
            "CLAUDE_CONFIG_DIR": _CLAUDE_CONFIG_DIR,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            # Keep the model-visible prefix reusable across tasks.
            # An explicit kwargs.env value can opt back in.
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
            # Claude Code otherwise applies its own shorter per-request timeout,
            # independently of the Venus provider and sandbox time budgets.
            "API_TIMEOUT_MS": str(api_timeout_ms),
            "CLAUDE_STREAM_IDLE_TIMEOUT_MS": str(api_timeout_ms),
            "CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS": str(api_timeout_ms),
            "IS_SANDBOX": "1",
        }
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(required, ctx.kwargs.get("env")),
            time_budget_sec=time_budget_sec,
        )


_CLAUDE_MCP_DIALECT = McpDialect(stdio_type_field="type", remote_type_field="type", http_type="http", sse_type="sse")


def _claude_mcp_servers(servers: dict[str, dict]) -> dict[str, dict]:
    return format_mcp_servers(servers, _CLAUDE_MCP_DIALECT)


__all__ = ["ClaudeCodeHarness"]
