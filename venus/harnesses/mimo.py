"""MiMoCode Harness with JSONL audit output."""

from __future__ import annotations

import json
import shlex
from typing import Any

from venus.harness.base import BaseHarness, HarnessContext
from venus.sandbox.protocol import Sandbox
from venus.sandbox.system_packages import install_system_packages, retry_shell_function

from .base_assets import (
    configured_mcp_servers,
    deep_merge,
    extra_arguments,
    format_local_remote_mcp_servers,
    harness_environment,
    run_agent,
    upload_skill_sources,
)


class MimoHarness(BaseHarness):
    name = "mimo"

    async def install_cli(self, sb: Sandbox) -> None:
        await install_system_packages(
            sb,
            debian=("bash", "curl", "ca-certificates"),
            alpine=("bash", "curl", "ca-certificates"),
            rhel=("bash", "curl", "ca-certificates"),
        )
        command = (
            "set -euo pipefail; " + retry_shell_function() + "export HOME=/home/agent; "
            "retry mimo-download 3 curl -fsSL --retry 3 "
            "-o /tmp/install-mimo.sh https://mimo.xiaomi.com/install; "
            "bash /tmp/install-mimo.sh; "
            'export PATH="$HOME/.mimocode/bin:$PATH"; mimo --version'
        )
        await sb.exec(
            f"bash -lc {shlex.quote(command)}",
            user="agent",
            env={"HOME": "/home/agent"},
            check=True,
            timeout=1800,
            idempotent=True,
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        config: dict[str, Any] = {
            "provider": {
                "openai": {
                    "npm": "@ai-sdk/openai",
                    "models": {ctx.model_label: {}},
                    "options": {"baseURL": f"{ctx.adapter_url}/v1"},
                }
            }
        }
        if ctx.kwargs.get("mimo_config") is not None:
            deep_merge(config, ctx.kwargs["mimo_config"])
        mcp_servers = configured_mcp_servers()
        if mcp_servers:
            native_mcp = format_local_remote_mcp_servers(mcp_servers)
            custom_mcp = config.get("mcp")
            config["mcp"] = {
                **(custom_mcp or {}),
                **native_mcp,
            }
        await sb.exec(
            "mkdir -p /home/agent/.config/mimocode /logs/agent/mimo && "
            "chown -R agent:agent /home/agent/.config /logs/agent",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await sb.write_file(
            "/home/agent/.config/mimocode/mimocode.json",
            json.dumps(config, ensure_ascii=False, indent=2),
            user="agent",
        )
        await upload_skill_sources(sb, "/home/agent/.config/mimocode/skills")

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        resume = "--continue " if ctx.kwargs.get("resume") else ""
        variant = f"--variant {shlex.quote(str(ctx.kwargs['variant']))} " if ctx.kwargs.get("variant") else ""
        extra = extra_arguments(ctx.kwargs)
        command = (
            'export PATH="$HOME/.mimocode/bin:${PATH:-/usr/local/bin:/usr/bin:/bin}"; '
            f"mimo --model=openai/{shlex.quote(ctx.model_label)} run --format=json "
            f"{resume}{variant}--thinking --dangerously-skip-permissions " + (f"{extra} " if extra else "") + "-- "
            f"{shlex.quote(prompt)} 2>&1 </dev/null | "
            "stdbuf -oL tee /logs/agent/mimo.jsonl"
        )
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(
                {
                    "OPENAI_API_KEY": ctx.session_id,
                    "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
                    "MIMOCODE_FAKE_VCS": "git",
                    # XDG data/state stay under the agent's own home: the CLI prints
                    # these paths into its system prompt (mimo's memory block, for
                    # instance), so pointing them at /logs/agent would show the model a
                    # proxy-owned directory it was never given.
                    "HOME": "/home/agent",
                    "XDG_DATA_HOME": "/home/agent/.local/share",
                    "XDG_STATE_HOME": "/home/agent/.local/state",
                },
                ctx.kwargs.get("env"),
            ),
            time_budget_sec=time_budget_sec,
        )


__all__ = ["MimoHarness"]
