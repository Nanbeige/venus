"""OpenCode Harness with audit-only JSONL logs."""

from __future__ import annotations

import json
import shlex
from typing import Any

from venus.harness.base import BaseHarness, HarnessContext
from venus.sandbox.protocol import Sandbox

from .base_assets import (
    configured_mcp_servers,
    deep_merge,
    execution_kwargs,
    extra_arguments,
    format_local_remote_mcp_servers,
    harness_environment,
    install_npm_package,
    run_agent,
    upload_skill_sources,
)


class OpenCodeHarness(BaseHarness):
    name = "opencode"

    async def install_cli(self, sb: Sandbox) -> None:
        await install_npm_package(
            sb,
            registry_package="opencode-ai",
            check_cmd="opencode --version",
            version=execution_kwargs().get("version"),
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        config: dict[str, Any] = {
            "provider": {
                "openai": {
                    "models": {ctx.model_label: {}},
                    "options": {"baseURL": f"{ctx.adapter_url}/v1"},
                }
            }
        }
        if ctx.kwargs.get("opencode_config") is not None:
            deep_merge(config, ctx.kwargs["opencode_config"])
        mcp_servers = configured_mcp_servers()
        if mcp_servers:
            native_mcp = format_local_remote_mcp_servers(mcp_servers)
            custom_mcp = config.get("mcp")
            config["mcp"] = {
                **(custom_mcp or {}),
                **native_mcp,
            }
        await sb.exec(
            "mkdir -p /home/agent/.config/opencode /logs/agent/opencode && "
            "chown -R agent:agent /home/agent/.config /logs/agent",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await sb.write_file(
            "/home/agent/.config/opencode/opencode.json",
            json.dumps(config, ensure_ascii=False, indent=2),
            user="agent",
        )
        await upload_skill_sources(sb, "/home/agent/.config/opencode/skills")

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        max_runtime_sec = int(ctx.kwargs.get("max_runtime_sec", time_budget_sec))
        resume = "--continue " if ctx.kwargs.get("resume") else ""
        variant = f"--variant {shlex.quote(str(ctx.kwargs['variant']))} " if ctx.kwargs.get("variant") else ""
        extra = extra_arguments(ctx.kwargs)
        stop_check = shlex.quote(
            "import json, sys; from pathlib import Path\n"
            "p = Path('/logs/agent/opencode.txt')\n"
            "lines = [x.strip() for x in p.read_text(errors='replace').splitlines() if x.strip()] if p.is_file() else []\n"
            "last_obj = None\n"
            "for line in reversed(lines):\n"
            "    if not line.startswith('{'): continue\n"
            "    try: obj = json.loads(line)\n"
            "    except json.JSONDecodeError: continue\n"
            "    if isinstance(obj, dict): last_obj = obj; break\n"
            "reason = (last_obj or {}).get('reason') or ((last_obj or {}).get('part') or {}).get('reason')\n"
            "sys.exit(0 if reason == 'stop' else 1)"
        )
        command = (
            f"timeout -s TERM -k 5 {max_runtime_sec} "
            f"opencode --model=openai/{shlex.quote(ctx.model_label)} run --format=json "
            f"{resume}{variant}--thinking --dangerously-skip-permissions " + (f"{extra} " if extra else "") + "-- "
            f"{shlex.quote(prompt)} 2>&1 </dev/null | "
            "stdbuf -oL tee /logs/agent/opencode.txt; status=${PIPESTATUS[0]}; "
            f'if [ "$status" -eq 124 ] && python3 -c {stop_check}; then exit 0; fi; '
            'exit "$status"'
        )
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(
                {
                    "OPENAI_API_KEY": ctx.session_id,
                    "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
                    "OPENCODE_FAKE_VCS": "git",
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


__all__ = ["OpenCodeHarness"]
