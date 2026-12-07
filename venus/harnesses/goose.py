"""Goose Harness using a prepared CLI executable."""

from __future__ import annotations

from typing import Any

import yaml

from venus.harness.base import BaseHarness, HarnessContext
from venus.sandbox.protocol import Sandbox
from venus.sandbox.system_packages import install_system_packages

from .base_assets import (
    configured_mcp_servers,
    extra_arguments,
    harness_environment,
    install_online_executable,
    run_agent,
    upload_skill_sources,
)


class GooseHarness(BaseHarness):
    name = "goose"

    async def install_cli(self, sb: Sandbox) -> None:
        await install_system_packages(
            sb,
            debian=("curl", "bzip2", "libxcb1", "libgomp1"),
            alpine=("curl", "bzip2", "libxcb", "libgomp"),
            rhel=("curl", "bzip2", "libxcb", "libgomp"),
        )
        await install_online_executable(
            sb,
            check_cmd="/usr/local/bin/goose --version",
            online_install_cmd=(
                "curl -fsSL --retry 3 "
                "https://github.com/block/goose/releases/download/stable/download_cli.sh "
                "| GOOSE_BIN_DIR=/usr/local/bin CONFIGURE=false bash"
            ),
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        config: dict[str, Any] = {
            "GOOSE_MODEL": ctx.model_label,
            "GOOSE_PROVIDER": "openai",
            "extensions": {
                "developer": {"bundled": True, "enabled": True, "type": "builtin"},
                "todo": {"bundled": True, "enabled": True, "type": "platform"},
            },
        }
        config["extensions"].update(_goose_mcp_extensions(configured_mcp_servers()))
        await sb.exec(
            "mkdir -p /home/agent/.config/goose /home/agent/.agents/skills "
            "/logs/agent/goose && chown -R agent:agent "
            "/home/agent/.config /home/agent/.agents /logs/agent",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await sb.write_file(
            "/home/agent/.config/goose/config.yaml",
            yaml.safe_dump(config, sort_keys=False),
            user="agent",
        )
        await upload_skill_sources(sb, "/home/agent/.agents/skills")

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        mcp_extensions = _goose_mcp_extensions(configured_mcp_servers())
        recipe = {
            "version": "1.0.0",
            "title": "venus-task",
            "description": "venus task recipe",
            "instructions": "",
            "prompt": prompt,
            "extensions": [
                {"type": "builtin", "name": "developer"},
                *(
                    {key: value for key, value in extension.items() if key != "enabled"}
                    for extension in mcp_extensions.values()
                ),
            ],
        }
        await sb.write_file(
            "/home/agent/venus-recipe.yaml",
            yaml.safe_dump(recipe, sort_keys=False),
            user="agent",
        )
        resume = "--resume " if ctx.kwargs.get("resume") else ""
        extra = extra_arguments(ctx.kwargs)
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=(
                "goose run --recipe /home/agent/venus-recipe.yaml "
                f"{resume}--output-format stream-json " + (f"{extra} " if extra else "") + "2>&1 | "
                "stdbuf -oL tee /logs/agent/goose.txt"
            ),
            env=harness_environment(
                {
                    "OPENAI_API_KEY": ctx.session_id,
                    "OPENAI_HOST": ctx.adapter_url,
                    "OPENAI_BASE_URL": ctx.adapter_url,
                    "GOOSE_PROVIDER": "openai",
                    "GOOSE_MODEL": ctx.model_label,
                    "GOOSE_DISABLE_KEYRING": "true",
                    "HOME": "/home/agent",
                },
                ctx.kwargs.get("env"),
            ),
            time_budget_sec=time_budget_sec,
        )


def _goose_mcp_extensions(servers: dict[str, dict]) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for name, server in servers.items():
        transport = server.get("transport")
        if transport == "stdio":
            env = dict(server.get("env") or {})
            entry = {
                "enabled": True,
                "type": "stdio",
                "name": name,
                "cmd": server["command"],
                "args": list(server.get("args") or []),
                "envs": env,
            }
        else:
            entry = {
                "enabled": True,
                "type": "streamable_http",
                "name": name,
                "uri": server["url"],
                "headers": dict(server.get("headers") or {}),
            }
        if server.get("timeout_sec") is not None:
            entry["timeout"] = int(float(server["timeout_sec"]))
        result[name] = entry
    return result


__all__ = ["GooseHarness"]
