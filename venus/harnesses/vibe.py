"""Mistral Vibe Harness."""

from __future__ import annotations

import json
import shlex

from venus.harness.base import BaseHarness, HarnessContext
from venus.sandbox.protocol import Sandbox

from .base_assets import (
    configured_mcp_servers,
    extra_arguments,
    harness_environment,
    install_python_package,
    run_agent,
    upload_skill_sources,
)


class VibeHarness(BaseHarness):
    name = "vibe"

    async def install_cli(self, sb: Sandbox) -> None:
        await install_python_package(
            sb,
            venv="/opt/vibe",
            package="mistral-vibe",
            check_cmd="/opt/vibe/bin/vibe --version",
            tag="install-vibe",
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        model = ctx.model_label.split("/", 1)[-1]
        model_toml = json.dumps(model)
        api_base_toml = json.dumps(f"{ctx.adapter_url}/v1")
        thinking_toml = json.dumps(str(ctx.kwargs.get("thinking", "high")))
        config = f"""active_model = {model_toml}
enable_telemetry = false
enable_update_checks = false

[[providers]]
name = "openai"
api_base = {api_base_toml}
api_key_env_var = "OPENAI_API_KEY"
backend = "generic"
api_style = "openai"

[[models]]
name = {model_toml}
provider = "openai"
alias = {model_toml}
temperature = {float(ctx.kwargs.get("temperature", 0.2))}
thinking = {thinking_toml}
"""
        config += _vibe_mcp_toml(configured_mcp_servers())
        await sb.exec(
            "mkdir -p /home/agent/.vibe/skills /logs/agent && chown -R agent:agent /home/agent/.vibe /logs/agent",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await sb.write_file("/home/agent/.vibe/config.toml", config, user="agent")
        await upload_skill_sources(sb, "/home/agent/.vibe/skills")

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        extra = extra_arguments(ctx.kwargs)
        command = (
            "/opt/vibe/bin/vibe --auto-approve --trust --output streaming "
            + (f"{extra} " if extra else "")
            + f"--prompt={shlex.quote(prompt)} 2>&1 </dev/null | "
            "stdbuf -oL tee /logs/agent/vibe.jsonl"
        )
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(
                {
                    "OPENAI_API_KEY": ctx.session_id,
                    "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
                    "VIBE_HOME": "/home/agent/.vibe",
                },
                ctx.kwargs.get("env"),
            ),
            time_budget_sec=time_budget_sec,
        )


def _vibe_mcp_servers(servers: dict[str, dict]) -> list[dict]:
    result: list[dict] = []
    for name, server in servers.items():
        transport = server.get("transport")
        entry: dict = {
            "name": name,
            "transport": transport,
            "tool_timeout_sec": float(server.get("timeout_sec", 120.0)),
        }
        if transport == "stdio":
            entry.update(command=server["command"], args=list(server.get("args") or []))
            if server.get("env"):
                entry["env"] = dict(server["env"])
        else:
            entry["url"] = server["url"]
            if server.get("headers"):
                entry["auth"] = {
                    "type": "static",
                    "headers": dict(server["headers"]),
                }
        result.append(entry)
    return result


def _vibe_mcp_toml(servers: dict[str, dict]) -> str:
    blocks: list[str] = []
    for server in _vibe_mcp_servers(servers):
        lines = [
            "",
            "[[mcp_servers]]",
            f"name = {json.dumps(server['name'])}",
            f"transport = {json.dumps(server['transport'])}",
        ]
        if server["transport"] == "stdio":
            lines.extend(
                [
                    f"command = {json.dumps(server['command'])}",
                    f"args = {json.dumps(server['args'])}",
                ]
            )
            if server.get("env"):
                lines.append(f"env = {_toml_inline_table(server['env'])}")
        else:
            lines.append(f"url = {json.dumps(server['url'])}")
        lines.append(f"tool_timeout_sec = {server['tool_timeout_sec']}")
        auth = server.get("auth")
        if auth:
            lines.extend(
                [
                    "",
                    "[mcp_servers.auth]",
                    f"type = {json.dumps(auth['type'])}",
                    f"headers = {_toml_inline_table(auth['headers'])}",
                ]
            )
        blocks.append("\n".join(lines))
    return "".join(blocks) + ("\n" if blocks else "")


def _toml_inline_table(values: dict) -> str:
    return (
        "{ " + ", ".join(f"{json.dumps(str(key))} = {json.dumps(str(value))}" for key, value in values.items()) + " }"
    )


__all__ = ["VibeHarness"]
