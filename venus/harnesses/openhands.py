"""OpenHands Harness."""

from __future__ import annotations

import json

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

_SKILLS_ROOT = "/home/agent/.openhands-extensions/skills"
_SKILL_LAUNCHER_PATH = "/home/agent/.openhands-extensions/skill_launcher.py"
_SKILL_LAUNCHER = """from __future__ import annotations

import os
from pathlib import Path


root = Path(os.environ["VENUS_SKILLS_ROOT"])
sections = []
for skill_file in sorted(root.glob("*/SKILL.md")):
    sections.append(
        f"## Skill: {skill_file.parent.name}\\n{skill_file.read_text(encoding='utf-8')}"
    )
prompt = os.environ["VENUS_TASK"]
if sections:
    prompt = (
        "Use the following Venus Skills as task-specific instructions.\\n\\n"
        + "\\n\\n".join(sections)
        + "\\n\\n## Task\\n"
        + prompt
    )
prefix = os.environ.get("VENUS_TASK_PREFIX", "")
os.execvp(os.sys.argv[1], [*os.sys.argv[1:], prefix + prompt])
"""


class OpenHandsHarness(BaseHarness):
    name = "openhands"

    async def install_cli(self, sb: Sandbox) -> None:
        await install_python_package(
            sb,
            venv="/opt/openhands-venv",
            package="openhands-ai==0.62.0",
            check_cmd="/opt/openhands-venv/bin/python -m openhands.core.main --help >/dev/null",
            tag="install-openhands",
            allow_prereleases=True,
            system_packages=("tmux",),
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        await sb.exec(
            f"mkdir -p /home/agent/.openhands {_SKILLS_ROOT} "
            "/logs/agent/completions && chown -R agent:agent "
            "/home/agent/.openhands /home/agent/.openhands-extensions /logs/agent",
            check=True,
            timeout=30,
            idempotent=True,
        )
        mcp_config = _openhands_mcp_toml(configured_mcp_servers())
        await sb.write_file("/home/agent/.openhands/config.toml", mcp_config, user="agent")
        await sb.write_file(_SKILL_LAUNCHER_PATH, _SKILL_LAUNCHER, user="agent")
        await upload_skill_sources(sb, _SKILLS_ROOT)

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        extra = extra_arguments(ctx.kwargs)
        command = (
            f"/opt/openhands-venv/bin/python {_SKILL_LAUNCHER_PATH} "
            "/opt/openhands-venv/bin/python -m openhands.core.main "
            "--config-file /home/agent/.openhands/config.toml " + (f"{extra} " if extra else "") + "2>&1 </dev/null | "
            "stdbuf -oL tee /logs/agent/openhands.jsonl"
        )
        environment = harness_environment(
            {
                "LLM_API_KEY": ctx.session_id,
                "LLM_BASE_URL": f"{ctx.adapter_url}/v1",
                "LLM_MODEL": f"openai/{ctx.model_label}",
                "VENUS_SKILLS_ROOT": _SKILLS_ROOT,
                "VENUS_TASK": prompt,
                "VENUS_TASK_PREFIX": "--task=",
                "AGENT_ENABLE_PROMPT_EXTENSIONS": "false",
                "AGENT_ENABLE_BROWSING": "false",
                "ENABLE_BROWSER": "false",
                "SKIP_DEPENDENCY_CHECK": "1",
                "RUN_AS_OPENHANDS": "false",
                "RUNTIME": "local",
                "SU_TO_USER": "false",
                "SAVE_TRAJECTORY_PATH": "/logs/agent/openhands.trajectory.json",
                "FILE_STORE": "local",
                "FILE_STORE_PATH": "/logs/agent",
                "LLM_LOG_COMPLETIONS": "true",
                "LLM_LOG_COMPLETIONS_FOLDER": "/logs/agent/completions",
                "HOME": "/home/agent",
            },
            ctx.kwargs.get("env"),
        )
        if ctx.kwargs.get("max_iterations") is not None:
            environment["MAX_ITERATIONS"] = str(ctx.kwargs["max_iterations"])
        if str(ctx.kwargs.get("rendering", "native")) == "xml":
            environment["LLM_DISABLE_TOOL_CALLS"] = "true"
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=environment,
            time_budget_sec=time_budget_sec,
        )


_DEFAULT_MCP_TIMEOUT_SEC = 120.0


def _openhands_mcp_servers(servers: dict[str, dict]) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = {
        "stdio_servers": [],
        "shttp_servers": [],
        "sse_servers": [],
    }
    for name, server in servers.items():
        transport = server.get("transport")
        timeout_sec = float(server.get("timeout_sec", _DEFAULT_MCP_TIMEOUT_SEC))
        if transport == "stdio":
            entry = {
                "name": name,
                "command": server["command"],
                "args": list(server.get("args") or []),
                "env": dict(server.get("env") or {}),
            }
            result["stdio_servers"].append(entry)
        elif transport == "streamable-http":
            result["shttp_servers"].append({"url": server["url"], "timeout": int(timeout_sec)})
        else:
            result["sse_servers"].append({"url": server["url"]})
    return result


def _openhands_mcp_toml(servers: dict[str, dict]) -> str:
    native = _openhands_mcp_servers(servers)
    if not any(native.values()):
        return ""
    blocks: list[str] = []
    for server in native["stdio_servers"]:
        lines = [
            "[[mcp.stdio_servers]]",
            f"name = {json.dumps(server['name'])}",
            f"command = {json.dumps(server['command'])}",
            f"args = {json.dumps(server['args'])}",
        ]
        if server["env"]:
            lines.append(f"env = {_toml_inline_table(server['env'])}")
        blocks.append("\n".join(lines))
    for server in native["shttp_servers"]:
        blocks.append(
            "\n".join(
                [
                    "[[mcp.shttp_servers]]",
                    f"url = {json.dumps(server['url'])}",
                    f"timeout = {server['timeout']}",
                ]
            )
        )
    for server in native["sse_servers"]:
        blocks.append(
            "\n".join(
                [
                    "[[mcp.sse_servers]]",
                    f"url = {json.dumps(server['url'])}",
                ]
            )
        )
    return "\n\n".join(blocks) + "\n"


def _toml_inline_table(values: dict) -> str:
    return (
        "{ " + ", ".join(f"{json.dumps(str(key))} = {json.dumps(str(value))}" for key, value in values.items()) + " }"
    )


__all__ = [
    "OpenHandsHarness",
    "_SKILL_LAUNCHER",
    "_openhands_mcp_servers",
    "_openhands_mcp_toml",
]
