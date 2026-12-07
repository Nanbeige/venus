"""Trae Agent Harness."""

from __future__ import annotations

import yaml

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

_SKILLS_ROOT = "/home/agent/.trae/skills"
_SKILL_LAUNCHER_PATH = "/home/agent/.trae/skill_launcher.py"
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
os.execvp(os.sys.argv[1], [*os.sys.argv[1:], "--", prompt])
"""


class TraeAgentHarness(BaseHarness):
    name = "trae-agent"

    async def install_cli(self, sb: Sandbox) -> None:
        await install_python_package(
            sb,
            venv="/opt/trae-agent",
            package=[
                "trae-agent[test,evaluation] @ git+https://github.com/bytedance/trae-agent.git",
                "pydantic<2.12",
            ],
            check_cmd="/opt/trae-agent/bin/trae-cli --help >/dev/null",
            tag="install-trae-agent",
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        config = yaml.safe_dump(_trae_config(ctx, configured_mcp_servers()), sort_keys=False)
        await sb.exec(
            f"mkdir -p {_SKILLS_ROOT} /logs/agent && chown -R agent:agent /home/agent/.trae /logs/agent",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await sb.write_file("/home/agent/.trae/config.yaml", config, user="agent")
        await sb.write_file(_SKILL_LAUNCHER_PATH, _SKILL_LAUNCHER, user="agent")
        await upload_skill_sources(sb, _SKILLS_ROOT)

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        extra = extra_arguments(ctx.kwargs)
        command = (
            f"/opt/trae-agent/bin/python {_SKILL_LAUNCHER_PATH} "
            "/opt/trae-agent/bin/trae-cli run "
            "--config-file /home/agent/.trae/config.yaml --working-dir . "
            "--trajectory-file /logs/agent/trae-trajectory.json "
            "--patch-path /logs/agent/trae-agent.patch --console-type simple "
            + (f"{extra} " if extra else "")
            + "2>&1 | "
            "stdbuf -oL tee /logs/agent/trae-agent.txt"
        )
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(
                {
                    "OPENAI_API_KEY": ctx.session_id,
                    "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
                    "VENUS_SKILLS_ROOT": _SKILLS_ROOT,
                    "VENUS_TASK": prompt,
                    "HOME": "/home/agent",
                    "PATH": "/opt/trae-agent/bin:/usr/local/bin:/usr/bin:/bin",
                },
                ctx.kwargs.get("env"),
            ),
            time_budget_sec=time_budget_sec,
        )


def _trae_config(ctx: HarnessContext, servers: dict[str, dict]) -> dict:
    mcp_servers: dict[str, dict] = {}
    for name, server in servers.items():
        transport = str(server.get("transport") or "stdio")
        if transport != "stdio":
            raise ValueError(f"trae-agent does not support {transport!r} MCP transport (server {name!r})")
        entry: dict = {
            "command": server["command"],
            "args": list(server.get("args") or []),
            "env": dict(server.get("env") or {}),
        }
        mcp_servers[name] = entry

    return {
        "agents": {
            "trae_agent": {
                "enable_lakeview": False,
                "model": "slime_model",
                "max_steps": int(ctx.kwargs.get("max_steps", 200)),
                "tools": [
                    # Upstream has no synthetic "mcp" registry entry. Agent.run()
                    # calls initialise_mcp() when allow_mcp_servers is non-empty;
                    # discovered MCPTool instances are appended to this tool list.
                    "bash",
                    "str_replace_based_edit_tool",
                    "sequentialthinking",
                    "task_done",
                ],
            }
        },
        "model_providers": {
            "openai": {
                "api_key": ctx.session_id,
                "provider": "openai",
                "base_url": f"{ctx.adapter_url}/v1",
            }
        },
        "models": {
            "slime_model": {
                "model_provider": "openai",
                "model": ctx.model_label,
                "max_tokens": int(ctx.kwargs.get("max_tokens", 16384)),
                "temperature": float(ctx.kwargs.get("temperature", 0.7)),
                "top_p": float(ctx.kwargs.get("top_p", 0.95)),
                "top_k": int(ctx.kwargs.get("top_k", 20)),
                "max_retries": 10,
                "parallel_tool_calls": True,
            }
        },
        "mcp_servers": mcp_servers,
        "allow_mcp_servers": list(mcp_servers),
    }


__all__ = ["TraeAgentHarness", "_SKILL_LAUNCHER", "_trae_config"]
