"""Aider Harness."""

from __future__ import annotations

import json
import shlex
import textwrap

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

_AIDER_EXTENSION_ROOT = "/home/agent/.aider"
_AIDER_COMPAT_RUNNER = textwrap.dedent(
    r"""
    import argparse
    import json
    import os
    import subprocess
    from pathlib import Path


    def request(process, request_id, method, params=None):
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            payload["params"] = params
        process.stdin.write(json.dumps(payload) + "\n")
        process.stdin.flush()
        while True:
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f"MCP server closed while handling {method}")
            message = json.loads(line)
            if message.get("id") != request_id:
                continue
            if message.get("error") is not None:
                raise RuntimeError(f"MCP {method} failed: {message['error']}")
            return message.get("result") or {}


    def mcp_context(config_path):
        sections = []
        config = json.loads(Path(config_path).read_text())
        for server_name, server in config.items():
            if server.get("transport") != "stdio":
                raise ValueError("Aider compatibility adapter supports stdio MCP only")
            process = subprocess.Popen(
                [server["command"], *server.get("args", [])],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                env={**os.environ, **server.get("env", {})},
            )
            try:
                request(process, 1, "initialize", {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "venus-aider", "version": "1"},
                })
                process.stdin.write(json.dumps({
                    "jsonrpc": "2.0", "method": "notifications/initialized"
                }) + "\n")
                process.stdin.flush()
                tools = request(process, 2, "tools/list").get("tools", [])
                for offset, tool in enumerate(tools, 3):
                    schema = tool.get("inputSchema") or {}
                    if schema.get("required"):
                        continue
                    result = request(
                        process, offset, "tools/call", {"name": tool["name"], "arguments": {}}
                    )
                    content = result.get("content") or []
                    rendered = "\n".join(
                        str(item.get("text") or item.get("data") or item)
                        for item in content if isinstance(item, dict)
                    )
                    sections.append(f"MCP {server_name}/{tool['name']} result:\n{rendered}")
            finally:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
        return sections


    def skill_context(root):
        return [
            f"Skill {path.parent.name}:\n{path.read_text()}"
            for path in sorted(Path(root).glob("*/SKILL.md"))
        ]


    parser = argparse.ArgumentParser()
    parser.add_argument("--mcp-config", required=True)
    parser.add_argument("--skills-root", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    context = [*skill_context(args.skills_root), *mcp_context(args.mcp_config)]
    prompt = args.prompt
    if context:
        prompt = (
            "Follow the applicable Skills and use the MCP results below while completing "
            "the task.\n\n" + "\n\n".join(context) + "\n\nTask:\n" + prompt
        )
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    raise SystemExit(subprocess.call([*command, "--message", prompt]))
    """
).lstrip()


class AiderHarness(BaseHarness):
    name = "aider"

    async def install_cli(self, sb: Sandbox) -> None:
        await install_python_package(
            sb,
            venv="/opt/aider",
            package="aider-chat",
            check_cmd="/opt/aider/bin/aider --version",
            tag="install-aider",
        )
        await sb.write_file("/opt/venus-aider-compat.py", _AIDER_COMPAT_RUNNER)

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        del ctx
        await sb.exec(
            "mkdir -p /logs/agent && chown -R agent:agent /logs/agent",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await sb.exec(
            f"mkdir -p {_AIDER_EXTENSION_ROOT}/skills && chown -R agent:agent {_AIDER_EXTENSION_ROOT}",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await upload_skill_sources(sb, f"{_AIDER_EXTENSION_ROOT}/skills")
        await sb.write_file(
            f"{_AIDER_EXTENSION_ROOT}/mcp.json",
            json.dumps(configured_mcp_servers(), ensure_ascii=False),
            user="agent",
        )

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        flags = ["--yes", "--chat-history-file=/logs/agent/aider.chat.history.md"]
        if ctx.kwargs.get("resume"):
            flags.append("--restore-chat-history")
        for key, cli in (
            ("reasoning_effort", "--reasoning-effort"),
            ("thinking_tokens", "--thinking-tokens"),
            ("test_cmd", "--test-cmd"),
            ("map_tokens", "--map-tokens"),
        ):
            if ctx.kwargs.get(key) is not None:
                flags.extend([cli, shlex.quote(str(ctx.kwargs[key]))])
        extra = extra_arguments(ctx.kwargs)
        command = (
            "python3 /opt/venus-aider-compat.py "
            f"--mcp-config {_AIDER_EXTENSION_ROOT}/mcp.json "
            f"--skills-root {_AIDER_EXTENSION_ROOT}/skills "
            f"--prompt {shlex.quote(prompt)} -- /opt/aider/bin/aider "
            + " ".join(flags)
            + f" --model openai/{shlex.quote(ctx.model_label)} "
            + (f" {extra}" if extra else "")
            + " 2>&1 | stdbuf -oL tee /logs/agent/aider.txt"
        )
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(
                {
                    "OPENAI_API_KEY": ctx.session_id,
                    "OPENAI_API_BASE": f"{ctx.adapter_url}/v1",
                    "AIDER_API_KEY": f"openai={ctx.session_id}",
                    "HOME": "/home/agent",
                },
                ctx.kwargs.get("env"),
            ),
            time_budget_sec=time_budget_sec,
        )


__all__ = ["AiderHarness"]
