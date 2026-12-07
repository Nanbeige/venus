"""Codex Harness using the OpenAI Responses wire protocol."""

from __future__ import annotations

import json
import shlex

from venus.harness.base import BaseHarness, HarnessContext
from venus.sandbox.protocol import Sandbox

from .base_assets import (
    configured_mcp_servers,
    execution_kwargs,
    extra_arguments,
    harness_environment,
    install_npm_package,
    run_agent,
    upload_skill_sources,
)


class CodexHarness(BaseHarness):
    name = "codex"

    async def install_cli(self, sb: Sandbox) -> None:
        from venus.sandbox.platform import platform_for

        if platform_for(sb).windows:
            version = execution_kwargs().get("version")
            _, output, _ = await sb.exec("& codex --version", check=True, idempotent=True)
            if version and output.strip().split()[-1] != str(version):
                raise ValueError("Windows image Codex version does not match pinned version")
            return
        version = execution_kwargs().get("version")
        await install_npm_package(
            sb,
            check_cmd="codex --version",
            registry_package="@openai/codex",
            version=version,
            # A pinned version demands that exact build.  No pin means no
            # version requirement, so a working CLI already in the image
            # satisfies it -- and the offline sandboxes have no registry to
            # install a second copy from anyway.
            precheck_cmd=(
                f"codex --version | awk 'NR == 1 {{ print $NF }}' | grep -Fx {shlex.quote(str(version))}"
                if version
                else "codex --version"
            ),
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        config = (
            f'model = {json.dumps(ctx.model_label)}\nmodel_provider = "slime"\n'
            f'model_reasoning_effort = {json.dumps(str(ctx.kwargs.get("reasoning_effort", "high")))}\n\n'
            "[model_providers.slime]\n"
            f'name = "slime"\nbase_url = {json.dumps(f"{ctx.adapter_url}/v1")}\n'
            'env_key = "OPENAI_API_KEY"\nwire_api = "responses"\n'
        )
        mcp_config = _codex_mcp_toml(configured_mcp_servers())
        if mcp_config:
            config += "\n" + mcp_config
        from venus.sandbox.platform import platform_for

        platform = platform_for(sb)
        if platform.windows:
            config_dir = platform.join(platform.home, ".codex")
            await sb.exec(platform.mkdir(config_dir), check=True, idempotent=True)
            await sb.exec(platform.mkdir(platform.join(platform.logs, "codex")), check=True, idempotent=True)
            await sb.write_file(platform.join(config_dir, "config.toml"), config, user="agent")
            await sb.write_file(
                platform.join(config_dir, "auth.json"), json.dumps({"OPENAI_API_KEY": ctx.session_id}), user="agent"
            )
            return
        await sb.exec(
            "mkdir -p /home/agent/.codex /home/agent/.agents/skills "
            "/logs/agent/codex && chown -R agent:agent "
            "/home/agent/.codex /home/agent/.agents /logs/agent",
            check=True,
            timeout=60,
            idempotent=True,
        )
        await sb.write_file("/home/agent/.codex/config.toml", config, user="agent")
        await sb.write_file(
            "/home/agent/.codex/auth.json",
            json.dumps({"OPENAI_API_KEY": ctx.session_id}),
            user="agent",
        )
        await upload_skill_sources(sb, "/home/agent/.agents/skills")

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        from venus.sandbox.platform import platform_for, ps_quote

        platform = platform_for(sb)
        if platform.windows:
            resume = "resume --last " if ctx.kwargs.get("resume") else ""
            command = (
                f"& codex exec {resume}--dangerously-bypass-approvals-and-sandbox "
                f"--skip-git-repo-check --model {ps_quote(ctx.model_label)} --json "
                "--disable unified_exec --disable multi_agent -c 'web_search=\"disabled\"' "
                + " ".join(ps_quote(item) for item in ctx.kwargs.get("extra_args", []))
                + " -- "
                + ps_quote(prompt)
                + " 2> "
                + ps_quote(platform.join(platform.logs, "codex", "codex.stderr.log"))
                + " | Out-File -Encoding utf8 -LiteralPath "
                + ps_quote(platform.join(platform.logs, "codex", "codex.jsonl"))
                + "\nexit $LASTEXITCODE"
            )
            return await run_agent(
                sb,
                workdir=ctx.workdir,
                start_cmd=command,
                env=harness_environment(
                    {
                        "OPENAI_API_KEY": ctx.session_id,
                        "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
                        "CODEX_HOME": platform.join(platform.home, ".codex"),
                    },
                    ctx.kwargs.get("env"),
                ),
                time_budget_sec=time_budget_sec,
            )
        resume = "resume --last " if ctx.kwargs.get("resume") else ""
        command = (
            f"codex exec {resume}--dangerously-bypass-approvals-and-sandbox "
            f"--skip-git-repo-check --model {shlex.quote(ctx.model_label)} --json "
            "--disable unified_exec --disable multi_agent -c 'web_search=\"disabled\"' "
        )
        extra = extra_arguments(ctx.kwargs)
        if extra:
            command += extra + " "
        command += (
            f"-- {shlex.quote(prompt)} </dev/null "
            "> /logs/agent/codex/codex.jsonl "
            "2> /logs/agent/codex/codex.stderr.log"
        )
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(
                {
                    "OPENAI_API_KEY": ctx.session_id,
                    "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
                    "CODEX_HOME": "/home/agent/.codex",
                },
                ctx.kwargs.get("env"),
            ),
            time_budget_sec=time_budget_sec,
        )


def _codex_mcp_toml(servers: dict[str, dict]) -> str:
    lines: list[str] = []
    for name, server in servers.items():
        table = f"mcp_servers.{json.dumps(name)}"
        lines.append(f"[{table}]")
        transport = server.get("transport")
        if transport == "stdio":
            lines.append(f"command = {json.dumps(server['command'])}")
            lines.append("args = " + json.dumps(list(server.get("args") or []), ensure_ascii=False))
            nested = "env"
            values = server.get("env")
        else:
            lines.append(f"url = {json.dumps(server['url'])}")
            nested = "http_headers"
            values = server.get("headers")
        if server.get("timeout_sec") is not None:
            lines.append(f"tool_timeout_sec = {float(server['timeout_sec'])}")
        lines.append("")
        if values:
            lines.append(f"[{table}.{nested}]")
            for key, value in values.items():
                lines.append(f"{json.dumps(str(key))} = {json.dumps(str(value))}")
            lines.append("")
    return "\n".join(lines).rstrip() + ("\n" if lines else "")


__all__ = ["CodexHarness"]
