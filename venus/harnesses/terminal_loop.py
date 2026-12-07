"""Minimal terminal tool-loop Harness."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

from venus.harness.base import BaseHarness, HarnessContext
from venus.sandbox.protocol import Sandbox

from .base_assets import (
    configured_mcp_servers,
    execution_extensions,
    extra_arguments,
    harness_environment,
    install_runner,
    prepare_control_dir,
    run_agent,
)


class TerminalLoopHarness(BaseHarness):
    name = "terminal-loop"

    async def install_cli(self, sb: Sandbox) -> None:
        await install_runner(
            sb,
            Path(__file__).with_name("terminal_loop_runner.py"),
            "/opt/terminal-loop.py",
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        del ctx
        await sb.exec(
            "mkdir -p /logs/agent && chown -R agent:agent /logs/agent",
            check=True,
            timeout=30,
            idempotent=True,
        )

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        control_dir = await prepare_control_dir(sb, ctx.session_id)
        prompt_path = f"{control_dir}/prompt.txt"
        skills = []
        for source in execution_extensions().skills.sources:
            for skill_dir in sorted(source.path.iterdir()):
                skill_file = skill_dir / "SKILL.md"
                if skill_file.is_file():
                    skills.append(f"## Skill: {skill_dir.name}\n\n{skill_file.read_text()}")
        effective_prompt = prompt
        if skills:
            effective_prompt = (
                "Follow the applicable Skills below while completing the task.\n\n"
                + "\n\n".join(skills)
                + "\n\n# Task\n\n"
                + prompt
            )
        await sb.write_file(prompt_path, effective_prompt, user="agent")
        mcp_path = f"{control_dir}/mcp.json"
        await sb.write_file(
            mcp_path,
            json.dumps(configured_mcp_servers(), ensure_ascii=False),
            user="agent",
        )
        command = (
            "python3 /opt/terminal-loop.py "
            f"--prompt-file {shlex.quote(prompt_path)} "
            "--trace-file /logs/agent/terminal-loop/trace.jsonl "
            f"--final-file {shlex.quote(ctx.workdir + '/final.txt')} "
            f"--workdir {shlex.quote(ctx.workdir)} "
            f"--mcp-config {shlex.quote(mcp_path)} "
            f"--model {shlex.quote(ctx.model_label)} "
            f"--max-steps {int(ctx.kwargs.get('max_steps', 25))} "
            f"--max-tokens {int(ctx.kwargs.get('max_tokens', 8192))} "
            f"--command-timeout {int(ctx.kwargs.get('command_timeout', 120))} "
            + extra_arguments(ctx.kwargs)
            + (" " if ctx.kwargs.get("extra_args") else "")
            + "2>&1 | stdbuf -oL tee /logs/agent/terminal-loop.txt"
        )
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(
                {
                    "OPENAI_API_KEY": ctx.session_id,
                    "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
                    "PYTHONPATH": "/opt/venus-tool-runtime",
                    "HOME": "/home/agent",
                },
                ctx.kwargs.get("env"),
            ),
            time_budget_sec=time_budget_sec,
        )


__all__ = ["TerminalLoopHarness"]
