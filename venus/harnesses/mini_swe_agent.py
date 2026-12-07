"""mini-swe-agent Harness with audit-only native trajectories."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import yaml

from venus.harness.base import BaseHarness, HarnessContext
from venus.sandbox.protocol import Sandbox

from .base_assets import (
    configured_mcp_servers,
    extra_arguments,
    harness_environment,
    install_python_package,
    install_runner,
    prepare_control_dir,
    run_agent,
    upload_skill_sources,
)


class MiniSweAgentHarness(BaseHarness):
    name = "mini-swe-agent"

    async def install_cli(self, sb: Sandbox) -> None:
        await install_python_package(
            sb,
            venv="/opt/mini-swe-agent",
            package="mini-swe-agent",
            check_cmd="/opt/mini-swe-agent/bin/mini-swe-agent --help >/dev/null",
            tag="install-mini-swe-agent",
        )
        await install_runner(
            sb,
            Path(__file__).with_name("mini_swe_agent_runner.py"),
            "/opt/mini_swe_agent_runner.py",
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        await sb.exec(
            "mkdir -p /logs/agent /tmp/mswea-config /opt/venus-mini-swe-skills && "
            "chown -R agent:agent /logs/agent /tmp/mswea-config "
            "/opt/venus-mini-swe-skills",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await upload_skill_sources(sb, "/opt/venus-mini-swe-skills")
        config = ctx.kwargs.get("config")
        if config is not None:
            await sb.write_file(
                "/tmp/mswea-config/custom.yaml",
                yaml.safe_dump(config, sort_keys=False),
                user="agent",
            )

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        control_dir = await prepare_control_dir(sb, ctx.session_id)
        prompt_path = f"{control_dir}/prompt.txt"
        effective_prompt_path = f"{control_dir}/effective-prompt.txt"
        mcp_path = f"{control_dir}/mcp.json"
        await sb.write_file(prompt_path, prompt, user="agent")
        await sb.write_file(
            mcp_path,
            json.dumps(configured_mcp_servers(), ensure_ascii=False),
            user="agent",
        )
        prepare = (
            "python3 /opt/mini_swe_agent_runner.py "
            f"--prompt-file {shlex.quote(prompt_path)} "
            f"--output-file {shlex.quote(effective_prompt_path)} "
            f"--mcp-config {shlex.quote(mcp_path)} "
            "--skills-root /opt/venus-mini-swe-skills "
            f"--model {shlex.quote(ctx.model_label)} --protocol responses && "
        )
        config_flags = [
            "-c mini",
            "-c model.model_class=litellm_response",
            f"-c model.model_kwargs.extra_headers.X-Session-ID={shlex.quote(ctx.session_id)}",
        ]
        if ctx.kwargs.get("config") is not None:
            config_flags.append("-c /tmp/mswea-config/custom.yaml")
        if ctx.kwargs.get("reasoning_effort"):
            config_flags.append(
                "-c model.model_kwargs.reasoning.effort=" + shlex.quote(str(ctx.kwargs["reasoning_effort"]))
            )
        if ctx.kwargs.get("max_tokens") is not None:
            config_flags.append("-c model.model_kwargs.max_output_tokens=" + str(int(ctx.kwargs["max_tokens"])))
        extra = extra_arguments(ctx.kwargs)
        command = (
            f"/opt/mini-swe-agent/bin/mini-swe-agent --yolo "
            f"--model=openai/{shlex.quote(ctx.model_label)} "
            + (f"{extra} " if extra else "")
            + f'--task="$(cat {shlex.quote(effective_prompt_path)})" '
            "--output=/logs/agent/mini-swe-agent.trajectory.json "
            f"--cost-limit={shlex.quote(str(ctx.kwargs.get('cost_limit', '0')))} "
            + " ".join(config_flags)
            + " --exit-immediately 2>&1 </dev/null | "
            "stdbuf -oL tee /logs/agent/mini-swe-agent.txt"
        )
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=prepare + command,
            env=harness_environment(
                {
                    "OPENAI_API_KEY": ctx.session_id,
                    "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
                    "OPENAI_API_BASE": f"{ctx.adapter_url}/v1",
                    "MSWEA_API_KEY": ctx.session_id,
                    "MSWEA_CONFIGURED": "true",
                    "MSWEA_COST_TRACKING": "ignore_errors",
                    "HOME": "/home/agent",
                },
                ctx.kwargs.get("env"),
            ),
            time_budget_sec=time_budget_sec,
        )


__all__ = ["MiniSweAgentHarness"]
