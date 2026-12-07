"""SWE-agent Harness with native trajectory auditing."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

from venus.harness.base import BaseHarness, HarnessContext
from venus.sandbox.protocol import Sandbox, exec_and_wait
from venus.sandbox.system_packages import INSTALL_ATTEMPTS, install_system_packages, retry_shell_function

from .base_assets import (
    configured_mcp_servers,
    execution_kwargs,
    extra_arguments,
    harness_environment,
    install_runner,
    prepare_control_dir,
    upload_skill_sources,
)


class SweAgentHarness(BaseHarness):
    name = "swe-agent"

    async def install_cli(self, sb: Sandbox) -> None:
        version = execution_kwargs().get("version")
        branch = f"--branch {shlex.quote(str(version))} " if version else ""
        await install_system_packages(
            sb,
            debian=("bash", "curl", "build-essential", "git", "tmux"),
            alpine=("bash", "curl", "build-base", "git", "tmux"),
            rhel=("bash", "curl", "gcc", "gcc-c++", "make", "git", "tmux"),
        )
        command = (
            "set -euo pipefail; " + retry_shell_function() + 'export PATH="$HOME/.local/bin:$PATH"; '
            "if ! command -v uv >/dev/null 2>&1; then "
            "retry uv-download 3 curl -LsSf --retry 3 "
            "-o /tmp/install-uv.sh https://astral.sh/uv/install.sh; "
            "sh /tmp/install-uv.sh; fi; "
            f"retry uv-python-install {INSTALL_ATTEMPTS} uv python install 3.12; "
            "rm -rf /opt/sweagent-repo /opt/sweagent-repo.partial /opt/sweagent-venv "
            "/opt/sweagent-configs /opt/sweagent-tools; "
            "clone_sweagent() { rm -rf /opt/sweagent-repo.partial; "
            "git clone --depth 1 "
            f"{branch}https://github.com/SWE-agent/SWE-agent.git "
            "/opt/sweagent-repo.partial; }; "
            f"retry sweagent-clone {INSTALL_ATTEMPTS} clone_sweagent; "
            "mv /opt/sweagent-repo.partial /opt/sweagent-repo; "
            "uv venv /opt/sweagent-venv --python 3.12; "
            f"retry sweagent-install {INSTALL_ATTEMPTS} uv pip install "
            "--python /opt/sweagent-venv/bin/python /opt/sweagent-repo; "
            "site_packages=$(/opt/sweagent-venv/bin/python -c "
            "'import site; print(site.getsitepackages()[0])'); "
            'cp -a /opt/sweagent-repo/config "$site_packages/config"; '
            'cp -a /opt/sweagent-repo/tools "$site_packages/tools"; '
            'mkdir -p "$site_packages/trajectories"; '
            "cp -a /opt/sweagent-repo/config /opt/sweagent-configs; "
            "cp -a /opt/sweagent-repo/tools /opt/sweagent-tools; "
            '/opt/sweagent-venv/bin/python -c "import importlib.metadata as m; '
            "print(m.version('sweagent'))\""
        )
        code, output = await exec_and_wait(
            sb,
            cmd=command,
            user="root",
            time_budget_sec=1800,
            tag="install-swe-agent",
            want_output=True,
        )
        if code != 0:
            raise RuntimeError(f"online SWE-agent install failed ({code}): {output[-2000:]}")
        await sb.write_file(
            "/usr/local/bin/sweagent",
            "#!/bin/sh\n"
            "export SWE_AGENT_CONFIG_DIR=/opt/sweagent-configs\n"
            "export SWE_AGENT_TOOLS_DIR=/opt/sweagent-tools\n"
            "export SWE_AGENT_TRAJECTORY_DIR=/logs/agent/swe-agent-output\n"
            'exec /opt/sweagent-venv/bin/python -m sweagent.run.run "$@"\n',
        )
        await sb.exec(
            "chmod +x /usr/local/bin/sweagent && /opt/sweagent-venv/bin/python -c 'import sweagent.run.run'",
            check=True,
            timeout=60,
            idempotent=True,
        )
        await install_runner(
            sb,
            Path(__file__).with_name("mini_swe_agent_runner.py"),
            "/opt/mini_swe_agent_runner.py",
        )
        await install_runner(
            sb,
            Path(__file__).with_name("swe_agent_runner.py"),
            "/opt/swe_agent_runner.py",
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        await sb.exec(
            "mkdir -p /logs/agent/swe-agent-output /opt/venus-swe-agent-skills && "
            "chown -R agent:agent /logs/agent /opt/venus-swe-agent-skills",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await upload_skill_sources(sb, "/opt/venus-swe-agent-skills")
        await sb.write_file(
            "/logs/agent/problem_statement.md",
            str(ctx.kwargs.get("instruction_override", "")),
            user="agent",
        )

    async def launch_and_wait(
        self,
        sb: Sandbox,
        ctx: HarnessContext,
        prompt: str,
        time_budget_sec: int,
    ) -> int:
        control_dir = await prepare_control_dir(sb, ctx.session_id)
        prompt_path = f"{control_dir}/prompt.txt"
        mcp_path = f"{control_dir}/mcp.json"
        await sb.write_file(prompt_path, prompt, user="agent")
        await sb.write_file(
            mcp_path,
            json.dumps(configured_mcp_servers(), ensure_ascii=False),
            user="agent",
        )
        prepare = (
            "python3 /opt/swe_agent_runner.py "
            f"--prompt-file {shlex.quote(prompt_path)} "
            "--output-file /logs/agent/problem_statement.md "
            f"--mcp-config {shlex.quote(mcp_path)} "
            "--skills-root /opt/venus-swe-agent-skills "
            f"--model {shlex.quote(ctx.model_label)} && "
        )
        config_path = str(ctx.kwargs.get("config_path", "/opt/sweagent-configs/default_backticks.yaml"))
        flags = [
            "sweagent run",
            f"--agent.model.name=hosted_vllm/{shlex.quote(ctx.model_label)}",
            "--problem_statement.path=/logs/agent/problem_statement.md",
            "--env.deployment.type=local",
            "--output_dir=/logs/agent/swe-agent-output",
            f"--config={shlex.quote(config_path)}",
            f"--agent.model.api_base={shlex.quote(ctx.adapter_url + '/v1')}",
            f"--agent.model.api_key={shlex.quote(ctx.session_id)}",
            "--agent.model.per_instance_cost_limit=0",
            "--agent.model.total_cost_limit=0",
            "--agent.model.max_input_tokens=0",
        ]
        for key, cli in (
            ("temperature", "--agent.model.temperature"),
            ("top_p", "--agent.model.top_p"),
            ("max_input_tokens", "--agent.model.max_input_tokens"),
        ):
            if ctx.kwargs.get(key) is not None:
                flags.append(f"{cli}={shlex.quote(str(ctx.kwargs[key]))}")
        extra = extra_arguments(ctx.kwargs)
        command = (
            prepare
            + "{ "
            + (
                "set +u; . /etc/profile.d/testbed-conda.sh 2>/dev/null || true; set -u; "
                "if [ -d /testbed ]; then "
                "repo_args=(--env.repo.type=preexisting --env.repo.repo_name=/testbed); "
                "else "
                'if ! git -C "$PWD" rev-parse --git-dir >/dev/null 2>&1; then '
                'git -C "$PWD" init -q; '
                'git -C "$PWD" config user.name Venus; '
                'git -C "$PWD" config user.email venus@localhost; '
                'touch "$PWD/.gitignore"; git -C "$PWD" add .gitignore; '
                'git -C "$PWD" commit -qm initial; fi; '
                'repo_args=(--env.repo.type=preexisting --env.repo.repo_name="$PWD"); fi; '
                + " ".join(flags)
                + (f" {extra}" if extra else "")
                + ' "${repo_args[@]}"'
                + " 2>&1 | stdbuf -oL tee /logs/agent/swe-agent.txt; "
                "status=${PIPESTATUS[0]}; "
                "trajectory=$(find /logs/agent/swe-agent-output -name '*.traj' -print -quit); "
                'if [ -n "$trajectory" ]; then cp "$trajectory" '
                "/logs/agent/swe-agent.trajectory.json; fi; exit $status; }"
            )
        )
        environment = harness_environment(
            {
                "OPENAI_API_KEY": ctx.session_id,
                "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
                "HOME": "/root",
            },
            ctx.kwargs.get("env"),
        )
        code, _ = await exec_and_wait(
            sb,
            cmd=command,
            user="root",
            env=environment,
            workdir=ctx.workdir,
            out_file="/logs/agent/swe-agent-launch.txt",
            time_budget_sec=time_budget_sec,
            tag="swe-agent",
            want_output=False,
        )
        return code


__all__ = ["SweAgentHarness"]
