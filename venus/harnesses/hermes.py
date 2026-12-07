"""Hermes Agent Harness."""

from __future__ import annotations

import shlex

import yaml

from venus.harness.base import BaseHarness, HarnessContext
from venus.sandbox.protocol import Sandbox

from .base_assets import (
    McpDialect,
    configured_mcp_servers,
    execution_kwargs,
    extra_arguments,
    format_mcp_servers,
    harness_environment,
    install_python_package,
    run_agent,
    upload_skill_sources,
)


class HermesHarness(BaseHarness):
    name = "hermes"

    async def install_cli(self, sb: Sandbox) -> None:
        await sb.exec(
            "chmod a+rx /opt/hermes/bin/python /opt/hermes/bin/hermes 2>/dev/null || true",
            user="root",
            check=False,
            timeout=30,
            idempotent=True,
        )
        version = execution_kwargs().get("version")
        await install_python_package(
            sb,
            venv="/opt/hermes",
            package=f"hermes-agent[mcp]{f'=={version}' if version else ''}",
            check_cmd="/opt/hermes/bin/hermes version",
            tag="install-hermes",
            # No pin means no version requirement: an existing venv satisfies
            # it.  Probe for the files rather than executing them -- the pinned
            # image ships the interpreter without the exec bit and write_config
            # repairs that later, so an exec probe would report "missing" and
            # trigger a pointless offline install.
            precheck_cmd=(
                "test -x /opt/hermes/bin/hermes && /opt/hermes/bin/python -c "
                + shlex.quote(
                    f"import importlib.metadata as m, sys; sys.exit(m.version('hermes-agent') != {str(version)!r})"
                )
                if version
                else "test -f /opt/hermes/bin/hermes && test -f /opt/hermes/bin/python"
            ),
            # Released Hermes dependencies provide wheels for the sandbox's
            # Python platform. Installing a complete compiler toolchain first
            # adds 15-20 minutes of apt traffic to every fresh sandbox.
            install_build_tools=False,
            # Hermes' optional MCP dependency set is large and fresh GDPval
            # sandboxes have no wheel cache. Production observations show a
            # successful cold install can exceed 30 minutes.
            time_budget_sec=5400,
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        # The pinned image ships the venv on a read-only layer with a
        # non-executable interpreter bit.  Repair the mode before the agent
        # user invokes the console script (the shebang otherwise fails 126).
        await sb.exec(
            "chmod a+rx /opt/hermes/bin/python /opt/hermes/bin/hermes 2>/dev/null || true",
            user="root",
            check=False,
            timeout=30,
            idempotent=True,
        )
        config = {
            "model": {
                "default": ctx.model_label,
                "provider": "custom",
                "base_url": f"{ctx.adapter_url}/v1",
                "api_key": ctx.session_id,
                "api_mode": "chat_completions",
                "max_tokens": int(ctx.kwargs.get("max_tokens", 32768)),
            },
            "toolsets": ["hermes-cli"],
            "agent": {"max_turns": int(ctx.kwargs.get("max_turns", 90))},
            "memory": {"memory_enabled": False, "user_profile_enabled": False},
            "terminal": {"backend": "local", "timeout": 180},
        }
        mcp_servers = _hermes_mcp_servers(configured_mcp_servers())
        if mcp_servers:
            config["mcp_servers"] = mcp_servers
        await sb.exec(
            "mkdir -p /home/agent/.hermes/skills /home/agent/.hermes/sessions "
            "/logs/agent && chown -R agent:agent /home/agent/.hermes /logs/agent",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await sb.write_file(
            "/home/agent/.hermes/config.yaml",
            yaml.safe_dump(config, sort_keys=False),
            user="agent",
        )
        await upload_skill_sources(sb, "/home/agent/.hermes/skills")

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        extra = extra_arguments(ctx.kwargs)
        command = (
            "/opt/hermes/bin/hermes --yolo chat "
            f"-q {shlex.quote(prompt)} -Q --model {shlex.quote(ctx.model_label)}"
            + (f" {extra}" if extra else "")
            + " 2>&1 | stdbuf -oL tee /logs/agent/hermes.txt; "
            "status=${PIPESTATUS[0]}; /opt/hermes/bin/hermes sessions export "
            "/logs/agent/hermes-session.jsonl --source cli "
            # Keep the export's own diagnostics: when it writes an empty file the
            # session later fails collection with "native artifacts contain no
            # final assistant response", and discarding stderr here leaves no way
            # to tell why.  Still non-fatal -- the run itself already succeeded.
            "> /logs/agent/hermes-export.log 2>&1 || "
            'echo "hermes sessions export failed with $?" '
            ">> /logs/agent/hermes-export.log; "
            "exit $status"
        )
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(
                {
                    "OPENAI_API_KEY": ctx.session_id,
                    "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
                    "HERMES_HOME": "/home/agent/.hermes",
                    "TERMINAL_ENV": "local",
                    "HOME": "/home/agent",
                },
                {**dict(ctx.kwargs.get("env") or {}), "TERMINAL_ENV": "local"},
            ),
            time_budget_sec=time_budget_sec,
            user="agent",
        )


_HERMES_MCP_DIALECT = McpDialect(
    remote_type_field="transport", http_type="http", sse_type="sse", timeout_key="timeout", timeout_unit="sec"
)


def _hermes_mcp_servers(servers: dict[str, dict]) -> dict[str, dict]:
    return format_mcp_servers(servers, _HERMES_MCP_DIALECT)


__all__ = ["HermesHarness"]
