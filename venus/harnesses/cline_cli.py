"""Cline CLI Harness using the OpenAI Responses protocol."""

from __future__ import annotations

import json
import shlex

from venus.harness.base import BaseHarness, HarnessContext
from venus.sandbox.protocol import Sandbox

from .base_assets import (
    McpDialect,
    configured_mcp_servers,
    execution_kwargs,
    extra_arguments,
    format_mcp_servers,
    harness_environment,
    install_npm_package,
    run_agent,
    upload_skill_sources,
)


class ClineCliHarness(BaseHarness):
    name = "cline-cli"

    async def install_cli(self, sb: Sandbox) -> None:
        await install_npm_package(
            sb,
            check_cmd="cline --version || cline version",
            registry_package="cline",
            version=execution_kwargs().get("version"),
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        await sb.exec(
            "mkdir -p /home/agent/.cline/data/settings /home/agent/.cline/skills "
            "/logs/agent && chown -R agent:agent /home/agent/.cline /logs/agent",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await sb.write_file(
            "/home/agent/.cline/data/globalState.json",
            json.dumps({"welcomeViewCompleted": True, "isNewUser": False}),
            user="agent",
        )
        mcp = _cline_mcp_servers(configured_mcp_servers())
        if mcp:
            await sb.write_file(
                "/home/agent/.cline/data/settings/cline_mcp_settings.json",
                json.dumps({"mcpServers": mcp}, ensure_ascii=False, indent=2),
                user="agent",
            )
        await upload_skill_sources(sb, "/home/agent/.cline/skills")

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        thinking = str(ctx.kwargs.get("thinking", ctx.kwargs.get("reasoning_effort", "")))
        thinking_flag = f"--thinking {shlex.quote(thinking)} " if thinking else ""
        timeout_flag = (
            f"-t {int(ctx.kwargs['cline_timeout_sec'])} " if ctx.kwargs.get("cline_timeout_sec") is not None else ""
        )
        extra = extra_arguments(ctx.kwargs)
        command = (
            "cline auth --provider openai-native "
            '--apikey "$OPENAI_API_KEY" '
            f"--modelid {shlex.quote(ctx.model_label)} "
            '--baseurl "$OPENAI_BASE_URL" --data-dir /home/agent/.cline && { '
            "cline --json --yolo --data-dir /home/agent/.cline "
            f"--provider openai-native --model {shlex.quote(ctx.model_label)} "
            f"{thinking_flag}{timeout_flag}" + (f"{extra} " if extra else "") + f"{shlex.quote('Task: ' + prompt)} "
            "2>&1 </dev/null | stdbuf -oL tee /logs/agent/cline.jsonl; "
            "status=${PIPESTATUS[0]}; "
            "latest=$(ls -1td /home/agent/.cline/data/sessions/*/ 2>/dev/null | head -n1); "
            'test -z "$latest" || cp -r "$latest" /logs/agent/cline-session; exit $status; }'
        )
        code = await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(
                {
                    "OPENAI_API_KEY": ctx.session_id,
                    "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
                    "CLINE_WRITE_PROMPT_ARTIFACTS": "1",
                    "CLINE_PROMPT_ARTIFACT_DIR": "/logs/agent",
                    "HOME": "/home/agent",
                },
                ctx.kwargs.get("env"),
            ),
            time_budget_sec=time_budget_sec,
        )
        await sb.exec(
            "python3 -c "
            + shlex.quote(
                "import json\nfrom pathlib import Path\np=Path('/logs/agent/cline.jsonl')\n"
                "events=[]\n"
                "for x in (p.read_text(errors='replace').splitlines() if p.is_file() else []):\n"
                "    if not x.strip().startswith('{'): continue\n"
                "    try: obj=json.loads(x)\n"
                "    except json.JSONDecodeError: continue\n"
                "    if isinstance(obj, dict): events.append(obj)\n"
                "texts=[e.get('text') or (e.get('event') or {}).get('text') for e in events "
                "if e.get('type') == 'run_result' or e.get('type') == 'agent_event']\n"
                "text=next((x for x in reversed(texts) if isinstance(x,str) and x.strip()),'')\n"
                "Path('/logs/agent/final.txt').write_text(text) if text else None"
            ),
            user="agent",
            check=False,
            timeout=30,
            idempotent=True,
        )
        return code


_CLINE_MCP_DIALECT = McpDialect(
    stdio_type_field="type",
    remote_type_field="type",
    http_type="streamableHttp",
    sse_type="sse",
    timeout_key="timeout",
    timeout_unit="sec",
    default_timeout_sec=120.0,
    include_disabled=True,
)


def _cline_mcp_servers(servers: dict[str, dict]) -> dict[str, dict]:
    return format_mcp_servers(servers, _CLINE_MCP_DIALECT)


__all__ = ["ClineCliHarness"]
