"""Stirrup business Harness routed through the Responses adapter."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path

from venus.harness.base import BaseHarness, HarnessContext
from venus.sandbox.protocol import Sandbox

from .base_assets import (
    configured_mcp_servers,
    extra_arguments,
    harness_environment,
    install_python_package,
    prepare_control_dir,
    run_agent,
    upload_skill_sources,
)

_STIRRUP_CONFIG_DIR = "/home/agent/.stirrup"
_STIRRUP_PYTHON_WRAPPER = "/opt/venus-stirrup-python"
_STIRRUP_DISCOVERY = r"""
set -u
cli="$(command -v stirrup 2>/dev/null || true)"
if test -n "$cli"; then
  shebang="$(head -n 1 "$cli" 2>/dev/null | sed -n 's/^#!//p')"
  set -- $shebang
  if test -n "${1:-}" && test -x "$1" && "$1" -c 'import stirrup' >/dev/null 2>&1; then
    printf '%s\n' "$1"
    exit 0
  fi
fi
for python in python3.12 python3 /usr/bin/python3 /usr/local/bin/python3 \
  /opt/aa-venv/bin/python3 /opt/venv/bin/python3 /opt/.venv/bin/python3; do
  if command -v "$python" >/dev/null 2>&1 && "$python" -c 'import stirrup' >/dev/null 2>&1; then
    command -v "$python"
    exit 0
  fi
done
for package in $(find /opt /app /usr/local /usr/lib -maxdepth 4 -type f -path '*/stirrup/__init__.py' 2>/dev/null | sort -u); do
  root="${package%/stirrup/__init__.py}"
  for python in python3.12 python3 /usr/bin/python3 /usr/local/bin/python3; do
    if command -v "$python" >/dev/null 2>&1 && PYTHONPATH="$root" "$python" -c 'import stirrup' >/dev/null 2>&1; then
      printf '%s|%s\n' "$(command -v "$python")" "$root"
      exit 0
    fi
  done
done
exit 42
"""


async def discover_stirrup_runtime(sb: Sandbox) -> tuple[str, str] | None:
    """Return (python, package_root) when the image already has stirrup."""
    probe, stdout, _stderr = await sb.exec(
        f"timeout 45s bash -lc {shlex.quote(_STIRRUP_DISCOVERY)}",
        user="root",
        check=False,
        timeout=60,
        idempotent=True,
    )
    if probe != 0 or not stdout.strip():
        return None
    discovered = stdout.strip().splitlines()[-1]
    python, _, package_root = discovered.partition("|")
    return python, package_root


async def _write_stirrup_launcher(sb: Sandbox, python: str, package_root: str = "") -> None:
    body = "#!/bin/sh\n"
    if package_root:
        body += f"export PYTHONPATH={shlex.quote(package_root)}\n"
    body += f'exec {shlex.quote(python)} "$@"\n'
    await sb.write_file(_STIRRUP_PYTHON_WRAPPER, body, user="root")
    await sb.exec(
        f"chmod a+rx {shlex.quote(_STIRRUP_PYTHON_WRAPPER)}",
        user="root",
        check=False,
        timeout=30,
        idempotent=True,
    )


class StirrupHarness(BaseHarness):
    name = "stirrup"

    async def install_cli(self, sb: Sandbox) -> None:
        discovered = await discover_stirrup_runtime(sb)
        if discovered is not None:
            python, package_root = discovered
            await _write_stirrup_launcher(sb, python, package_root)
            await sb.upload_file(Path(__file__).with_name("stirrup_runner.py"), "/opt/stirrup-runner.py")
            return
        wheelhouse_env = os.environ.get("VENUS_STIRRUP_WHEELHOUSE", "").strip()
        if wheelhouse_env:
            wheelhouse = Path(wheelhouse_env)
            if wheelhouse.is_dir():
                await sb.upload_dir(wheelhouse, "/opt/stirrup-wheelhouse")
                await sb.exec(
                    "set -eu; python3 -m pip install --no-index --find-links /opt/stirrup-wheelhouse "
                    "--target /opt/stirrup-site stirrup==0.2.0; "
                    "PYTHONPATH=/opt/stirrup-site python3 -c 'import stirrup'",
                    user="root",
                    check=True,
                    timeout=600,
                    idempotent=True,
                )
                await _write_stirrup_launcher(sb, "python3", "/opt/stirrup-site")
                await sb.upload_file(Path(__file__).with_name("stirrup_runner.py"), "/opt/stirrup-runner.py")
                return
        await install_python_package(
            sb,
            venv="/opt/stirrup-venv",
            package="stirrup[mcp]",
            check_cmd="/opt/stirrup-venv/bin/python -c 'import stirrup'",
            tag="install-stirrup",
        )
        await _write_stirrup_launcher(sb, "/opt/stirrup-venv/bin/python")
        await sb.upload_file(Path(__file__).with_name("stirrup_runner.py"), "/opt/stirrup-runner.py")

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        await sb.exec(
            f"mkdir -p {shlex.quote(ctx.workdir)}/deliverables /logs/agent/stirrup "
            f"{_STIRRUP_CONFIG_DIR}/skills && "
            f"chown -R agent:agent {shlex.quote(ctx.workdir)} /logs/agent "
            f"{_STIRRUP_CONFIG_DIR}",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await upload_skill_sources(sb, f"{_STIRRUP_CONFIG_DIR}/skills")
        await sb.write_file(
            f"{_STIRRUP_CONFIG_DIR}/mcp.json",
            json.dumps(_stirrup_mcp_servers(configured_mcp_servers())),
            user="agent",
        )

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        control_dir = await prepare_control_dir(sb, ctx.session_id)
        prompt_path = f"{control_dir}/prompt.txt"
        await sb.write_file(prompt_path, prompt, user="agent")
        command = (
            f"bash {shlex.quote(_STIRRUP_PYTHON_WRAPPER)} /opt/stirrup-runner.py "
            f"--prompt-file {shlex.quote(prompt_path)} "
            f"--workdir {shlex.quote(ctx.workdir)} "
            f"--output-dir {shlex.quote(ctx.workdir + '/deliverables')} "
            "--trace-file /logs/agent/stirrup/trace.json "
            f"--final-file {shlex.quote(ctx.workdir + '/final.txt')} "
            f"--model {shlex.quote(ctx.model_label)} "
            f"--max-turns {int(ctx.kwargs.get('max_turns', 250))} "
            f"--max-tokens {int(ctx.kwargs.get('max_tokens', 65536))} "
            f"--context-window-tokens {int(ctx.kwargs.get('context_window_tokens', 200000))} "
            "--reasoning-effort "
            f"{shlex.quote(str(ctx.kwargs.get('reasoning_effort', 'high')))} "
            f"--mcp-config {_STIRRUP_CONFIG_DIR}/mcp.json "
            f"--skills-dir {_STIRRUP_CONFIG_DIR}/skills "
            + extra_arguments(ctx.kwargs)
            + (" " if ctx.kwargs.get("extra_args") else "")
            + "2>&1 | stdbuf -oL tee /logs/agent/stirrup.txt"
        )
        return await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(
                {
                    "OPENAI_API_KEY": ctx.session_id,
                    "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
                    "HOME": "/home/agent",
                },
                ctx.kwargs.get("env"),
            ),
            time_budget_sec=time_budget_sec,
            user="agent",
        )


def _stirrup_mcp_servers(servers: dict[str, dict]) -> list[dict]:
    result: list[dict] = []
    for name, server in servers.items():
        transport = str(server.get("transport") or "stdio")
        entry: dict = {"name": name, "transport": transport}
        if transport == "stdio":
            entry.update(
                command=server["command"],
                args=list(server.get("args") or []),
                env=dict(server.get("env") or {}),
            )
        else:
            entry.update(
                url=server["url"],
                headers=dict(server.get("headers") or {}),
                timeout_sec=float(server.get("timeout_sec") or 120),
            )
        result.append(entry)
    return result


__all__ = ["StirrupHarness", "_stirrup_mcp_servers", "discover_stirrup_runtime"]
