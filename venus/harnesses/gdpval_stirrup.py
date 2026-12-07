"""GDPval-specific Stirrup harness; the generic Stirrup harness is unchanged."""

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
from .stirrup import _stirrup_mcp_servers

SYSTEM_PROMPT = "You are a helpful AI assistant."
_STIRRUP_CONFIG_DIR = "/tmp/venus-gdpval-stirrup-config"


class GdpvalStirrupHarness(BaseHarness):
    name = "gdpval-stirrup"

    async def install_cli(self, sb: Sandbox) -> None:
        # The GDPval-AA v2 image owns the Stirrup runtime. Discover its actual
        # interpreter instead of assuming a venv path or overlaying packages.
        discovery = r"""
set -u
cli="$(command -v stirrup 2>/dev/null || true)"
if test -n "$cli"; then
  shebang="$(head -n 1 "$cli" 2>/dev/null | sed -n 's/^#!//p')"
  set -- $shebang
  if test -n "${1:-}" && test -x "$1"; then
    printf '%s\n' "$1"
    exit 0
  fi
fi
for python in \
  /opt/aa-venv/bin/python3 /opt/venv/bin/python3 /opt/.venv/bin/python3 \
  /app/.venv/bin/python3 /workspace/.venv/bin/python3 \
  $(find /opt /app /usr/local /root /home -maxdepth 3 \
      \( -type f -o -type l \) -path '*/bin/python*' 2>/dev/null | sort -u)
do
  if test -x "$python" && "$python" -c 'import stirrup' >/dev/null 2>&1; then
    printf '%s\n' "$python"
    exit 0
  fi
done
# Some business images vendor the package in an application directory without
# exporting PYTHONPATH. Discover that layout without modifying the image.
for package in $(find /opt /app /workspace /usr/local /usr/lib /root /home /mnt -maxdepth 4 \
    -type f -path '*/stirrup/__init__.py' 2>/dev/null | sort -u)
do
  root="${package%/stirrup/__init__.py}"
  for python in /opt/aa-venv/bin/python3 /opt/venv/bin/python3 /usr/bin/python3 /usr/local/bin/python3; do
    if test -x "$python" && PYTHONPATH="$root" "$python" -c 'import stirrup' >/dev/null 2>&1; then
      printf '%s|%s\n' "$python" "$root"
      exit 0
    fi
  done
done
exit 42
"""
        probe, stdout, stderr = await sb.exec(
            f"timeout 45s bash -lc {shlex.quote(discovery)}",
            user="agent",
            check=False,
            timeout=60,
            idempotent=True,
        )
        if probe == 0 and stdout.strip():
            discovered = stdout.strip().splitlines()[-1]
            python, _, package_root = discovered.partition("|")
        else:
            wheelhouse_env = os.environ.get("VENUS_GDPVAL_WHEELHOUSE", "").strip()
            wheelhouse = Path(wheelhouse_env) if wheelhouse_env else None
            if wheelhouse is not None and wheelhouse.is_dir():
                await sb.upload_dir(wheelhouse, "/opt/gdpval-aa-v2-wheelhouse")
                await sb.exec(
                    "set -eu; python3 -m pip install --no-index "
                    "--find-links /opt/gdpval-aa-v2-wheelhouse "
                    "--target /opt/stirrup-site stirrup==0.2.0; "
                    "PYTHONPATH=/opt/stirrup-site python3 -c 'import stirrup'",
                    user="root",
                    check=True,
                    timeout=600,
                    idempotent=True,
                )
                python, package_root = "python3", "/opt/stirrup-site"
            else:
                await install_python_package(
                    sb,
                    venv="/opt/stirrup-venv",
                    package="stirrup[mcp]==0.2.0",
                    check_cmd="/opt/stirrup-venv/bin/python -c 'import stirrup'",
                    tag="install-stirrup",
                )
                python, package_root = "/opt/stirrup-venv/bin/python", ""
        # Runtime selection belongs to this sandbox, not the singleton harness.
        await sb.write_file(
            "/opt/gdpval-stirrup-python",
            "#!/bin/sh\n"
            + (f"export PYTHONPATH={shlex.quote(package_root)}\n" if package_root else "")
            + f'exec {shlex.quote(python)} "$@"\n',
            user="root",
        )
        await sb.upload_file(Path(__file__).with_name("gdpval_stirrup_runner.py"), "/opt/gdpval-stirrup-runner.py")

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        user = "user"
        await sb.exec(
            "getent group user >/dev/null || groupadd -o -g 1000 user; "
            "id user >/dev/null 2>&1 || useradd -o -u 1000 -g user -d /home/user -s /bin/bash user",
            user="root",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await sb.exec(
            f"mkdir -p {shlex.quote(ctx.workdir)} /tmp/gdpval-aa/submission /logs/agent/stirrup {_STIRRUP_CONFIG_DIR}/skills && "
            f"chown -R {user}:{user} {shlex.quote(ctx.workdir)} /tmp/gdpval-aa /logs/agent/stirrup {_STIRRUP_CONFIG_DIR}",
            check=True,
            timeout=30,
            idempotent=True,
        )
        await upload_skill_sources(sb, f"{_STIRRUP_CONFIG_DIR}/skills")
        await sb.write_file(
            f"{_STIRRUP_CONFIG_DIR}/mcp.json",
            json.dumps(_stirrup_mcp_servers(configured_mcp_servers())),
            user=user,
        )

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        user = "user"
        control_dir = await prepare_control_dir(sb, ctx.session_id, owner=user)
        prompt_path = f"{control_dir}/prompt.txt"
        system_prompt_path = f"{control_dir}/system-prompt.txt"
        await sb.write_file(prompt_path, prompt, user=user)
        system_prompt = str(ctx.kwargs.get("system_prompt") or SYSTEM_PROMPT)
        if not system_prompt.strip():
            raise ValueError("Stirrup system prompt must not be empty")
        await sb.write_file(system_prompt_path, system_prompt, user=user)
        roots = list(ctx.kwargs.get("submittable_roots") or [ctx.workdir, "/tmp"])
        feature_args = ""
        if bool(ctx.kwargs.get("enable_web", True)):
            feature_args += "--enable-web "
        if bool(ctx.kwargs.get("enable_vision", True)):
            feature_args += "--enable-vision "
        reasoning = ctx.kwargs.get("reasoning_effort")
        reasoning_arg = f"--reasoning-effort {shlex.quote(str(reasoning))} " if reasoning is not None else ""
        final_file = "/logs/agent/stirrup/final.json"
        command = (
            "set -o pipefail; bash /opt/gdpval-stirrup-python /opt/gdpval-stirrup-runner.py "
            f"--prompt-file {shlex.quote(prompt_path)} "
            f"--system-prompt-file {shlex.quote(system_prompt_path)} "
            "--submission-dir /tmp/gdpval-aa/submission "
            "--run-metadata-file /tmp/gdpval-aa/run.json "
            f"--submittable-roots {shlex.quote(json.dumps(roots))} "
            f"--model {shlex.quote(ctx.model_label)} "
            f"--workdir {shlex.quote(ctx.workdir)} "
            f"--agent-name {shlex.quote(str(ctx.kwargs.get('agent_name', 'gdpval-aa-solver')))} "
            f"--max-turns {int(ctx.kwargs.get('max_turns', 250))} "
            f"--shell-timeout {int(ctx.kwargs.get('shell_timeout', 600))} "
            f"--max-tokens {int(ctx.kwargs.get('max_tokens', 64000))} "
            f"--context-window-tokens {int(ctx.kwargs.get('context_window_tokens', 200000))} "
            f"--context-summarization-cutoff {float(ctx.kwargs.get('context_summarization_cutoff', 0.7))} "
            f"--max-history-images {int(ctx.kwargs.get('max_history_images', 0))} "
            f"--mcp-config {_STIRRUP_CONFIG_DIR}/mcp.json "
            f"--skills-dir {_STIRRUP_CONFIG_DIR}/skills "
            "--trace-file /logs/agent/stirrup/trace.json "
            f"--final-file {shlex.quote(final_file)} "
            + reasoning_arg
            + feature_args
            + extra_arguments(ctx.kwargs)
            + (" " if ctx.kwargs.get("extra_args") else "")
            + "2>&1 | stdbuf -oL tee /logs/agent/stirrup/stdout.txt"
        )
        launch_env = {
            "OPENAI_API_KEY": ctx.session_id,
            "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
            "HOME": ctx.workdir,
            "PWD": ctx.workdir,
        }
        exit_code = await run_agent(
            sb,
            workdir=ctx.workdir,
            start_cmd=command,
            env=harness_environment(
                {
                    **launch_env,
                    **({"BRAVE_API_KEY": os.environ["BRAVE_API_KEY"]} if os.environ.get("BRAVE_API_KEY") else {}),
                },
                ctx.kwargs.get("env"),
            ),
            time_budget_sec=time_budget_sec,
            user=user,
        )
        # Venus canonically collects /logs/agent. Preserve rLLM's in-sandbox
        # /tmp/gdpval-aa layout there without changing the runner contract.
        await sb.exec(
            "set -e; rm -rf /logs/agent/stirrup/submission; "
            "cp -a /tmp/gdpval-aa/submission /logs/agent/stirrup/submission; "
            "if test -f /tmp/gdpval-aa/run.json; then "
            "cp -a /tmp/gdpval-aa/run.json /logs/agent/stirrup/run.json; fi",
            user="root",
            check=True,
            timeout=120,
            idempotent=True,
        )
        return exit_code


__all__ = ["GdpvalStirrupHarness"]
