"""Zero-torch base harness contract compatible with ``slime.agent.harness.common.BaseHarness``."""

from __future__ import annotations

import inspect
import re
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from venus.sandbox.platform import platform_for, ps_quote
from venus.sandbox.protocol import EXIT_TIME_BUDGET_EXCEEDED, Sandbox

_ENV_KEY_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")


@dataclass(frozen=True)
class HarnessContext:
    """Per-session execution context passed to ``BaseHarness`` lifecycle hooks."""

    workdir: str
    session_id: str
    adapter_url: str
    model: str = ""
    model_label: str = "slime-actor"
    api_key: str = ""
    extra_env: dict[str, str] = field(default_factory=dict)
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.model and self.model_label == "slime-actor":
            object.__setattr__(self, "model_label", self.model)
        elif not self.model and self.model_label:
            object.__setattr__(self, "model", self.model_label)


def _validate_env(env: Mapping[str, str] | None) -> dict[str, str]:
    validated: dict[str, str] = {}
    for key, value in (env or {}).items():
        if not isinstance(key, str) or not _ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"Invalid environment variable name: {key!r}")
        validated[key] = str(value)
    return validated


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name for param in sig.parameters.values())


async def _exec_compat(
    sb: Sandbox,
    cmd: str,
    *,
    timeout: int,
    user: str,
    env: dict[str, str] | None = None,
    idempotent: bool = True,
) -> tuple[int, str, str]:
    kwargs: dict[str, Any] = {"timeout": timeout, "user": user}
    if env is not None and _accepts_kwarg(sb.exec, "env"):
        kwargs["env"] = env
    if _accepts_kwarg(sb.exec, "idempotent"):
        kwargs["idempotent"] = idempotent
    return await sb.exec(cmd, **kwargs)


async def install_npm_cli(sb: Sandbox, package: str, *, binary: str | None = None) -> None:
    """Idempotently install an npm CLI package inside ``sb``."""
    check = binary or package.split("/")[-1].split("@")[0]
    cmd = f"command -v {shlex.quote(check)} >/dev/null 2>&1 || npm install -g {shlex.quote(package)}"
    code, _, stderr = await sb.exec(cmd, timeout=300, user="root")
    if code != 0:
        raise RuntimeError(f"failed to install npm package {package!r}: {stderr}")


async def run_agent(
    sb: Sandbox,
    command: str | None = None,
    *,
    workdir: str,
    start_cmd: str | None = None,
    env: Mapping[str, str] | None = None,
    time_budget_sec: int = 300,
    runtime_dir: str | None = None,
    user: str = "agent",
) -> int:
    """Run an agent CLI command inside ``sb`` under ``workdir``."""
    effective_cmd = start_cmd if start_cmd is not None else command
    if not isinstance(effective_cmd, str) or not effective_cmd.strip():
        raise ValueError("run_agent requires a non-empty command or start_cmd")
    validated_env = _validate_env(env)
    platform = platform_for(sb)

    if platform.windows:
        if runtime_dir:
            await _exec_compat(sb, platform.mkdir(runtime_dir), timeout=30, user=user, idempotent=True)
        ps_script = f"Set-Location -LiteralPath {ps_quote(platform.path(workdir))}\n{effective_cmd}"
        rendered = platform.shell(ps_script, env=validated_env)
        try:
            code, _, _ = await _exec_compat(sb, rendered, timeout=time_budget_sec, user=user, idempotent=False)
        except TimeoutError:
            return EXIT_TIME_BUDGET_EXCEEDED
        return int(code)

    local_root = getattr(sb, "_root", None)
    resolved_workdir = (
        str(local_root / "workspace")
        if isinstance(local_root, Path) and workdir == "/workspace" and not Path("/workspace").exists()
        else workdir
    )
    if runtime_dir:
        await _exec_compat(sb, f"mkdir -p -- {shlex.quote(runtime_dir)}", timeout=30, user=user, idempotent=True)
    exports = [f"export {key}={shlex.quote(value)}" for key, value in validated_env.items()]
    script = "\n".join([*exports, f"cd {shlex.quote(resolved_workdir)} || exit $?", effective_cmd])
    full_cmd = f"bash -lc {shlex.quote(script)}"
    try:
        code, _, _ = await _exec_compat(
            sb,
            full_cmd,
            timeout=time_budget_sec,
            user=user,
            env=validated_env or None,
            idempotent=False,
        )
    except TimeoutError:
        return EXIT_TIME_BUDGET_EXCEEDED
    return int(code)


class BaseHarness:
    """Base class for all sandboxed coding/agent harnesses in ``venus.harnesses``."""

    name: str = ""
    protocol: str = "openai"

    async def install_cli(self, sb: Sandbox) -> None:
        return None

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        return None

    async def launch_and_wait(
        self,
        sb: Sandbox,
        ctx: HarnessContext,
        prompt: str,
        time_budget_sec: int,
    ) -> int:
        raise NotImplementedError

    async def run(
        self,
        sb: Sandbox,
        *,
        workdir: str,
        session_id: str,
        adapter_url: str,
        time_budget_sec: int,
        prompt: str,
        model: str = "",
        model_label: str = "slime-actor",
        api_key: str = "",
        extra_env: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> int:
        ctx = HarnessContext(
            workdir=workdir,
            session_id=session_id,
            adapter_url=adapter_url,
            model=model,
            model_label=model_label,
            api_key=api_key,
            extra_env=dict(extra_env or {}),
            kwargs=dict(kwargs),
        )
        await self.install_cli(sb)
        await self.write_config(sb, ctx)
        return await self.launch_and_wait(sb, ctx, prompt, time_budget_sec)


__all__ = ["BaseHarness", "HarnessContext", "install_npm_cli", "run_agent"]
