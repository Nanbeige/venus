"""Lightweight structural Sandbox protocol with zero torch/megatron/ray/slime dependencies.

Structurally compatible with ``slime.agent.sandbox.Sandbox`` so sandbox backends
and harness runners can be tested and deployed without importing GPU training stacks.
"""

from __future__ import annotations

import asyncio
import inspect
import re
import shlex
import time
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, runtime_checkable

ExecResult = tuple[int, str, str]
FileContent = str | bytes | Path

EXIT_TIME_BUDGET_EXCEEDED = 124
_ENV_KEY_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
_TAG_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


class SandboxTerminatedError(RuntimeError):
    """Raised when an operation targets a sandbox that was terminated or destroyed."""


@runtime_checkable
class Sandbox(Protocol):
    """Structural interface satisfied by TCloudSandbox, LocalSandbox, and Slime E2BSandbox."""

    sandbox_id: str

    async def __aenter__(self) -> Sandbox: ...
    async def __aexit__(self, exc_type, exc, tb) -> None: ...
    async def exec(self, command: str, *, timeout: int = 300, user: str | None = None) -> ExecResult: ...
    async def write_file(self, path: str, content: FileContent, *, user: str | None = None) -> None: ...
    async def upload_file(self, local_path: str | Path, remote_path: str, *, user: str = "root") -> None: ...
    async def read_file(self, path: str) -> str: ...


async def ensure_agent_user(sb: Sandbox, user: str = "agent", *, home: str | None = None) -> None:
    """Idempotently ensure non-root ``user`` exists inside ``sb``."""
    target_home = home or f"/home/{user}"
    cmd = (
        f"id -u {shlex.quote(user)} >/dev/null 2>&1 || "
        f"useradd -m -d {shlex.quote(target_home)} -s /bin/bash {shlex.quote(user)}"
    )
    code, _, stderr = await sb.exec(cmd, timeout=60, user="root")
    if code != 0:
        raise RuntimeError(f"failed to ensure sandbox user {user!r}: {stderr}")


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
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name:
            return True
    return False


async def _sb_exec(
    sb: Sandbox,
    command: str,
    *,
    user: str,
    timeout: int,
    env: dict[str, str] | None = None,
    check: bool = False,
    idempotent: bool = True,
) -> ExecResult:
    kwargs: dict[str, Any] = {"timeout": timeout, "user": user}
    if env is not None and _accepts_kwarg(sb.exec, "env"):
        kwargs["env"] = env
    if _accepts_kwarg(sb.exec, "check"):
        kwargs["check"] = check
    if _accepts_kwarg(sb.exec, "idempotent"):
        kwargs["idempotent"] = idempotent
    code, stdout, stderr = await sb.exec(command, **kwargs)
    if check and not kwargs.get("check") and code != 0:
        raise RuntimeError(f"sandbox exec failed (exit={code}): {stderr or stdout}")
    return code, stdout, stderr


async def _sb_read_file(sb: Sandbox, path: str, *, user: str) -> str:
    if _accepts_kwarg(sb.read_file, "user"):
        return await sb.read_file(path, user=user)  # type: ignore[call-arg]
    return await sb.read_file(path)


def _exec_paths(sb: Sandbox, tag: str, out_file: str | None) -> tuple[str, str, str, str]:
    safe_tag = _TAG_SAFE_RE.sub("-", str(tag or "exec")).strip(".-") or "exec"
    local_root = getattr(sb, "_root", None)
    base_dir = str(local_root / "tmp") if isinstance(local_root, Path) else "/tmp"
    resolved_out = out_file or f"{base_dir}/.{safe_tag}.out"
    return (
        resolved_out,
        f"{base_dir}/.{safe_tag}.done",
        f"{base_dir}/.{safe_tag}.sh",
        f"{base_dir}/.{safe_tag}.spawned",
    )


def _resolve_workdir(sb: Sandbox, workdir: str | None) -> str | None:
    if not workdir:
        return None
    local_root = getattr(sb, "_root", None)
    if isinstance(local_root, Path) and workdir == "/workspace" and not Path("/workspace").exists():
        return str(local_root / "workspace")
    return workdir


def _build_launcher(
    cmd: str,
    *,
    done_file: str,
    user: str,
    env: Mapping[str, str],
    workdir: str | None,
    is_local: bool,
) -> str:
    done_tmp = f"{done_file}.tmp"
    lines = [
        "#!/bin/bash",
        "__venus_write_done() {",
        "  __venus_rc=$?",
        f"  printf '%s\\n' \"$__venus_rc\" > {shlex.quote(done_tmp)} && mv -f {shlex.quote(done_tmp)} {shlex.quote(done_file)}",
        "}",
        "trap __venus_write_done EXIT",
    ]
    if workdir and not is_local and "HOME" not in env:
        default_home = "/root" if user == "root" else f"/home/{user}"
        lines.append(f"export HOME={shlex.quote(default_home)}")
    for key, value in env.items():
        lines.append(f"export {key}={shlex.quote(value)}")
    if workdir:
        lines.append(f"cd {shlex.quote(workdir)} || exit $?")
    lines.extend(["(", cmd, ")"])
    return "\n".join(lines) + "\n"


async def _await_done_marker(
    sb: Sandbox,
    done_file: str,
    *,
    user: str,
    time_budget_sec: int,
    poll_interval_sec: float = 5.0,
) -> int:
    deadline = time.monotonic() + max(0.0, float(time_budget_sec))
    interval = min(0.1, max(0.01, float(poll_interval_sec)))
    max_interval = max(0.01, float(poll_interval_sec))
    while True:
        try:
            out = await _sb_read_file(sb, done_file, user=user)
        except FileNotFoundError:
            out = ""
        text = (out or "").strip()
        if text:
            try:
                return int(text)
            except ValueError:
                pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return EXIT_TIME_BUDGET_EXCEEDED
        await asyncio.sleep(min(interval, remaining))
        interval = min(max_interval, interval * 2.0)


async def exec_and_wait(
    sb: Sandbox,
    command: str | None = None,
    *,
    cmd: str | None = None,
    time_budget_sec: int | None = None,
    timeout: int | None = None,
    tag: str = "exec",
    user: str = "root",
    env: Mapping[str, str] | None = None,
    workdir: str | None = None,
    out_file: str | None = None,
    want_output: bool = False,
    poll_interval_sec: float = 5.0,
) -> tuple[int, str]:
    """Run ``cmd`` detached via ``setsid`` and poll its done marker, returning ``(exit_code, output)``."""
    effective_cmd = cmd if cmd is not None else command
    if not isinstance(effective_cmd, str) or not effective_cmd.strip():
        raise ValueError("exec_and_wait requires a non-empty cmd")
    budget = time_budget_sec if time_budget_sec is not None else (timeout if timeout is not None else 600)
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or budget <= 0:
        raise ValueError(f"exec_and_wait time_budget_sec must be positive, got {budget!r}")
    validated_env = _validate_env(env)
    resolved_user = user or "root"
    resolved_out, done_file, launcher, lock_dir = _exec_paths(sb, tag, out_file)
    resolved_workdir = _resolve_workdir(sb, workdir)
    launcher_body = _build_launcher(
        effective_cmd,
        done_file=done_file,
        user=resolved_user,
        env=validated_env,
        workdir=resolved_workdir,
        is_local=isinstance(getattr(sb, "_root", None), Path),
    )
    await sb.write_file(launcher, launcher_body, user=resolved_user)

    out_parent = str(PurePosixPath(resolved_out).parent)
    done_parent = str(PurePosixPath(done_file).parent)
    prep_cmd = (
        f"mkdir -p -- {shlex.quote(out_parent)} {shlex.quote(done_parent)} && "
        f"rm -rf -- {shlex.quote(lock_dir)} && "
        f"rm -f -- {shlex.quote(resolved_out)} {shlex.quote(done_file)} {shlex.quote(done_file + '.tmp')}"
    )
    await _sb_exec(sb, prep_cmd, user=resolved_user, timeout=30, check=True, idempotent=True)

    spawn_cmd = (
        f"chmod +x -- {shlex.quote(launcher)} || exit $?; "
        f"mkdir -- {shlex.quote(lock_dir)} 2>/dev/null || exit 0; "
        f"setsid bash {shlex.quote(launcher)} < /dev/null > {shlex.quote(resolved_out)} 2>&1 &"
    )
    await _sb_exec(
        sb, spawn_cmd, user=resolved_user, env=validated_env or None, timeout=30, check=True, idempotent=True
    )

    exit_code = await _await_done_marker(
        sb,
        done_file,
        user=resolved_user,
        time_budget_sec=int(budget),
        poll_interval_sec=poll_interval_sec,
    )
    if exit_code == 0 and not want_output:
        return exit_code, ""
    if want_output:
        return exit_code, await _sb_read_file(sb, resolved_out, user=resolved_user)
    _, tail, _ = await _sb_exec(
        sb,
        f"tail -c 512 -- {shlex.quote(resolved_out)} 2>/dev/null || true",
        user=resolved_user,
        timeout=15,
        check=False,
        idempotent=True,
    )
    return exit_code, tail or ""


__all__ = [
    "EXIT_TIME_BUDGET_EXCEEDED",
    "ExecResult",
    "FileContent",
    "Sandbox",
    "SandboxTerminatedError",
    "ensure_agent_user",
    "exec_and_wait",
]
