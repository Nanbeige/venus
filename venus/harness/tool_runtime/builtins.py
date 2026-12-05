"""Trusted built-in native tool registrations."""

from __future__ import annotations

import asyncio
import os
import signal
from collections.abc import Mapping
from typing import Any

from .contracts import ToolIdempotency, ToolImplementationResult, ToolPolicy
from .native import NativeToolContext, NativeToolDefinition, NativeToolRegistry

_MAX_CAPTURE_BYTES = 256 * 1024


async def _read_bounded_tail(stream: asyncio.StreamReader | None, limit: int = _MAX_CAPTURE_BYTES) -> bytes:
    if stream is None:
        return b""
    buf = bytearray()
    while True:
        chunk = await stream.read(16384)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > limit * 2:
            del buf[:-limit]
    return bytes(buf[-limit:])


def _kill_process_group(process: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except PermissionError:
        if process.returncode is None:
            process.kill()


async def execute_bash(context: NativeToolContext, arguments: Mapping[str, Any]) -> ToolImplementationResult:
    raw = arguments.get("command")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("execute_bash requires a non-empty string command")
    if not context.workdir:
        raise ValueError("execute_bash requires a workdir")
    process = await asyncio.create_subprocess_exec(
        "bash",
        "-lc",
        raw,
        cwd=context.workdir,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        output = await _read_bounded_tail(process.stdout)
        await process.wait()
    except BaseException:
        _kill_process_group(process)
        await process.wait()
        raise
    stdout = output.decode(errors="replace")[-100_000:]
    rendered = stdout + f"\n[exit_code={process.returncode}]"
    return ToolImplementationResult(
        output=rendered,
        exit_code=process.returncode,
        stdout=stdout,
    )


def create_builtin_native_registry() -> NativeToolRegistry:
    registry = NativeToolRegistry()
    registry.register(
        NativeToolDefinition(
            name="execute_bash",
            description="Execute a bash command in the task workspace.",
            input_schema={
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
                "additionalProperties": False,
            },
            handler=execute_bash,
            policy=ToolPolicy(idempotency=ToolIdempotency.WORKSPACE_MUTATION),
        )
    )
    registry.freeze()
    return registry


__all__ = ["create_builtin_native_registry", "execute_bash"]
