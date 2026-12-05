"""Config-selected hooks around one production Harness lifecycle."""

from __future__ import annotations

import asyncio
import copy
import importlib
import inspect
import shlex
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from venus.config.hook_config import HookSpec
from venus.harness.task_codec import BusinessTask


@dataclass(frozen=True)
class HarnessHookContext:
    phase: str
    task: BusinessTask
    harness: str
    session_id: str
    adapter_url: str
    session_artifact_root: Path
    infra_events: list[dict[str, Any]]
    sandbox: Any | None = None
    sandbox_id: str | None = None
    exit_code: int | None = None
    error: BaseException | None = None

    def for_phase(self, phase: str, **changes: Any) -> HarnessHookContext:
        return replace(self, phase=phase, **changes)


class HarnessHookDispatcher:
    def __init__(self, hooks: Mapping[str, HookSpec]) -> None:
        self._hooks = {phase: (_resolve(spec, phase), spec) for phase, spec in hooks.items()}

    async def run(self, phase: str, context: HarnessHookContext) -> None:
        resolved = self._hooks.get(phase)
        if resolved is None:
            return
        function, spec = resolved
        current = context.for_phase(phase)
        started = time.time()
        monotonic = time.monotonic()
        try:
            result = await function(current, **copy.deepcopy(dict(spec.kwargs)))
            if result is not None:
                raise TypeError(f"Harness lifecycle hook {phase} must return None")
        except BaseException as exc:
            current.infra_events.append(_event(phase, spec, current, started, monotonic, exc))
            raise
        current.infra_events.append(_event(phase, spec, current, started, monotonic, None))


async def default_prepare_workspace(context: HarnessHookContext) -> None:
    """Create the configured workspace while the selected sandbox is live."""

    if context.sandbox is None:
        raise RuntimeError("prepare_workspace hook requires a live sandbox")
    workdir = str(context.task.session.get("workdir") or "/workspace")
    from venus.sandbox.platform import platform_for

    if platform_for(context.sandbox).windows and workdir == "/workspace":
        workdir = platform_for(context.sandbox).workdir
    await context.sandbox.exec(
        platform_for(context.sandbox).mkdir(workdir),
        timeout=30,
        check=True,
        idempotent=True,
    )


async def install_shared_node_runtime(context: HarnessHookContext, runtime_path: str, expected_version: str) -> None:
    """Expose the read-only office Node runtime in the sandbox PATH."""
    if context.sandbox is None:
        raise RuntimeError("shared Node runtime installation requires a live sandbox")
    runtime = str(runtime_path).strip().rstrip("/")
    expected = str(expected_version).strip()
    command = (
        "set -eu\n"
        f"runtime={shlex.quote(runtime)}\nexpected={shlex.quote(expected)}\n"
        'test -r "$runtime/.ready"\n'
        'test "$(cat "$runtime/.ready")" = "$expected"\n'
        "mkdir -p /usr/local/bin\n"
        "for name in node npm npx corepack serper-mcp; do "
        'test -e "$runtime/bin/$name" || test -L "$runtime/bin/$name"; '
        'ln -sfn "$runtime/bin/$name" "/usr/local/bin/$name"; done\n'
        'test "$(node --version)" = "$expected"\n'
        "npm --version\n"
        "npx --version\n"
        "test -x /usr/local/bin/serper-mcp\n"
    )
    await context.sandbox.exec(
        f"bash -lc {shlex.quote(command)}",
        user="root",
        check=True,
        timeout=120,
        idempotent=True,
    )


def _resolve(spec: HookSpec, phase: str) -> Any:
    module, _, attribute = spec.path.rpartition(".")
    try:
        function = getattr(importlib.import_module(module), attribute)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"cannot load Harness hook {phase} from {spec.path!r}") from exc
    if not inspect.iscoroutinefunction(function):
        raise TypeError(f"Harness hook {spec.path!r} must be async")
    try:
        inspect.signature(function).bind(object(), **dict(spec.kwargs))
    except TypeError as exc:
        raise TypeError(f"Harness hook {spec.path!r} does not accept its configured kwargs") from exc
    return function


def _event(
    phase: str,
    spec: HookSpec,
    context: HarnessHookContext,
    started: float,
    monotonic: float,
    error: BaseException | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "kind": "harness_hook",
        "phase": phase,
        "path": spec.path,
        "status": "cancelled" if isinstance(error, asyncio.CancelledError) else "failed" if error else "succeeded",
        "started_at": started,
        "ended_at": time.time(),
        "duration_sec": time.monotonic() - monotonic,
        "sandbox_id": context.sandbox_id or "",
    }
    if error is not None:
        row.update(error_type=type(error).__name__, error=str(error)[:8192])
    return row


__all__ = [
    "HarnessHookContext",
    "HarnessHookDispatcher",
    "default_prepare_workspace",
    "install_shared_node_runtime",
]
