"""Install the tracked tool runtime into a task Sandbox."""

from __future__ import annotations

from pathlib import Path
from typing import Any

RUNTIME_ROOT = "/opt/venus-tool-runtime"
_RUNTIME_FILES = (
    "__init__.py",
    "builtins.py",
    "contracts.py",
    "events.py",
    "executor.py",
    "native.py",
)


async def install_tool_runtime(sb: Any) -> None:
    source = Path(__file__).resolve().parent
    await sb.exec(
        f"mkdir -p {RUNTIME_ROOT}/venus/harness/tool_runtime",
        user="root",
        check=True,
        timeout=30,
        idempotent=True,
    )
    await sb.write_file(f"{RUNTIME_ROOT}/venus/__init__.py", "", user="root")
    await sb.write_file(f"{RUNTIME_ROOT}/venus/harness/__init__.py", "", user="root")
    for name in _RUNTIME_FILES:
        path = source / name
        await sb.write_file(
            f"{RUNTIME_ROOT}/venus/harness/tool_runtime/{path.name}",
            path.read_text(encoding="utf-8"),
            user="root",
        )
    await sb.exec(
        f"chmod -R a+rX {RUNTIME_ROOT}/venus && cd {RUNTIME_ROOT} && python3 -m compileall -q venus && "
        f"PYTHONPATH={RUNTIME_ROOT} python3 -c 'import venus.harness.tool_runtime'",
        user="root",
        check=True,
        timeout=120,
        idempotent=True,
    )


__all__ = [
    "RUNTIME_ROOT",
    "install_tool_runtime",
]
