"""Guest OS paths and command rendering. The controller can run on Linux."""

from __future__ import annotations

import base64
import re
import shlex
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any


_PS_SINGLE_QUOTES = re.compile(r"['\u2018\u2019\u201a\u201b]")


def ps_quote(value: str) -> str:
    if "\x00" in value:
        raise ValueError("NUL in PowerShell argument")
    return "'" + _PS_SINGLE_QUOTES.sub(lambda match: match.group(0) * 2, value) + "'"


@dataclass(frozen=True)
class GuestPlatform:
    name: str = "linux"

    def __post_init__(self):
        if self.name not in {"linux", "windows"}:
            raise ValueError("sandbox.platform must be linux or windows")

    @property
    def windows(self):
        return self.name == "windows"

    @property
    def workdir(self):
        return r"C:\workspace" if self.windows else "/workspace"

    @property
    def logs(self):
        return r"C:\logs\agent" if self.windows else "/logs/agent"

    @property
    def home(self):
        return r"C:\Users\agent" if self.windows else "/home/agent"

    @property
    def temp(self):
        return r"C:\Windows\Temp" if self.windows else "/tmp"

    def path(self, value: str) -> str:
        path = PureWindowsPath(value) if self.windows else PurePosixPath(value)
        if not path.is_absolute() or ".." in path.parts or "\x00" in value:
            raise ValueError(f"unsafe absolute {self.name} path: {value!r}")
        if self.windows and (not re.fullmatch(r"[A-Za-z]:", path.drive) or ":" in str(path)[2:]):
            raise ValueError(f"unsupported Windows path: {value!r}")
        return str(path)

    def join(self, root: str, *parts: str) -> str:
        cls = PureWindowsPath if self.windows else PurePosixPath
        return self.path(str(cls(root).joinpath(*parts)))

    def mkdir(self, path: str) -> str:
        path = self.path(path)
        return (
            f"[void][IO.Directory]::CreateDirectory({ps_quote(path)})"
            if self.windows
            else f"mkdir -p -- {shlex.quote(path)}"
        )

    def remove(self, path: str) -> str:
        path = self.path(path)
        return (
            f"Remove-Item -LiteralPath {ps_quote(path)} -Force -Recurse -ErrorAction SilentlyContinue"
            if self.windows
            else f"rm -rf -- {shlex.quote(path)}"
        )

    def shell(self, command: str, env: dict[str, str] | None = None) -> str:
        if not self.windows:
            raise ValueError("PowerShell renderer requires windows")
        environment = "\n".join(
            f"[Environment]::SetEnvironmentVariable({ps_quote(k)}, {ps_quote(str(v))}, 'Process')"
            for k, v in (env or {}).items()
        )
        script = (
            "$ErrorActionPreference='Stop'; $global:LASTEXITCODE=0\n"
            + environment
            + "\ntry { & {\n"
            + command
            + "\n}; if (-not $?) { exit 1 }; exit $LASTEXITCODE } "
            "catch { [Console]::Error.WriteLine($_.Exception.ToString()); exit 1 }"
        )
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        return f"powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand {encoded}"


def platform_for(sandbox: Any) -> GuestPlatform:
    value = getattr(sandbox, "platform", None)
    if isinstance(value, GuestPlatform):
        return value
    return GuestPlatform(str(value or getattr(getattr(sandbox, "config", None), "platform", "linux")))
