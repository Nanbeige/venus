"""Local subprocess Sandbox backend implementing the Venus Sandbox protocol.

WARNING: Not a security boundary.
``LocalSandbox`` runs commands directly as host subprocesses inside a temporary
workspace directory. It does **not** provide OS, filesystem, container, or network
isolation and must only be used for trusted local development and CI. Use ``e2b``
or an isolated container/VM sandbox provider for untrusted model-generated code.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import tarfile
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from venus.sandbox.protocol import ExecResult, FileContent, SandboxTerminatedError
from venus.sandbox.transfer import merge_extracted_dir, merge_upload_tree, safe_extract_tar, validate_upload_tree

_SAFE_HOST_ENV_KEYS = ("PATH", "HOME", "LANG", "LC_ALL", "TERM", "TMPDIR", "USER", "LOGNAME")


@dataclass(frozen=True)
class LocalSandboxConfig:
    """Configuration for :class:`LocalSandbox`."""

    root_dir: str | None = None
    timeout_sec: int = 120
    cleanup: bool = True
    environment: dict[str, str] = field(default_factory=dict)
    inherit_env_keys: tuple[str, ...] = _SAFE_HOST_ENV_KEYS


def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except PermissionError:
        if proc.returncode is None:
            proc.kill()


class LocalSandbox:
    """Unsandboxed local filesystem + subprocess adapter for :class:`venus.sandbox.Sandbox`."""

    emulates_root: bool = True

    def __init__(self, config: LocalSandboxConfig | None = None, *, sandbox_id: str | None = None) -> None:
        self.config = config or LocalSandboxConfig()
        self.sandbox_id = sandbox_id or f"local-{uuid.uuid4().hex[:12]}"
        self._root: Path | None = None
        self._owns_root: bool = False
        self._closed: bool = False
        self._active_procs: set[asyncio.subprocess.Process] = set()

    @property
    def root(self) -> Path:
        if self._root is None or self._closed:
            raise SandboxTerminatedError(f"LocalSandbox {self.sandbox_id} is not active")
        return self._root

    def _resolve_path(self, sandbox_path: str) -> Path:
        root = self.root.resolve()
        workspace = (root / "workspace").resolve()
        raw = Path(sandbox_path)
        if "\x00" in sandbox_path or ".." in raw.parts:
            raise ValueError(f"Unsafe sandbox path: {sandbox_path!r}")
        if raw.is_absolute():
            try:
                resolved = raw.resolve()
                if resolved.is_relative_to(root):
                    return resolved
            except OSError:
                pass
            rel = Path(*raw.parts[1:]) if len(raw.parts) > 1 else Path(".")
            target = (root / rel).resolve()
        else:
            # Relative paths resolve inside workspace/, matching exec()'s working directory.
            target = (workspace / raw).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Sandbox path escapes workspace root: {sandbox_path!r}")
        return target

    def _build_env(self, extra: dict[str, str] | None) -> dict[str, str]:
        proc_env = {k: os.environ[k] for k in self.config.inherit_env_keys if k in os.environ}
        proc_env.setdefault("PATH", os.defpath)
        proc_env.update({str(k): str(v) for k, v in self.config.environment.items()})
        proc_env["VENUS_SANDBOX_ROOT"] = str(self.root)
        if extra:
            proc_env.update({str(k): str(v) for k, v in extra.items()})
        return proc_env

    async def __aenter__(self) -> LocalSandbox:
        if self.config.root_dir:
            self._root = Path(self.config.root_dir).expanduser().resolve()
            self._root.mkdir(parents=True, exist_ok=True)
            self._owns_root = False
        else:
            self._root = Path(tempfile.mkdtemp(prefix=f"venus-{self.sandbox_id}-")).resolve()
            self._owns_root = True
        (self._root / "workspace").mkdir(parents=True, exist_ok=True)
        self._closed = False
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self._closed = True
        for proc in list(self._active_procs):
            _kill_process_group(proc)
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                pass
        self._active_procs.clear()
        if self._owns_root and self.config.cleanup and self._root is not None:
            shutil.rmtree(self._root, ignore_errors=True)
        self._root = None

    async def exec(
        self,
        cmd: str,
        *,
        user: str = "root",
        env: dict[str, str] | None = None,
        timeout: int = 120,
        check: bool = False,
        idempotent: bool = True,
    ) -> ExecResult:
        del user, idempotent
        cwd = self.root / "workspace"
        cwd.mkdir(parents=True, exist_ok=True)
        proc = await asyncio.create_subprocess_shell(
            cmd,
            cwd=str(cwd),
            env=self._build_env(env),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        self._active_procs.add(proc)
        effective_timeout = timeout if timeout > 0 else self.config.timeout_sec
        try:
            raw_out, raw_err = await asyncio.wait_for(proc.communicate(), timeout=effective_timeout)
        except TimeoutError as exc:
            _kill_process_group(proc)
            await proc.wait()
            raise TimeoutError(f"LocalSandbox command timed out after {effective_timeout}s") from exc
        except BaseException:
            _kill_process_group(proc)
            await proc.wait()
            raise
        finally:
            self._active_procs.discard(proc)
        code = int(proc.returncode or 0)
        stdout = raw_out.decode("utf-8", errors="replace")
        stderr = raw_err.decode("utf-8", errors="replace")
        if check and code != 0:
            raise RuntimeError(f"LocalSandbox exec failed (code={code}): {stderr or stdout}")
        return code, stdout, stderr

    async def write_file(self, sandbox_path: str, content: FileContent, *, user: str = "root") -> None:
        del user
        target = self._resolve_path(sandbox_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, Path):
            shutil.copyfile(content, target)
        elif isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(str(content), encoding="utf-8")

    async def upload_file(self, local_path: str | Path, remote_path: str, *, user: str = "root") -> None:
        await self.write_file(remote_path, Path(local_path), user=user)

    async def read_file(self, sandbox_path: str, *, user: str = "root") -> str:
        del user
        target = self._resolve_path(sandbox_path)
        if not target.is_file():
            return ""
        return target.read_text(encoding="utf-8", errors="replace")

    async def upload_dir(
        self,
        local_dir: str | Path,
        remote_dir: str,
        *,
        user: str = "root",
        preserve_existing: bool = True,
        max_bytes: int | None = None,
    ) -> None:
        del user
        source = Path(local_dir)
        validate_upload_tree(source, max_bytes=max_bytes)
        destination = self._resolve_path(remote_dir)
        if not preserve_existing and destination.exists():
            if destination == self.root.resolve():
                raise ValueError(f"refusing to remove sandbox root: {remote_dir!r}")
            shutil.rmtree(destination)
        merge_upload_tree(source, destination)

    async def download_dir(
        self,
        remote_dir: str,
        local_dir: str | Path,
        *,
        user: str = "root",
        max_extracted_bytes: int | None = None,
    ) -> Path:
        del user
        source = self._resolve_path(remote_dir)
        if not source.is_dir():
            raise FileNotFoundError(remote_dir)
        destination = Path(local_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="venus-local-download-", dir=destination.parent) as tmp:
            tmp_path = Path(tmp)
            archive = tmp_path / "bundle.tar.gz"
            with tarfile.open(archive, "w:gz") as bundle:
                for item in sorted(source.iterdir()):
                    bundle.add(item, arcname=item.name)
            extracted = tmp_path / "extracted"
            safe_extract_tar(archive, extracted, max_extracted_bytes=max_extracted_bytes)
            return merge_extracted_dir(extracted, destination)


__all__ = ["LocalSandbox", "LocalSandboxConfig"]
