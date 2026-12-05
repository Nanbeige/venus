"""TCloud Sandbox backend implementing the slime.agent.sandbox.Sandbox protocol.

Key reliability invariants:
- Non-idempotent ``create`` is sent at most once; on transient transport errors,
  creation reconciles by sandbox name via ``GET /get/`` rather than creating duplicates.
- Non-idempotent ``exec(..., idempotent=False)`` raises ``TCloudUnknownOutcomeError``
  on transient errors instead of re-executing side effects.
- Idempotent reads, polls, uploads, downloads, and destroys retry with exponential backoff.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import shlex
import tarfile
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import httpx

from venus.sandbox.network_policy import compile_tcloud_network_policy
from venus.sandbox.pool import SandboxPool
from venus.sandbox.protocol import ExecResult, FileContent, SandboxTerminatedError
from venus.sandbox.transfer import merge_extracted_dir, safe_extract_tar, validate_upload_tree

_T = TypeVar("_T")
_CLEANUP_TASKS: set[asyncio.Task[None]] = set()
_DISPLAY_NAME_LIMIT = 80
_DESCRIPTION_LIMIT = 500
_DEFAULT_NAME_PREFIX = "sandbox"
UNDELIVERED_RESEND_SEC = 240.0

logger = logging.getLogger(__name__)

_SUCCESS_CODES = {None, 0, 200, "0", "200", "ok", "success"}
_TRANSIENT_HTTP = {408, 425, 429, 500, 502, 503, 504}
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TERMINAL_STATES = {"failed", "error", "destroyed", "terminated"}


class TCloudError(RuntimeError):
    """Base error carrying raw TCloud HTTP status and provider error code."""

    def __init__(
        self,
        operation: str,
        message: str,
        *,
        status_code: int | None = None,
        provider_code: str | int | None = None,
    ) -> None:
        self.operation = operation
        self.status_code = status_code
        self.provider_code = provider_code
        self.provider_message = message
        parts = []
        if status_code is not None:
            parts.append(f"http={status_code}")
        if provider_code is not None:
            parts.append(f"code={provider_code}")
        suffix = f" ({', '.join(parts)})" if parts else ""
        super().__init__(f"TCloud {operation} failed{suffix}: {message}")


class TCloudAPIError(TCloudError):
    """Permanent TCloud API rejection."""


class TCloudNotFoundError(TCloudAPIError):
    """Target sandbox or file does not exist."""


class TCloudTransientError(TCloudError):
    """Retryable transport, timeout, rate-limit, or 5xx error."""


class TCloudUnknownOutcomeError(TCloudError):
    """Side-effecting RPC failed mid-flight; server outcome cannot be confirmed."""


def _format_display_text(value: str, *, limit: int, fallback: str) -> str:
    normalized = " ".join(str(value).split()) or " ".join(str(fallback).split())
    encoded = normalized.encode("utf-8")
    if len(encoded) <= limit:
        return normalized
    return encoded[:limit].decode("utf-8", errors="ignore").rstrip()


def _format_display_name(value: str, *, fallback: str) -> str:
    """Fit ``nameZh`` within 80 UTF-8 bytes while preserving the tail of ``<label> · <object>``."""
    normalized = " ".join(str(value).split()) or " ".join(str(fallback).split())
    if len(normalized.encode("utf-8")) <= _DISPLAY_NAME_LIMIT:
        return normalized
    label, separator, subject = normalized.partition(" · ")
    budget = _DISPLAY_NAME_LIMIT - len((label + separator + "...").encode("utf-8"))
    if separator and budget > 0:
        tail = subject.encode("utf-8")[-budget:].decode("utf-8", errors="ignore").lstrip()
        if tail:
            return label + separator + "..." + tail
    return _format_display_text(normalized, limit=_DISPLAY_NAME_LIMIT, fallback=fallback)


def _undelivered(exc: BaseException) -> bool:
    """True when a transient gateway reply proves the request never reached the sandbox agent."""
    if not isinstance(exc, TCloudTransientError):
        return False
    if isinstance(exc.__cause__, (httpx.ConnectError, httpx.ConnectTimeout)):
        return True
    message = str(exc.provider_message).lower()
    return (
        "podip\u4e3a\u7a7a" in message  # upstream TCloud error string for missing pod IP
        or ("sandbox: [" in message and "] not found" in message)
        or ("dial tcp" in message and "connect: connection refused" in message)
        or message.startswith(("connecterror:", "connecttimeout:"))
    )


def new_sandbox_name(prefix: str = "") -> str:
    clean = "".join(ch if ch.isalnum() or ch == "-" else "-" for ch in prefix.strip().lower()).strip("-")
    head = clean[:32] if clean else _DEFAULT_NAME_PREFIX
    return f"{head}-{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True)
class TCloudSandboxConfig:
    image: str
    timeout_sec: int = 1800
    ready_timeout_sec: int = 300
    rpc_retries: int = 5
    max_artifact_bytes: int = 512 * 1024 * 1024
    resources: Mapping[str, Any] = field(default_factory=dict)
    labels: Mapping[str, str] = field(default_factory=dict)
    environment: Mapping[str, str] = field(default_factory=dict)
    display_name: str = ""
    description: str = ""
    name_prefix: str = ""
    network_policy: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.image or not self.image.strip():
            raise ValueError("TCloudSandboxConfig.image must be non-empty")
        if min(self.timeout_sec, self.ready_timeout_sec, self.rpc_retries, self.max_artifact_bytes) < 1:
            raise ValueError("TCloudSandboxConfig limits must be positive")
        if self.network_policy is not None:
            compile_tcloud_network_policy(self.network_policy)


def _emit_insight_sandbox_event(event: str, sandbox_id: str, **detail: Any) -> None:
    """Optional zero-overhead hook into venus_insight when already active in-process."""
    from venus._insight import emit_runtime_event

    emit_runtime_event("sandbox", f"tcloud_{event}", resource_id=sandbox_id, detail=detail or None)


class TCloudSandbox:
    """Async TCloud Sandbox client satisfying ``slime.agent.sandbox.Sandbox``."""

    prefix = "/api/external/tcloud-sandbox-platform/v1/sandbox"

    def __init__(
        self,
        *,
        base_url: str,
        api_token: str,
        owner_list: list[str],
        config: TCloudSandboxConfig,
        pool: SandboxPool | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        _clock: Callable[[], float] = time.monotonic,
        _sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        _random: Callable[[], float] = random.random,
        event_sink: Callable[[str, str, Mapping[str, Any]], None] | None = None,
    ) -> None:
        if not base_url or not api_token or not owner_list:
            raise ValueError("TCloud base_url, api_token, and non-empty owner_list are required")
        self.config = config
        self.owner_list = list(owner_list)
        self.sandbox_id = ""
        self._base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_token}"}
        self._pool = pool
        self._pool_acquired = False
        self._transport = transport
        self._clock = _clock
        self._sleep = _sleep
        self._random = _random
        self._event_sink = event_sink
        self._entered = False
        self._destroyed = False
        self._client = self._new_client()

    def _new_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._base_url,
            headers=self._headers,
            timeout=120.0,
            transport=self._transport,
            trust_env=False,
        )

    @classmethod
    def from_env(
        cls,
        *,
        image: str | None = None,
        timeout_sec: int | None = None,
        network_policy: Mapping[str, Any] | None = None,
        pool: SandboxPool | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        **extra_config: Any,
    ) -> TCloudSandbox:
        """Build a TCloudSandbox from standard ``TCLOUD_SANDBOX_*`` environment variables."""
        base_url = os.environ.get("TCLOUD_SANDBOX_BASE_URL", "").strip()
        api_token = os.environ.get("TCLOUD_SANDBOX_API_TOKEN", "").strip()
        owners = [x.strip() for x in os.environ.get("TCLOUD_SANDBOX_OWNER_LIST", "").split(",") if x.strip()]
        img = (image or os.environ.get("SLIME_SANDBOX_IMAGE") or os.environ.get("TCLOUD_SANDBOX_IMAGE") or "").strip()
        t_sec = timeout_sec if timeout_sec is not None else int(os.environ.get("SLIME_SANDBOX_TIMEOUT_SEC", "1800"))
        if "ready_timeout_sec" not in extra_config and os.environ.get("SLIME_SANDBOX_READY_TIMEOUT_SEC"):
            extra_config["ready_timeout_sec"] = int(os.environ["SLIME_SANDBOX_READY_TIMEOUT_SEC"])
        if "labels" not in extra_config and os.environ.get("TCLOUD_SANDBOX_LABELS_JSON"):
            extra_config["labels"] = json.loads(os.environ["TCLOUD_SANDBOX_LABELS_JSON"])
        if "resources" not in extra_config and os.environ.get("TCLOUD_SANDBOX_RESOURCES_JSON"):
            extra_config["resources"] = json.loads(os.environ["TCLOUD_SANDBOX_RESOURCES_JSON"])
        if "environment" not in extra_config and os.environ.get("TCLOUD_SANDBOX_ENV_JSON"):
            extra_config["environment"] = json.loads(os.environ["TCLOUD_SANDBOX_ENV_JSON"])
        if network_policy is None and os.environ.get("TCLOUD_NETWORK_POLICY_JSON"):
            network_policy = json.loads(os.environ["TCLOUD_NETWORK_POLICY_JSON"])
        cfg = TCloudSandboxConfig(
            image=img,
            timeout_sec=t_sec,
            network_policy=network_policy,
            **extra_config,
        )
        return cls(
            base_url=base_url,
            api_token=api_token,
            owner_list=owners,
            config=cfg,
            pool=pool,
            transport=transport,
        )

    def _emit(self, event: str, **payload: Any) -> None:
        if self._event_sink is not None:
            try:
                self._event_sink(event, self.sandbox_id, payload)
            except Exception:
                pass
        _emit_insight_sandbox_event(event, self.sandbox_id, **payload)

    @staticmethod
    def _raise_for_provider_code(operation: str, body: Mapping[str, Any], status: int) -> None:
        code = body.get("code")
        if code in _SUCCESS_CODES:
            return
        msg = str(body.get("message") or body.get("msg") or body)
        if isinstance(code, int) and 3000 <= code <= 3999:
            raise TCloudTransientError(operation, msg, status_code=status, provider_code=code)
        if "not found" in msg.lower():
            raise TCloudNotFoundError(operation, msg, status_code=status, provider_code=code)
        raise TCloudAPIError(operation, msg, status_code=status, provider_code=code)

    def _parse_file_download_response(self, operation: str, resp: httpx.Response, status: int) -> bytes:
        if not resp.content:
            return b""
        content_type = resp.headers.get("content-type", "").lower()
        if "application/json" not in content_type:
            return resp.content
        try:
            body = resp.json()
        except Exception:
            return resp.content
        if isinstance(body, Mapping) and "code" in body:
            self._raise_for_provider_code(operation, body, status)
        return resp.content

    def _parse_response(self, operation: str, resp: httpx.Response) -> Any:
        status = resp.status_code
        if status == 404:
            raise TCloudNotFoundError(operation, resp.text or "not found", status_code=status)
        if status in _TRANSIENT_HTTP:
            raise TCloudTransientError(operation, resp.text or f"HTTP {status}", status_code=status)
        if status >= 400:
            raise TCloudAPIError(operation, resp.text or f"HTTP {status}", status_code=status)
        if operation == "file_download":
            return self._parse_file_download_response(operation, resp, status)
        if not resp.content:
            return {}
        try:
            body = resp.json()
        except Exception:
            return resp.text
        if isinstance(body, Mapping) and "code" in body:
            self._raise_for_provider_code(operation, body, status)
            if "result" in body:
                return body["result"]
            return body.get("data", body)
        return body

    async def _request_once(self, operation: str, method: str, path: str, **kwargs: Any) -> Any:
        try:
            resp = await self._client.request(method, path, **kwargs)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise TCloudTransientError(operation, f"{type(exc).__name__}: {exc}") from exc
        return self._parse_response(operation, resp)

    async def _resend_undelivered(
        self,
        operation: str,
        call: Callable[[], Awaitable[_T]],
        deadline: float | None = None,
    ) -> _T:
        """Resend a non-idempotent request only while gateway replies prove non-delivery."""
        window_end = self._clock() + UNDELIVERED_RESEND_SEC
        resends = 0
        while True:
            try:
                return await call()
            except asyncio.CancelledError:
                raise
            except TCloudTransientError as exc:
                now = self._clock()
                limit = window_end if deadline is None else min(window_end, deadline)
                if not _undelivered(exc) or now >= limit:
                    raise
                resends += 1
                delay = min(limit - now, max(0.05, self._random() * min(16.0, float(2 ** min(resends - 1, 4)))))
                self._emit(
                    "retry_scheduled",
                    operation=operation,
                    attempt=resends + 1,
                    delay_sec=round(delay, 3),
                    reason="undelivered",
                    error=str(exc),
                )
                await self._sleep(delay)

    async def _request(
        self,
        operation: str,
        method: str,
        path: str,
        *,
        retryable: bool,
        unknown_on_transient: bool = False,
        not_found_ok: bool = False,
        deadline: float | None = None,
        **kwargs: Any,
    ) -> Any:
        if not retryable:
            try:
                return await self._resend_undelivered(
                    operation,
                    lambda: self._request_once(operation, method, path, **kwargs),
                    deadline=deadline,
                )
            except TCloudNotFoundError:
                if not_found_ok:
                    return None
                raise
            except TCloudTransientError as exc:
                if unknown_on_transient:
                    raise TCloudUnknownOutcomeError(
                        operation,
                        exc.provider_message,
                        status_code=exc.status_code,
                        provider_code=exc.provider_code,
                    ) from exc
                raise

        attempts = self.config.rpc_retries
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                return await self._request_once(operation, method, path, **kwargs)
            except TCloudNotFoundError:
                if not_found_ok:
                    return None
                raise
            except TCloudTransientError as exc:
                last_exc = exc
                if attempt + 1 >= attempts:
                    break
                delay = min(10.0, 0.25 * (2**attempt) + self._random() * 0.2)
                await self._sleep(delay)
        assert last_exc is not None
        raise last_exc

    async def _wait_ready(self) -> None:
        deadline = self._clock() + self.config.ready_timeout_sec
        interval = 0.25
        while True:
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise TimeoutError(
                    f"TCloud sandbox {self.sandbox_id} did not become ready within {self.config.ready_timeout_sec}s"
                )
            try:
                info = await self._request_once(
                    "get",
                    "GET",
                    f"{self.prefix}/get/",
                    params={"name": self.sandbox_id},
                    timeout=min(30.0, remaining),
                )
            except (TCloudNotFoundError, TCloudTransientError):
                info = {}
            status = str((info or {}).get("status", "") if isinstance(info, Mapping) else "").lower()
            if status in _TERMINAL_STATES:
                raise SandboxTerminatedError(f"TCloud sandbox {self.sandbox_id} entered terminal state {status!r}")
            if status == "running":
                try:
                    probe = await self._request_once(
                        "readiness_probe",
                        "POST",
                        f"{self.prefix}/exec/sync/",
                        json={"name": self.sandbox_id, "language": "shell", "input": "true", "timeout": 15},
                        timeout=min(20.0, max(1.0, deadline - self._clock())),
                    )
                except (TCloudNotFoundError, TCloudTransientError):
                    probe = None
                if isinstance(probe, Mapping):
                    code = int(probe.get("exitCode", probe.get("exit_code", 0)) or 0)
                    if code == 0:
                        return
            await self._sleep(min(interval, max(0.05, deadline - self._clock())))
            interval = min(2.0, interval * 1.5)

    async def __aenter__(self) -> TCloudSandbox:
        if self._entered:
            raise RuntimeError("TCloudSandbox cannot be entered twice")
        self._entered = True
        if self._pool is not None:
            queued = self._clock()
            try:
                await self._pool.semaphore().acquire()
                self._pool_acquired = True
                self._emit(
                    "permit_acquired",
                    limit=self._pool.max_concurrency,
                    waited_sec=round(self._clock() - queued, 3),
                    held_by_cleanup=self._pool.held_by_cleanup(),
                )
            except BaseException:
                await self._close_client_and_pool()
                raise

        self.sandbox_id = new_sandbox_name(self.config.name_prefix)
        self._emit("create_started", image=self.config.image)
        fallback = f"Sandbox {self.sandbox_id}"
        payload: dict[str, Any] = {
            "name": self.sandbox_id,
            "nameZh": _format_display_name(self.config.display_name, fallback=fallback),
            "description": _format_display_text(
                self.config.description, limit=_DESCRIPTION_LIMIT, fallback=f"Slime harness sandbox {self.sandbox_id}"
            ),
            "image": self.config.image,
            "ttl": max(1, (self.config.timeout_sec + 59) // 60),
            "env": dict(self.config.environment),
            "label": dict(self.config.labels),
            "quota": {"cpu": 1, "memory": 2, "disk": 10, **dict(self.config.resources)},
            "ownerList": self.owner_list,
        }
        compiled_policy = compile_tcloud_network_policy(self.config.network_policy)
        if compiled_policy is not None:
            payload["additional"] = {"networkPolicy": compiled_policy}

        ambiguous = False
        try:
            try:
                await self._request_once("create", "POST", f"{self.prefix}/create/", json=payload)
            except TCloudTransientError as exc:
                ambiguous = True
                self._emit("create_reconciling", error=str(exc))

            try:
                await self._wait_ready()
            except Exception as exc:
                if ambiguous and not isinstance(exc, SandboxTerminatedError):
                    raise TCloudUnknownOutcomeError("create", str(exc)) from exc
                raise
            self._emit("ready", image=self.config.image)
            return self
        except BaseException:
            await self.close()
            raise

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    def _schedule_cleanup_by_name(self) -> None:
        """Schedule background destroy and hand over any held pool permit until confirmed."""
        if not self.sandbox_id:
            return
        name = self.sandbox_id
        pool = self._pool if self._pool_acquired else None
        task = asyncio.create_task(
            self._cleanup_by_name(name, holds_permit=pool is not None),
            name=f"tcloud-cleanup-{name}",
        )
        _CLEANUP_TASKS.add(task)
        task.add_done_callback(_CLEANUP_TASKS.discard)
        if pool is not None:
            release = pool.hold_for_cleanup()
            self._pool_acquired = False
            task.add_done_callback(lambda _task: release())

    async def _cleanup_by_name(self, name: str, *, holds_permit: bool = False) -> None:
        started = self._clock()
        deadline = started + min(self.config.ready_timeout_sec, self.config.timeout_sec)
        self._emit("cleanup_scheduled", operation="destroy_by_name", holds_permit=holds_permit)
        attempt = 0
        try:
            async with self._new_client() as client:
                while True:
                    await asyncio.sleep(0)
                    attempt += 1
                    try:
                        resp = await client.request(
                            "POST",
                            f"{self.prefix}/destroy/",
                            json={"name": name},
                            timeout=min(30.0, max(1.0, deadline - self._clock())),
                        )
                        self._parse_response("destroy", resp)
                        self._emit("cleanup_finished", operation="destroy_by_name", attempts=attempt)
                        return
                    except TCloudNotFoundError:
                        self._emit("cleanup_finished", operation="destroy_by_name", attempts=attempt)
                        return
                    except (TCloudTransientError, httpx.HTTPError) as exc:
                        now = self._clock()
                        if now >= deadline:
                            raise RuntimeError(str(exc)) from exc
                        delay = min(deadline - now, min(16.0, float(2 ** min(attempt - 1, 4))))
                        await self._sleep(max(0.05, delay))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._emit("cleanup_failed", operation="destroy_by_name", error=str(exc))
            if holds_permit:
                self._emit(
                    "quota_leak",
                    operation="destroy_by_name",
                    held_sec=round(self._clock() - started, 3),
                    error=str(exc),
                )

    async def _close_client_and_pool(self) -> None:
        try:
            if not self._client.is_closed:
                await self._client.aclose()
        finally:
            if self._pool_acquired and self._pool is not None:
                self._pool.semaphore().release()
                self._pool_acquired = False

    async def close(self) -> None:
        try:
            if not self._destroyed and self.sandbox_id and not self._client.is_closed:
                try:
                    await self._request(
                        "destroy",
                        "POST",
                        f"{self.prefix}/destroy/",
                        retryable=True,
                        not_found_ok=True,
                        json={"name": self.sandbox_id},
                        timeout=30.0,
                    )
                    self._destroyed = True
                    self._emit("destroyed")
                except asyncio.CancelledError:
                    self._schedule_cleanup_by_name()
                    raise
                except Exception as exc:
                    logger.warning("TCloud sandbox %s destroy failed: %s", self.sandbox_id, exc)
                    self._schedule_cleanup_by_name()
                    self._emit("destroy_failed", error=str(exc))
        finally:
            await self._close_client_and_pool()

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
        prefix_parts: list[str] = []
        if env:
            for k, v in env.items():
                key = str(k)
                if not _ENV_KEY_RE.fullmatch(key):
                    raise ValueError(f"Invalid environment variable name: {k!r}")
                prefix_parts.append(f"export {key}={shlex.quote(str(v))}")
        script = "\n".join([*prefix_parts, cmd]) if prefix_parts else cmd
        if user and user != "root":
            script = f"su -s /bin/bash {shlex.quote(user)} -c {shlex.quote(script)}"

        data = await self._request(
            "exec",
            "POST",
            f"{self.prefix}/exec/sync/",
            retryable=idempotent,
            unknown_on_transient=not idempotent,
            json={
                "name": self.sandbox_id,
                "language": "shell",
                "input": script,
                "timeout": int(timeout),
            },
            timeout=httpx.Timeout(timeout=timeout + 10.0, connect=min(30.0, float(timeout + 10))),
        )
        info = data if isinstance(data, Mapping) else {}
        code = int(info.get("exitCode", info.get("exit_code", info.get("returnCode", 0))) or 0)
        stdout = str(info.get("stdout", info.get("stdOut", info.get("output", ""))) or "")
        stderr = str(info.get("stderr", info.get("stdErr", "")) or "")
        if check and code != 0:
            raise RuntimeError(f"TCloud exec failed (exit={code}): {stderr or stdout}")
        return code, stdout, stderr

    async def write_file(self, sandbox_path: str, content: FileContent, *, user: str = "root") -> None:
        if isinstance(content, Path):
            raw = content.read_bytes()
            filename = content.name
        elif isinstance(content, bytes):
            raw = content
            filename = Path(sandbox_path).name or "upload.bin"
        else:
            raw = str(content).encode("utf-8")
            filename = Path(sandbox_path).name or "upload.txt"
        if len(raw) > self.config.max_artifact_bytes:
            raise ValueError(f"Upload exceeds max_artifact_bytes ({self.config.max_artifact_bytes})")

        parent = str(Path(sandbox_path).parent)
        if parent and parent not in {"/", "."}:
            if user and user != "root":
                q_parent = shlex.quote(parent)
                q_user = shlex.quote(user)
                mkdir_cmd = (
                    f"p={q_parent}; top=''; cur=\"$p\"; "
                    'while [ "$cur" != "/" ] && [ "$cur" != "." ] && [ ! -e "$cur" ]; do '
                    'top="$cur"; cur=$(dirname "$cur"); done; '
                    'mkdir -p -- "$p" && '
                    f'if [ -n "$top" ]; then chown -R "$(id -u {q_user}):$(id -g {q_user})" -- "$top"; fi'
                )
            else:
                mkdir_cmd = f"mkdir -p -- {shlex.quote(parent)}"
            await self.exec(mkdir_cmd, timeout=30, check=True, idempotent=True)

        await self._request(
            "upload",
            "POST",
            f"{self.prefix}/file/upload/",
            retryable=True,
            data={"name": self.sandbox_id, "filePath": sandbox_path},
            files={"file": (filename, raw, "application/octet-stream")},
            timeout=300.0,
        )
        if user and user != "root":
            q_user = shlex.quote(user)
            await self.exec(
                f'chown "$(id -u {q_user}):$(id -g {q_user})" -- {shlex.quote(sandbox_path)}',
                timeout=30,
                check=True,
                idempotent=True,
            )

    async def upload_file(self, local_path: str | Path, remote_path: str, *, user: str = "root") -> None:
        await self.write_file(remote_path, Path(local_path), user=user)

    async def read_file(self, sandbox_path: str, *, user: str = "root") -> str:
        del user
        data = await self._request(
            "file_download",
            "POST",
            f"{self.prefix}/file/download/",
            retryable=True,
            not_found_ok=True,
            json={"name": self.sandbox_id, "filePath": sandbox_path},
            timeout=120.0,
        )
        if data is None:
            return ""
        raw_bytes = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        if len(raw_bytes) > self.config.max_artifact_bytes:
            raise ValueError(f"Download exceeds max_artifact_bytes ({self.config.max_artifact_bytes})")
        return raw_bytes.decode("utf-8", errors="replace")

    async def _cleanup_remote_tar(self, remote_tar: str) -> None:
        try:
            await self.exec(f"rm -f -- {shlex.quote(remote_tar)}", user="root", timeout=30, idempotent=True)
        except Exception as exc:
            logger.debug("Best-effort cleanup of %s failed: %s", remote_tar, exc)

    async def upload_dir(
        self,
        local_dir: str | Path,
        remote_dir: str,
        *,
        user: str = "root",
        preserve_existing: bool = True,
        max_bytes: int | None = None,
    ) -> None:
        """Upload a validated local directory into ``remote_dir`` without clobbering existing workspace metadata."""
        source = Path(local_dir)
        validate_upload_tree(source, max_bytes=max_bytes)
        remote_tar = f"/tmp/venus-upload-{uuid.uuid4().hex}.tar.gz"
        with tempfile.TemporaryDirectory(prefix="venus-upload-") as tmp:
            archive_path = Path(tmp) / "bundle.tar.gz"
            with tarfile.open(archive_path, "w:gz") as bundle:
                for item in sorted(source.iterdir()):
                    bundle.add(item, arcname=item.name)
            await self.write_file(remote_tar, archive_path.read_bytes(), user="root")
        try:
            if preserve_existing:
                cmd = (
                    f"mkdir -p {shlex.quote(remote_dir)} && "
                    f"tar -xzf {shlex.quote(remote_tar)} -C {shlex.quote(remote_dir)} --no-same-owner"
                )
            else:
                cmd = (
                    f"rm -rf {shlex.quote(remote_dir)} && mkdir -p {shlex.quote(remote_dir)} && "
                    f"tar -xzf {shlex.quote(remote_tar)} -C {shlex.quote(remote_dir)} --no-same-owner"
                )
            if user and user != "root":
                q_user = shlex.quote(user)
                cmd += f' && chown -R "$(id -u {q_user}):$(id -g {q_user})" -- {shlex.quote(remote_dir)}'
            code, _, stderr = await self.exec(cmd, user="root", timeout=180, idempotent=True)
            if code != 0:
                raise RuntimeError(f"upload_dir extraction failed (exit={code}): {stderr}")
        finally:
            await self._cleanup_remote_tar(remote_tar)

    async def download_dir(
        self,
        remote_dir: str,
        local_dir: str | Path,
        *,
        user: str = "root",
        max_extracted_bytes: int | None = None,
    ) -> Path:
        """Download ``remote_dir`` via tar and safely extract to ``local_dir``."""
        del user
        destination = Path(local_dir)
        remote_tar = f"/tmp/venus-download-{uuid.uuid4().hex}.tar.gz"
        q_tar = shlex.quote(remote_tar)
        q_dir = shlex.quote(remote_dir)
        pack_cmd = (
            f"if tar --help 2>&1 | grep -q -- --hard-dereference; then "
            f"tar --hard-dereference -czf {q_tar} -C {q_dir} .; "
            f"else tar -czf {q_tar} -C {q_dir} .; fi"
        )
        try:
            code, _, stderr = await self.exec(pack_cmd, user="root", timeout=180, idempotent=True)
            if code != 0:
                raise RuntimeError(f"download_dir archive failed (exit={code}): {stderr}")
            resp = await self._request(
                "file_download",
                "POST",
                f"{self.prefix}/file/download/",
                retryable=True,
                json={"name": self.sandbox_id, "filePath": remote_tar},
                timeout=120.0,
            )
            raw_bytes = resp.encode("utf-8") if isinstance(resp, str) else bytes(resp)
            if len(raw_bytes) > self.config.max_artifact_bytes:
                raise ValueError(f"Download exceeds max_artifact_bytes ({self.config.max_artifact_bytes})")
        finally:
            await self._cleanup_remote_tar(remote_tar)

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="venus-download-", dir=destination.parent) as tmp:
            tmp_path = Path(tmp)
            archive = tmp_path / "bundle.tar.gz"
            archive.write_bytes(raw_bytes)
            extracted = tmp_path / "extracted"
            safe_extract_tar(archive, extracted, max_extracted_bytes=max_extracted_bytes)
            return merge_extracted_dir(extracted, destination)


__all__ = [
    "TCloudAPIError",
    "TCloudError",
    "TCloudNotFoundError",
    "TCloudSandbox",
    "TCloudSandboxConfig",
    "TCloudTransientError",
    "TCloudUnknownOutcomeError",
    "UNDELIVERED_RESEND_SEC",
    "new_sandbox_name",
]
