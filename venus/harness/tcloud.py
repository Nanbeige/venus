"""Sandbox Harness runner bridging any BaseHarness onto Local, E2B, or TCloud sandboxes."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from venus.sandbox.local import LocalSandbox, LocalSandboxConfig
from venus.sandbox.protocol import EXIT_TIME_BUDGET_EXCEEDED, Sandbox
from venus.sandbox.tcloud import TCloudSandbox

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HarnessRunResult:
    """Structured outcome of a single sandboxed Harness session."""

    sandbox_id: str
    harness_name: str
    backend: str
    exit_code: int
    duration_s: float
    status: str  # completed | timeout | error
    error: str = ""


def _builtin_harnesses() -> dict[str, Callable[..., Any]]:
    from venus.harness.spec import builtin_registry

    return {name: spec.factory for name, spec in builtin_registry().specs.items()}


def resolve_harness(harness: str | Any) -> Any:
    """Resolve a harness name (e.g. 'claude-code', 'claude_code', 'codex') or BaseHarness instance."""
    if not isinstance(harness, str):
        return harness
    from venus.harness.spec import canonical_harness_name

    key = canonical_harness_name(harness)
    builtins = _builtin_harnesses()
    factory = builtins.get(key)
    if factory is None:
        raise ValueError(f"Unknown harness {harness!r}; supported: {sorted(builtins)}")
    return factory()


def create_sandbox_from_env(
    *,
    backend: str | None = None,
    image: str | None = None,
    timeout_sec: int | None = None,
    network_policy: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Sandbox:
    """Instantiate a LocalSandbox, E2BSandbox, or TCloudSandbox from explicit backend or ``SLIME_SANDBOX_BACKEND``.

    No backend is chosen implicitly: callers must explicitly opt into ``'local'``
    (host subprocesses without OS/container isolation), ``'e2b'``, or ``'tcloud'``.
    """
    chosen = (backend or os.environ.get("SLIME_SANDBOX_BACKEND") or "").strip().lower()
    if not chosen:
        raise ValueError(
            "No sandbox backend configured. Pass backend=... or set SLIME_SANDBOX_BACKEND "
            "to 'e2b', 'tcloud', or 'local' (explicit opt-in; LocalSandbox runs unsandboxed host subprocesses)."
        )
    if chosen == "local":
        if network_policy or os.environ.get("TCLOUD_NETWORK_POLICY_JSON", "").strip():
            raise ValueError("network_policy is not supported when backend='local'")
        logger.warning(
            "LocalSandbox selected via explicit opt-in; commands execute as host subprocesses "
            "without OS/container/network isolation. Use backend='e2b' or an isolated container/VM for untrusted code."
        )
        env_timeout = os.environ.get("SLIME_SANDBOX_TIMEOUT_SEC")
        resolved_timeout = timeout_sec if timeout_sec is not None else int(env_timeout) if env_timeout else 120
        return LocalSandbox(
            LocalSandboxConfig(
                root_dir=kwargs.get("root_dir"),
                timeout_sec=resolved_timeout,
            )
        )
    if chosen == "e2b":
        from slime.agent.sandbox import E2BSandbox

        return E2BSandbox(image=image or os.environ.get("SLIME_SANDBOX_IMAGE", "base"), timeout=timeout_sec)
    if chosen == "tcloud":
        return TCloudSandbox.from_env(
            image=image,
            timeout_sec=timeout_sec,
            network_policy=network_policy,
            **kwargs,
        )
    raise ValueError(f"Unsupported sandbox backend {chosen!r}; expected 'local', 'e2b', or 'tcloud'")


async def run_harness_in_tcloud(
    harness: str | Any,
    *,
    sandbox: Sandbox,
    workdir: str,
    session_id: str,
    adapter_url: str,
    prompt: str,
    time_budget_sec: int = 600,
    prepare_workspace: Callable[[Sandbox, str], Awaitable[None]] | None = None,
) -> HarnessRunResult:
    """Execute a BaseHarness end-to-end inside a Sandbox with guaranteed teardown."""
    resolved = resolve_harness(harness)
    if isinstance(sandbox, TCloudSandbox):
        backend_name = "tcloud"
    elif isinstance(sandbox, LocalSandbox):
        backend_name = "local"
    else:
        backend_name = type(sandbox).__name__.lower()
    t0 = time.monotonic()
    try:
        async with sandbox as sb:
            if prepare_workspace is not None:
                await prepare_workspace(sb, workdir)
            exit_code = await resolved.run(
                sb,
                workdir=workdir,
                session_id=session_id,
                adapter_url=adapter_url,
                time_budget_sec=time_budget_sec,
                prompt=prompt,
            )
            status = "timeout" if exit_code in (-1, EXIT_TIME_BUDGET_EXCEEDED) else "completed"
            return HarnessRunResult(
                sandbox_id=sb.sandbox_id,
                harness_name=getattr(resolved, "name", type(resolved).__name__),
                backend=backend_name,
                exit_code=exit_code,
                duration_s=time.monotonic() - t0,
                status=status,
            )
    except TimeoutError as exc:
        return HarnessRunResult(
            sandbox_id=getattr(sandbox, "sandbox_id", ""),
            harness_name=getattr(resolved, "name", type(resolved).__name__),
            backend=backend_name,
            exit_code=EXIT_TIME_BUDGET_EXCEEDED,
            duration_s=time.monotonic() - t0,
            status="timeout",
            error=f"{type(exc).__name__}: {exc}",
        )
    except Exception as exc:
        return HarnessRunResult(
            sandbox_id=getattr(sandbox, "sandbox_id", ""),
            harness_name=getattr(resolved, "name", type(resolved).__name__),
            backend=backend_name,
            exit_code=-1,
            duration_s=time.monotonic() - t0,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
        )


run_harness_in_sandbox = run_harness_in_tcloud

_PROTOCOL_ADAPTERS: dict[str, str] = {
    "openai_chat": "VenusOpenAIAdapter",
    "openai_responses": "VenusResponsesAdapter",
    "anthropic_messages": "VenusAnthropicAdapter",
}
_ADAPTER_LOCK = threading.Lock()
_ADAPTER_SERVICES: dict[tuple[str, str, int], tuple[Any, str, Any]] = {}


def _prompt_to_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        parts = [
            str(item.get("content", ""))
            for item in prompt
            if isinstance(item, Mapping) and item.get("role") == "user" and item.get("content")
        ]
        if parts:
            return "\n".join(parts)
    return json.dumps(prompt, ensure_ascii=False)


def _resolve_adapter_protocol(harness_name: str) -> str:
    from venus.harness.catalog import HARNESS_SPECS
    from venus.harness.spec import canonical_harness_name

    key = canonical_harness_name(harness_name)
    spec = HARNESS_SPECS.get(key)
    protocol = spec.protocol if spec is not None else "openai_chat"
    if protocol not in _PROTOCOL_ADAPTERS:
        raise ValueError(f"Harness {harness_name!r} uses protocol {protocol!r} without a Slime HTTP adapter")
    return protocol


def _resolve_adapter_host(backend: str) -> str:
    configured = (os.environ.get("ADAPTER_PUBLIC_HOST") or "").strip()
    if configured and configured != "auto":
        return configured
    if backend == "local" and configured != "auto":
        return "127.0.0.1"
    from slime.utils.misc import get_current_node_ip

    return get_current_node_ip()


def _get_or_start_adapter(args: Any, protocol: str, backend: str) -> tuple[Any, str]:
    bind_host = os.environ.get("ADAPTER_BIND_HOST", "127.0.0.1" if backend == "local" else "0.0.0.0")
    bind_port = int(os.environ.get("ADAPTER_PORT", "0") or 0)
    cache_key = (protocol, bind_host, bind_port)
    with _ADAPTER_LOCK:
        cached = _ADAPTER_SERVICES.get(cache_key)
        if cached is not None:
            return cached[0], cached[1]
        from slime.agent.aiohttp_threaded import FilteredAccessLogger, run_app_in_thread
        from slime.utils.processing_utils import load_tokenizer
        from venus.agent.adapters import make_venus_adapter_class

        adapter_cls = make_venus_adapter_class(_PROTOCOL_ADAPTERS[protocol])
        tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        sglang_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
        adapter = adapter_cls(
            tokenizer=tokenizer,
            sglang_url=sglang_url,
            tool_parser=getattr(args, "sglang_tool_call_parser", None) or None,
            reasoning_parser=getattr(args, "sglang_reasoning_parser", None) or None,
            rollout_args=args,
            strict_sessions=True,
        )
        handle = run_app_in_thread(
            adapter.app,
            host=bind_host,
            port=bind_port if not _ADAPTER_SERVICES else 0,
            thread_name=f"venus-{protocol}-adapter",
            runner_kwargs={"handler_cancellation": True, "access_log_class": FilteredAccessLogger},
        )
        public_host = _resolve_adapter_host(backend)
        adapter_url = f"http://{public_host}:{handle.port}"
        _ADAPTER_SERVICES[cache_key] = (adapter, adapter_url, handle)
        return adapter, adapter_url


async def generate(args: Any, sample: Any, sampling_params: dict[str, Any]) -> Any:
    """Per-sample Slime rollout hook (``--custom-generate-function-path venus.harness.tcloud.generate``).

    Reads ``SLIME_HARNESS`` (or ``sample.metadata['harness']``), ``SLIME_HARNESS_WORKDIR``,
    and ``SLIME_SANDBOX_BACKEND`` to execute the configured Venus harness against a live
    protocol adapter and return finished trajectory ``Sample`` objects.
    """
    metadata = getattr(sample, "metadata", None) or {}
    harness_name = str(
        metadata.get("harness") or metadata.get("agent") or os.environ.get("SLIME_HARNESS") or ""
    ).strip()
    if not harness_name:
        raise ValueError("No harness configured; set SLIME_HARNESS or sample.metadata['harness']")
    workdir = str(metadata.get("workdir") or os.environ.get("SLIME_HARNESS_WORKDIR") or "/workspace")
    timeout_sec = int(os.environ.get("SLIME_SANDBOX_TIMEOUT_SEC", "600") or 600)
    backend = (os.environ.get("SLIME_SANDBOX_BACKEND") or "").strip().lower()

    protocol = _resolve_adapter_protocol(harness_name)
    adapter, adapter_url = _get_or_start_adapter(args, protocol, backend)
    session_id = f"venus-{uuid.uuid4().hex[:12]}"
    max_context = int(getattr(args, "rollout_max_context_len", 0) or 0)
    adapter.open_session(session_id, sampling_defaults=sampling_params, max_context_tokens=max_context)

    sandbox = create_sandbox_from_env(timeout_sec=timeout_sec)
    result = await run_harness_in_tcloud(
        harness_name,
        sandbox=sandbox,
        workdir=workdir,
        session_id=session_id,
        adapter_url=adapter_url,
        prompt=_prompt_to_text(getattr(sample, "prompt", "")),
        time_budget_sec=timeout_sec,
    )
    finished = await adapter.finish_session(
        session_id,
        base_sample=sample,
        extra_metadata={
            "harness_run": {
                "harness": result.harness_name,
                "backend": result.backend,
                "status": result.status,
                "exit_code": result.exit_code,
                "duration_s": result.duration_s,
                "error": result.error,
            }
        },
    )
    if finished:
        return finished[0] if len(finished) == 1 else finished
    from slime.utils.types import Sample

    sample.status = Sample.Status.ABORTED
    return sample


__all__ = [
    "HarnessRunResult",
    "create_sandbox_from_env",
    "generate",
    "resolve_harness",
    "run_harness_in_sandbox",
    "run_harness_in_tcloud",
]
