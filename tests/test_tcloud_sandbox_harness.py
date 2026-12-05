"""Unit & MockTransport integration tests for TCloudSandbox, network_policy, and TCloud Harness runner."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from venus.harness import create_sandbox_from_env, run_harness_in_tcloud
from venus.sandbox.network_policy import compile_tcloud_network_policy
from venus.sandbox.protocol import Sandbox
from venus.sandbox.tcloud import TCloudSandbox, TCloudSandboxConfig, TCloudUnknownOutcomeError


class _DummyHarness:
    name = "dummy"

    async def install_cli(self, sb: Sandbox) -> None:
        code, out, _ = await sb.exec("echo installed")
        assert code == 0 and "installed" in out

    async def write_config(self, sb: Sandbox, ctx: object) -> None:
        await sb.write_file(f"{ctx.workdir}/cfg.json", json.dumps({"url": ctx.adapter_url}))

    async def launch_and_wait(self, sb: Sandbox, ctx: object, prompt: str, time_budget_sec: int) -> int:
        raw = await sb.read_file(f"{ctx.workdir}/cfg.json")
        assert ctx.adapter_url in raw
        code, _, _ = await sb.exec(f"echo {prompt}", timeout=time_budget_sec, idempotent=False)
        return code

    async def run(
        self,
        sb: Sandbox,
        *,
        workdir: str,
        session_id: str,
        adapter_url: str,
        time_budget_sec: int,
        prompt: str,
    ) -> int:
        ctx = SimpleNamespace(workdir=workdir, session_id=session_id, adapter_url=adapter_url)
        await self.install_cli(sb)
        await self.write_config(sb, ctx)
        return await self.launch_and_wait(sb, ctx, prompt, time_budget_sec)


@pytest.mark.asyncio
async def test_tcloud_sandbox_lifecycle_and_harness_runner():
    calls: list[str] = []
    files: dict[str, bytes] = {}
    poll_count = 0
    probe_count = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal poll_count, probe_count
        path = req.url.path
        calls.append(path)
        assert req.headers.get("Authorization") == "Bearer tok-secret"
        if path.endswith("/create/"):
            body = json.loads(req.content)
            assert body["image"] == "registry/agent:v1"
            assert body["label"] == {"cluster": "cluster-a"}
            assert body["quota"] == {"cpu": 1, "memory": 2, "disk": 10}
            np = body["additional"]["networkPolicy"]
            assert np["defaultAction"] == "block"
            assert np["rules"][0] == {"id": "allow-cidrs", "match": {"cidrs": ["10.0.0.0/8"]}, "action": "pass"}
            assert any(r["match"].get("host") == "*" and r["action"] == "block" for r in np["rules"])
            return httpx.Response(200, json={"code": 0, "message": "", "result": ""})
        if path.endswith("/get/"):
            poll_count += 1
            return httpx.Response(
                200, json={"code": 0, "result": {"status": "creating" if poll_count == 1 else "running"}}
            )
        if path.endswith("/exec/sync/"):
            body = json.loads(req.content)
            if body["input"] == "true":
                probe_count += 1
                if probe_count == 1:
                    # Simulate real TCloud transient 3003 right after pod enters running
                    return httpx.Response(200, json={"code": 3003, "message": "upstream connect error", "result": ""})
                return httpx.Response(200, json={"code": 0, "result": {"exitCode": 0, "stdout": "", "stderr": ""}})
            return httpx.Response(
                200, json={"code": 0, "result": {"exitCode": 0, "stdout": body["input"], "stderr": ""}}
            )
        if path.endswith("/file/upload/"):
            text = req.content.decode("utf-8", errors="ignore")
            files["/workspace/cfg.json"] = b'{"url": "http://127.0.0.1:9000"}' if "cfg.json" in text else req.content
            return httpx.Response(200, json={"code": 0, "result": ""})
        if path.endswith("/file/download/"):
            body = json.loads(req.content)
            fp = body["filePath"]
            if fp not in files:
                return httpx.Response(404, text="missing")
            return httpx.Response(200, content=files[fp])
        if path.endswith("/destroy/"):
            return httpx.Response(200, json={"code": 0, "result": ""})
        return httpx.Response(404)

    async def _no_sleep(_: float) -> None:
        return None

    cfg = TCloudSandboxConfig(
        image="registry/agent:v1",
        labels={"cluster": "cluster-a"},
        network_policy={"mode": "offline", "allow_cidrs": ["10.0.0.0/8"]},
    )
    sb = TCloudSandbox(
        base_url="https://tcloud.internal",
        api_token="tok-secret",
        owner_list=["alice"],
        config=cfg,
        transport=httpx.MockTransport(handler),
        _sleep=_no_sleep,
    )
    assert isinstance(sb, Sandbox)

    res = await run_harness_in_tcloud(
        _DummyHarness(),
        sandbox=sb,
        workdir="/workspace",
        session_id="sess-1",
        adapter_url="http://127.0.0.1:9000",
        prompt="solve-task",
        time_budget_sec=60,
    )
    assert res.status == "completed"
    assert res.exit_code == 0
    assert res.backend == "tcloud"
    assert res.sandbox_id.startswith("sandbox-")
    assert probe_count == 2
    assert any(c.endswith("/destroy/") for c in calls)


@pytest.mark.asyncio
async def test_tcloud_create_never_duplicates_and_non_idempotent_exec_raises_unknown():
    create_calls = 0
    exec_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal create_calls, exec_calls
        path = req.url.path
        if path.endswith("/create/"):
            create_calls += 1
            return httpx.Response(503, text="gateway timeout")
        if path.endswith("/get/"):
            return httpx.Response(200, json={"code": 0, "data": {"status": "running"}})
        if path.endswith("/exec/sync/"):
            body = json.loads(req.content)
            if body["input"] == "true":
                return httpx.Response(200, json={"code": 0, "data": {"exitCode": 0}})
            exec_calls += 1
            return httpx.Response(503, text="connection reset")
        if path.endswith("/file/download/"):
            return httpx.Response(404, text="not found")
        if path.endswith("/destroy/"):
            return httpx.Response(200, json={"code": 0, "data": {}})
        return httpx.Response(404)

    async def _no_sleep(_: float) -> None:
        return None

    sb = TCloudSandbox(
        base_url="https://tcloud.internal",
        api_token="tok-secret",
        owner_list=["alice"],
        config=TCloudSandboxConfig(image="registry/agent:v1", rpc_retries=3),
        transport=httpx.MockTransport(handler),
        _sleep=_no_sleep,
    )
    async with sb:
        assert create_calls == 1
        assert await sb.read_file("/does/not/exist") == ""
        with pytest.raises(TCloudUnknownOutcomeError):
            await sb.exec("rm -rf /tmp/x", idempotent=False)
        assert exec_calls == 1


def test_create_sandbox_from_env_and_network_policy_compilation(monkeypatch):
    monkeypatch.setenv("SLIME_SANDBOX_BACKEND", "tcloud")
    monkeypatch.setenv("TCLOUD_SANDBOX_BASE_URL", "https://tcloud.internal")
    monkeypatch.setenv("TCLOUD_SANDBOX_API_TOKEN", "tok")
    monkeypatch.setenv("TCLOUD_SANDBOX_OWNER_LIST", "alice,bob")
    monkeypatch.setenv("SLIME_SANDBOX_IMAGE", "registry/agent:v2")
    monkeypatch.setenv("SLIME_SANDBOX_READY_TIMEOUT_SEC", "420")
    monkeypatch.setenv("TCLOUD_SANDBOX_LABELS_JSON", '{"cluster":"cluster-a"}')
    monkeypatch.setenv("TCLOUD_SANDBOX_RESOURCES_JSON", '{"cpu":2,"memory":4,"disk":20}')
    monkeypatch.setenv("TCLOUD_NETWORK_POLICY_JSON", '{"mode":"offline","allow_hosts":["api.internal"]}')

    sb = create_sandbox_from_env()
    assert isinstance(sb, TCloudSandbox)
    assert sb.config.image == "registry/agent:v2"
    assert sb.config.ready_timeout_sec == 420
    assert sb.config.labels == {"cluster": "cluster-a"}
    assert sb.config.resources == {"cpu": 2, "memory": 4, "disk": 20}
    assert sb.owner_list == ["alice", "bob"]

    compiled = compile_tcloud_network_policy(sb.config.network_policy)
    assert compiled is not None
    assert compiled["defaultAction"] == "block"
    assert compiled["rules"][0] == {"id": "allow-host-0", "match": {"host": "api.internal"}, "action": "pass"}
    assert compile_tcloud_network_policy({"mode": "unrestricted"}) is None

    legacy_compiled = compile_tcloud_network_policy(
        {"default_action": "deny", "egress": [{"host": "api.internal", "ports": [443], "action": "allow"}]}
    )
    assert legacy_compiled is not None
    assert legacy_compiled["defaultAction"] == "block"
    assert legacy_compiled["rules"][0] == {
        "id": "egress-0-p443",
        "match": {"host": "api.internal", "port": 443},
        "action": "pass",
    }


def test_resolve_harness_supports_builtin_names_and_underscores() -> None:
    from venus.harness.tcloud import resolve_harness

    codex = resolve_harness("codex")
    assert getattr(codex, "name", "") == "codex"
    claude = resolve_harness("claude_code")
    assert getattr(claude, "name", "") == "claude-code"
    claude_dash = resolve_harness("claude-code")
    assert type(claude) is type(claude_dash)


@pytest.mark.asyncio
async def test_local_sandbox_explicit_opt_in_and_end_to_end_runner(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from venus.harness import run_harness_in_sandbox
    from venus.sandbox.local import LocalSandbox

    monkeypatch.delenv("SLIME_SANDBOX_BACKEND", raising=False)
    with pytest.raises(ValueError, match="No sandbox backend configured"):
        create_sandbox_from_env()

    monkeypatch.setenv("SLIME_SANDBOX_BACKEND", "local")
    with caplog.at_level("WARNING", logger="venus.harness.tcloud"):
        sb = create_sandbox_from_env()
    assert any("LocalSandbox selected" in rec.message for rec in caplog.records)
    assert isinstance(sb, LocalSandbox)
    assert isinstance(sb, Sandbox)

    res = await run_harness_in_sandbox(
        _DummyHarness(),
        sandbox=sb,
        workdir="/workspace",
        session_id="local-sess-1",
        adapter_url="http://127.0.0.1:9000",
        prompt="hello-local",
        time_budget_sec=30,
    )
    assert res.status == "completed"
    assert res.exit_code == 0
    assert res.backend == "local"
    assert res.sandbox_id.startswith("local-")


@pytest.mark.asyncio
async def test_local_sandbox_scrubs_host_env_aligns_relative_paths_and_kills_on_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from venus.sandbox.local import LocalSandbox

    monkeypatch.setenv("FAKE_SECRET_TOKEN", "s3cr3t-host-value")
    async with LocalSandbox() as sb:
        code, out, _ = await sb.exec('echo "secret=${FAKE_SECRET_TOKEN:-NONE}"')
        assert code == 0 and out.strip() == "secret=NONE"

        await sb.write_file("hello.txt", "workspace-aligned")
        code, out, _ = await sb.exec("cat hello.txt")
        assert code == 0 and out == "workspace-aligned"
        assert await sb.read_file("hello.txt") == "workspace-aligned"

        task = asyncio.create_task(sb.exec("sleep 30"))
        await asyncio.sleep(0.15)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not sb._active_procs


@pytest.mark.asyncio
async def test_tcloud_exec_rejects_shell_injection_env_key() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": 0, "result": {"status": "running", "exitCode": 0}})

    sb = TCloudSandbox(
        base_url="https://tcloud.internal",
        api_token="tok",
        owner_list=["alice"],
        config=TCloudSandboxConfig(image="registry/agent:v1"),
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ValueError, match="Invalid environment variable name"):
        await sb.exec("echo hi", env={"BAD;rm -rf /": "1"})


@pytest.mark.asyncio
async def test_e2b_uses_image_kwarg_local_rejects_network_policy_and_timeout_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from venus.sandbox.protocol import EXIT_TIME_BUDGET_EXCEEDED

    captured: dict = {}

    class _StubE2B:
        def __init__(self, *, image: str, timeout: int | None = None) -> None:
            captured["image"] = image
            captured["timeout"] = timeout
            self.sandbox_id = "e2b-stub"

    stub_mod = types.ModuleType("slime.agent.sandbox")
    stub_mod.E2BSandbox = _StubE2B  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "slime.agent.sandbox", stub_mod)
    sb = create_sandbox_from_env(backend="e2b", image="my-img:v3", timeout_sec=900)
    assert isinstance(sb, _StubE2B)
    assert captured == {"image": "my-img:v3", "timeout": 900}

    with pytest.raises(ValueError, match="network_policy"):
        create_sandbox_from_env(backend="local", network_policy={"mode": "offline"})

    class _TimeoutHarness:
        name = "timeout-dummy"

        async def run(self, sb, **kwargs) -> int:
            del sb, kwargs
            return EXIT_TIME_BUDGET_EXCEEDED

    class _RaisingTimeoutHarness:
        name = "raise-timeout-dummy"

        async def run(self, sb, **kwargs) -> int:
            del sb, kwargs
            raise TimeoutError("wall clock exceeded")

    class _NoopSandbox:
        sandbox_id = "noop-1"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

    res1 = await run_harness_in_tcloud(
        _TimeoutHarness(),
        sandbox=_NoopSandbox(),  # type: ignore[arg-type]
        workdir="/workspace",
        session_id="s1",
        adapter_url="http://127.0.0.1:9000",
        prompt="hi",
    )
    assert res1.status == "timeout" and res1.exit_code == EXIT_TIME_BUDGET_EXCEEDED

    res2 = await run_harness_in_tcloud(
        _RaisingTimeoutHarness(),
        sandbox=_NoopSandbox(),  # type: ignore[arg-type]
        workdir="/workspace",
        session_id="s2",
        adapter_url="http://127.0.0.1:9000",
        prompt="hi",
    )
    assert res2.status == "timeout" and res2.exit_code == EXIT_TIME_BUDGET_EXCEEDED


@pytest.mark.asyncio
async def test_harness_generate_reads_slime_env_and_wires_adapter(monkeypatch) -> None:
    from types import SimpleNamespace

    from venus.harness import tcloud as tcloud_mod

    calls: dict[str, object] = {}

    class _FakeAdapter:
        def open_session(self, sid: str, *, sampling_defaults=None, max_context_tokens: int = 0) -> None:
            calls["opened"] = (sid, dict(sampling_defaults or {}), max_context_tokens)

        async def finish_session(self, sid: str, *, base_sample, extra_metadata=None):
            calls["finished"] = (sid, extra_metadata)
            base_sample.response = "done"
            return [base_sample]

    class _FakeSandbox:
        sandbox_id = "sb-gen-1"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

    class _FakeHarness:
        name = "codex"

        async def run(self, sb, *, workdir, session_id, adapter_url, time_budget_sec, prompt) -> int:
            calls["run"] = (sb.sandbox_id, workdir, session_id, adapter_url, time_budget_sec, prompt)
            return 0

    monkeypatch.setenv("SLIME_HARNESS", "codex")
    monkeypatch.setenv("SLIME_HARNESS_WORKDIR", "/repo")
    monkeypatch.setenv("SLIME_SANDBOX_BACKEND", "local")
    monkeypatch.setenv("SLIME_SANDBOX_TIMEOUT_SEC", "300")
    monkeypatch.setattr(
        tcloud_mod,
        "_get_or_start_adapter",
        lambda args, proto, backend: (_FakeAdapter(), "http://127.0.0.1:18080"),
    )
    monkeypatch.setattr(tcloud_mod, "create_sandbox_from_env", lambda **kw: _FakeSandbox())
    monkeypatch.setattr(tcloud_mod, "resolve_harness", lambda name: _FakeHarness())

    sample = SimpleNamespace(prompt="fix the bug", metadata={}, response="")
    args = SimpleNamespace(rollout_max_context_len=8192)
    out = await tcloud_mod.generate(args, sample, {"temperature": 0.7})
    assert out is sample and out.response == "done"
    assert calls["run"][1] == "/repo"
    assert calls["run"][3] == "http://127.0.0.1:18080"
    assert calls["run"][4] == 300
    assert calls["run"][5] == "fix the bug"
    assert calls["finished"][1]["harness_run"]["status"] == "completed"
