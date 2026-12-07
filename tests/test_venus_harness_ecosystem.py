"""Unit tests for harness lifecycle, checkpoint media check, piecewise SFT, verifier retries, and CLI catalog."""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path

import pytest

from venus.agent.media_store import SessionMediaStore, media_ref
from venus.agent.session import RecordedSession, RecordedTurn, SessionMaterialization, TrajectorySlice
from venus.agent.trace_paths import read_normalized_trace, read_sft_sample
from venus.harness import (
    HARNESS_CATALOG,
    LifecycleContext,
    SessionStatus,
    commit_failed_bundle,
    mark_sft_samples_ineligible,
    run_lifecycle,
    try_resume_checkpoint,
    verify_checkpoint_artifacts,
    write_sft_samples,
)
from venus.harness.sft import _json_chunks
from venus.harness.verifier import _read_reward

pytestmark = pytest.mark.unit


def test_harness_catalog_registers_cli_adapters_without_torch() -> None:
    assert len(HARNESS_CATALOG) >= 22
    for expected in ("claude-code", "codex", "openhands", "swe-agent", "aider", "gemini-cli", "qwen-coder"):
        assert expected in HARNESS_CATALOG


def test_piecewise_json_chunks_match_json_dumps_byte_for_byte() -> None:
    doc = {
        "schema_version": "venus.normalized-trace.v3",
        "turns": [{"id": 1, "messages": [{"role": "user", "content": "你好"}]}],
        "pool": {"abc": {"nested": [1, 2, 3]}},
    }
    assert "".join(_json_chunks(doc)) == json.dumps(doc, ensure_ascii=False)


def test_sft_dedup_inline_and_revoke_preserve_key_order(tmp_path: Path) -> None:
    uri = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"Z" * 5000).decode("ascii")
    store = SessionMediaStore()
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": uri}},
                {"type": "text", "text": media_ref("b" * 64)},
            ],
        },
        {"role": "assistant", "content": "done"},
    ]
    interned = copy.deepcopy(msgs)
    store.intern(interned, "s1")
    blobs = store.blobs("s1")

    slc = TrajectorySlice(
        branch_id="b0",
        segment_index=0,
        messages=interned,
        trainable_message_indices=[1],
        turn_ids=["t1"],
        token_evidence=[None],
    )
    samples_dir = tmp_path / "samples"
    paths = write_sft_samples(
        [slc],
        samples_dir,
        media=blobs,
        media_dir=tmp_path / "media",
        layout="dedup",
        session_metadata={"task_id": "t1", "session_id": "s1", "eligible": True},
    )
    assert len(paths) == 1
    decoded = read_sft_sample(paths[0])
    assert decoded["messages"] == msgs

    before_keys = list(json.loads(paths[0].read_text(encoding="utf-8")).keys())
    mark_sft_samples_ineligible(samples_dir, "verifier_failed")
    after_doc = json.loads(paths[0].read_text(encoding="utf-8"))
    assert list(after_doc.keys()) == before_keys
    assert after_doc["source"]["eligible"] is False
    assert after_doc["source"]["exclusion_reason"] == "verifier_failed"


@pytest.mark.asyncio
async def test_verifier_read_reward_retries_empty_and_truncated_stdout() -> None:
    import re

    class _FlakySandbox:
        def __init__(self, replies: list[tuple[int, str, str]]) -> None:
            self.replies = list(replies)
            self.calls = 0

        async def exec(self, command: str, **kwargs):
            del kwargs
            idx = min(self.calls, len(self.replies) - 1)
            self.calls += 1
            code, out, err = self.replies[idx]
            match = re.search(r"__VENUS_REWARD_BEGIN_([0-9a-f]+):", command)
            nonce = match.group(1) if match else ""
            return code, out.replace("{nonce}", nonce), err

    # Empty first, header-only/truncated second, valid framed third -> succeeds
    sb_ok = _FlakySandbox(
        [
            (0, "", ""),
            (0, "__VENUS_REWARD_BEGIN_{nonce}:text__\n0.75", ""),
            (0, "__VENUS_REWARD_BEGIN_{nonce}:text__\n0.75\n__VENUS_REWARD_END_{nonce}__\n", ""),
        ]
    )
    reward, info = await _read_reward(sb_ok, fallback=1.0)
    assert reward == pytest.approx(0.75)
    assert info["reward_source"] == "reward.txt"
    assert sb_ok.calls == 3

    # Three consecutive empty outputs -> must fail loudly, NEVER silently return fallback=1.0
    sb_bad = _FlakySandbox([(0, "", ""), (0, "", ""), (0, "", "")])
    with pytest.raises(RuntimeError, match="reward content was lost"):
        await _read_reward(sb_bad, fallback=1.0)


@pytest.mark.asyncio
async def test_lifecycle_checkpoint_resume_and_media_tamper_detection(tmp_path: Path) -> None:
    uri = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"Q" * 5000).decode("ascii")
    store = SessionMediaStore()
    req_msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]}]
    interned = copy.deepcopy(req_msgs)
    store.intern(interned, "sess-lc")

    class _FakeSandbox:
        sandbox_id = "sb-1"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def exec(self, command: str, **kwargs):
            del command, kwargs
            return 0, "", ""

        async def write_file(self, path: str, content, **kwargs):
            del path, content, kwargs

        async def read_file(self, path: str) -> str:
            del path
            return ""

    class _FakeHarness:
        name = "fake"

        async def run(self, sb, **kwargs) -> int:
            del sb, kwargs
            return 0

    async def _finalize() -> SessionMaterialization:
        rec = RecordedSession(
            session_id="sess-lc",
            turns=[
                RecordedTurn(
                    turn_id="t1",
                    request_messages=interned,
                    tools=[],
                    response_message={"role": "assistant", "content": "answer"},
                    finish_reason="stop",
                )
            ],
            media=store.blobs("sess-lc"),
        )
        slc = TrajectorySlice(
            branch_id="b0",
            segment_index=0,
            messages=[*interned, {"role": "assistant", "content": "answer"}],
            trainable_message_indices=[1],
            turn_ids=["t1"],
            token_evidence=[None],
        )
        return SessionMaterialization(recorded_session=rec, trajectory_slices=[slc])

    out_dir = tmp_path / "run1"
    ctx = LifecycleContext(
        task_id="task-1",
        session_id="sess-lc",
        output_dir=out_dir,
        harness=_FakeHarness(),
        prompt="hello",
        evidence_layout="dedup",
    )
    res = await run_lifecycle(
        ctx, sandbox=_FakeSandbox(), adapter_url="http://127.0.0.1:9000", finalize_session=_finalize
    )
    assert res.status is SessionStatus.SUCCEEDED
    assert res.trace_path is not None
    assert read_normalized_trace(res.trace_path)["turns"][0]["request_messages"] == req_msgs

    # Resume succeeds cleanly while media intact
    resumed = try_resume_checkpoint(ctx)
    assert resumed is not None and resumed.resumed is True

    # Corrupting a media file invalidates checkpoint verification
    media_files = list((out_dir / "media").iterdir())
    assert len(media_files) == 1
    media_files[0].write_bytes(b"corrupted")
    ckpt = json.loads((out_dir / "checkpoint.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="failed integrity verification"):
        verify_checkpoint_artifacts(out_dir, ckpt["artifact_hashes"], normalized_trace=ckpt["normalized_trace"])
    assert try_resume_checkpoint(ctx) is None

    # Failed bundle revokes per-sample eligibility
    commit_failed_bundle(out_dir, exclusion_reason="media_corrupt")
    sample_doc = json.loads((out_dir / "samples/sample-000000.json").read_text(encoding="utf-8"))
    assert sample_doc["source"]["eligible"] is False


_MCP_SAMPLE = {
    "s_stdio": {"transport": "stdio", "command": "npx", "args": ["-y", "srv"], "env": {"K": "V"}, "timeout_sec": 30},
    "s_http": {
        "transport": "streamable-http",
        "url": "https://mcp.example/v1",
        "headers": {"Auth": "tok"},
        "timeout_sec": 45,
    },
    "s_sse": {"transport": "sse", "url": "https://mcp.example/sse", "headers": {"X": "1"}, "timeout_sec": 60},
}


@pytest.mark.parametrize(
    ("module_name", "fn_name", "expected"),
    [
        (
            "venus.harnesses.claude_code",
            "_claude_mcp_servers",
            {
                "s_stdio": {"type": "stdio", "command": "npx", "args": ["-y", "srv"], "env": {"K": "V"}},
                "s_http": {"type": "http", "url": "https://mcp.example/v1", "headers": {"Auth": "tok"}},
                "s_sse": {"type": "sse", "url": "https://mcp.example/sse", "headers": {"X": "1"}},
            },
        ),
        (
            "venus.harnesses.cline_cli",
            "_cline_mcp_servers",
            {
                "s_stdio": {
                    "type": "stdio",
                    "command": "npx",
                    "args": ["-y", "srv"],
                    "env": {"K": "V"},
                    "disabled": False,
                    "timeout": 30.0,
                },
                "s_http": {
                    "type": "streamableHttp",
                    "url": "https://mcp.example/v1",
                    "headers": {"Auth": "tok"},
                    "disabled": False,
                    "timeout": 45.0,
                },
                "s_sse": {
                    "type": "sse",
                    "url": "https://mcp.example/sse",
                    "headers": {"X": "1"},
                    "disabled": False,
                    "timeout": 60.0,
                },
            },
        ),
        (
            "venus.harnesses.gemini_cli",
            "_gemini_mcp_servers",
            {
                "s_stdio": {"command": "npx", "args": ["-y", "srv"], "env": {"K": "V"}, "timeout": 30000},
                "s_http": {"httpUrl": "https://mcp.example/v1", "headers": {"Auth": "tok"}, "timeout": 45000},
                "s_sse": {"url": "https://mcp.example/sse", "type": "sse", "headers": {"X": "1"}, "timeout": 60000},
            },
        ),
        (
            "venus.harnesses.hermes",
            "_hermes_mcp_servers",
            {
                "s_stdio": {"command": "npx", "args": ["-y", "srv"], "env": {"K": "V"}, "timeout": 30.0},
                "s_http": {
                    "url": "https://mcp.example/v1",
                    "transport": "http",
                    "headers": {"Auth": "tok"},
                    "timeout": 45.0,
                },
                "s_sse": {
                    "url": "https://mcp.example/sse",
                    "transport": "sse",
                    "headers": {"X": "1"},
                    "timeout": 60.0,
                },
            },
        ),
        (
            "venus.harnesses.kimi_cli",
            "_kimi_mcp_servers",
            {
                "s_stdio": {
                    "transport": "stdio",
                    "command": "npx",
                    "args": ["-y", "srv"],
                    "env": {"K": "V"},
                    "toolTimeoutMs": 30000,
                },
                "s_http": {
                    "transport": "http",
                    "url": "https://mcp.example/v1",
                    "headers": {"Auth": "tok"},
                    "toolTimeoutMs": 45000,
                },
                "s_sse": {
                    "transport": "http",
                    "url": "https://mcp.example/sse",
                    "headers": {"X": "1"},
                    "toolTimeoutMs": 60000,
                },
            },
        ),
        (
            "venus.harnesses.openclaw",
            "_openclaw_mcp_servers",
            {
                "s_stdio": {
                    "transport": "stdio",
                    "command": "npx",
                    "args": ["-y", "srv"],
                    "env": {"K": "V"},
                    "timeout": 30.0,
                },
                "s_http": {
                    "transport": "streamable-http",
                    "url": "https://mcp.example/v1",
                    "headers": {"Auth": "tok"},
                    "timeout": 45.0,
                },
                "s_sse": {
                    "transport": "sse",
                    "url": "https://mcp.example/sse",
                    "headers": {"X": "1"},
                    "timeout": 60.0,
                },
            },
        ),
        (
            "venus.harnesses.qwen_coder",
            "_qwen_mcp_servers",
            {
                "s_stdio": {"command": "npx", "args": ["-y", "srv"], "env": {"K": "V"}, "timeout": 30000},
                "s_http": {"httpUrl": "https://mcp.example/v1", "headers": {"Auth": "tok"}, "timeout": 45000},
                "s_sse": {"url": "https://mcp.example/sse", "headers": {"X": "1"}, "timeout": 60000},
            },
        ),
        (
            "venus.harnesses.mimo",
            "format_local_remote_mcp_servers",
            {
                "s_stdio": {
                    "type": "local",
                    "command": ["npx", "-y", "srv"],
                    "environment": {"K": "V"},
                    "timeout": 30000,
                },
                "s_http": {
                    "type": "remote",
                    "url": "https://mcp.example/v1",
                    "headers": {"Auth": "tok"},
                    "timeout": 45000,
                },
                "s_sse": {"type": "remote", "url": "https://mcp.example/sse", "headers": {"X": "1"}, "timeout": 60000},
            },
        ),
        (
            "venus.harnesses.opencode",
            "format_local_remote_mcp_servers",
            {
                "s_stdio": {
                    "type": "local",
                    "command": ["npx", "-y", "srv"],
                    "environment": {"K": "V"},
                    "timeout": 30000,
                },
                "s_http": {
                    "type": "remote",
                    "url": "https://mcp.example/v1",
                    "headers": {"Auth": "tok"},
                    "timeout": 45000,
                },
                "s_sse": {"type": "remote", "url": "https://mcp.example/sse", "headers": {"X": "1"}, "timeout": 60000},
            },
        ),
    ],
)
def test_all_nine_adapter_mcp_serializers_match_golden_wire_formats(
    module_name: str, fn_name: str, expected: dict
) -> None:
    import importlib

    fn = getattr(importlib.import_module(module_name), fn_name)
    assert fn(_MCP_SAMPLE) == expected


def test_mcp_formatter_rejects_unnormalized_transport_or_null_timeout() -> None:
    from venus.harnesses.base_assets import McpDialect, format_mcp_servers

    dialect = McpDialect(timeout_key="timeout", timeout_unit="sec")
    with pytest.raises(ValueError, match="invalid transport"):
        format_mcp_servers({"bad": {"url": "https://x"}}, dialect)
    with pytest.raises(ValueError, match="timeout_sec=None"):
        format_mcp_servers({"bad": {"transport": "sse", "url": "https://x", "timeout_sec": None}}, dialect)


def test_shared_helpers_insight_bridge_and_cluster_label_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from venus._insight import RuntimeEventCategory, RuntimeEventPhase, emit_runtime_event
    from venus.harness.session_config import validate_session_options
    from venus.harnesses.base_assets import deep_merge
    from venus.sandbox.network_policy import ensure_network_policy_cluster_label

    emit_runtime_event(RuntimeEventCategory.INFRA, "unit_probe", RuntimeEventPhase.INSTANT, step=1)
    assert deep_merge({"a": {"x": 1}, "b": 2}, {"a": {"y": 3}, "c": 4}) == {"a": {"x": 1, "y": 3}, "b": 2, "c": 4}

    assert ensure_network_policy_cluster_label({"cluster": "hk-1"}) == "hk-1"
    monkeypatch.setenv("VENUS_NETWORK_POLICY_CLUSTER_LABEL", "custom.io/cluster")
    assert ensure_network_policy_cluster_label({"custom.io/cluster": "hk-2"}) == "hk-2"
    with pytest.raises(ValueError, match="cluster"):
        ensure_network_policy_cluster_label({})

    validate_session_options(
        {
            "sandbox": {
                "provider": "tcloud",
                "labels": {"cluster": "hk-1"},
                "network_policy": {"mode": "offline"},
            }
        },
        harness_name="codex",
    )


@pytest.mark.asyncio
async def test_claude_binary_install_passes_paths_via_argv_and_npm_has_no_hardcoded_mirror(monkeypatch) -> None:
    from venus.harnesses import base_assets
    from venus.harnesses import claude_code_install_from_binary as cc_mod

    seen_cmds: list[str] = []

    class _FakeSandbox:
        async def exec(self, command: str, **_kwargs):
            seen_cmds.append(command)
            return (0, "", "")

    monkeypatch.setattr(cc_mod, "execution_kwargs", lambda: {"install_file": "/opt/o'reilly/claude.tgz"})
    h = cc_mod.ClaudeCodeInstallFromBinaryHarness()
    sb = _FakeSandbox()
    await h.install_cli(sb)
    assert seen_cmds
    assert "sys.argv[1], sys.argv[2]" in seen_cmds[0]
    assert "shutil.copyfile('$install_file'" not in seen_cmds[0]
    assert "shutil.copyfile('$install_dir" not in seen_cmds[0]

    monkeypatch.delenv("VENUS_NPM_REGISTRY", raising=False)
    monkeypatch.delenv("NPM_CONFIG_REGISTRY", raising=False)
    monkeypatch.setattr(base_assets, "_cached_npm_tarball", lambda *_a, **_k: None)
    monkeypatch.setattr(base_assets, "_preinstalled_cli_matches", lambda *_a, **_k: _async_val(False))
    monkeypatch.setattr(base_assets, "_install_node_prerequisites", lambda *_a, **_k: _async_val(None))
    captured: list[str] = []

    async def _fake_exec_and_wait(_sb, *, cmd: str, **_kwargs):
        captured.append(cmd)
        return (0, "ok")

    monkeypatch.setattr(base_assets, "exec_and_wait", _fake_exec_and_wait)
    await base_assets.install_npm_package(sb, registry_package="@example/cli", check_cmd="true")
    assert captured and "npmmirror" not in captured[0] and "npm config set registry" not in captured[0]

    monkeypatch.setenv("VENUS_NPM_REGISTRY", "https://registry.example.org")
    await base_assets.install_npm_package(sb, registry_package="@example/cli", check_cmd="true")
    assert "npm config set registry https://registry.example.org" in captured[1]


async def _async_val(val):
    return val


@pytest.mark.asyncio
async def test_harness_context_model_label_and_run_agent_env_propagation() -> None:
    from venus.harness.base import BaseHarness, HarnessContext, run_agent
    from venus.sandbox.local import LocalSandbox

    ctx_default = HarnessContext(workdir="/workspace", session_id="s1", adapter_url="http://127.0.0.1:9")
    assert ctx_default.model_label == "slime-actor"

    ctx_model = HarnessContext(workdir="/workspace", session_id="s1", adapter_url="http://127.0.0.1:9", model="qwen3")
    assert ctx_model.model_label == "qwen3"

    seen: dict = {}

    class _ProbeHarness(BaseHarness):
        name = "probe"

        async def launch_and_wait(self, sb, ctx, prompt, time_budget_sec):
            del sb, prompt, time_budget_sec
            seen["ctx"] = ctx
            return 0

    async with LocalSandbox() as sb:
        rc = await _ProbeHarness().run(
            sb,
            workdir="/workspace",
            session_id="s1",
            adapter_url="http://127.0.0.1:9",
            time_budget_sec=30,
            prompt="hi",
            model_label="custom-label",
            api_key="k1",
            extra_env={"FOO": "bar"},
        )
        assert rc == 0
        assert seen["ctx"].model_label == "custom-label"
        assert seen["ctx"].api_key == "k1"
        assert seen["ctx"].extra_env == {"FOO": "bar"}

        # Env vars MUST propagate into commands after `set -o pipefail;`
        rc2 = await run_agent(
            sb,
            workdir="/workspace",
            start_cmd='set -o pipefail; test "$AGENT_TOKEN" = "abc 123"',
            env={"AGENT_TOKEN": "abc 123"},
            time_budget_sec=30,
            runtime_dir=str(sb.root / "logs" / "harness-runtime"),
        )
        assert rc2 == 0

        with pytest.raises(ValueError, match="Invalid environment variable name"):
            await run_agent(sb, workdir="/workspace", start_cmd="true", env={"BAD;KEY": "1"})


@pytest.mark.asyncio
async def test_verifier_nonce_framing_scoring_hidden_files_and_lifecycle_adapter(tmp_path: Path) -> None:
    import re

    from venus.harness.task_codec import BusinessTask
    from venus.harness.verifier import BusinessVerifier, _hidden_files

    class _NonceSandbox:
        def __init__(self, reply_fn) -> None:
            self.reply_fn = reply_fn
            self.calls = 0

        async def exec(self, command: str, **kwargs):
            del kwargs
            self.calls += 1
            match = re.search(r"__VENUS_REWARD_BEGIN_([0-9a-f]+):", command)
            nonce = match.group(1) if match else ""
            return self.reply_fn(self.calls, nonce, command)

        async def download_dir(self, remote_dir: str, local_dir: Path):
            del remote_dir
            local_dir.mkdir(parents=True, exist_ok=True)
            return local_dir

    # Banner pollution without nonce fails loudly instead of awarding fallback 1.0
    sb_banner = _NonceSandbox(lambda _n, _nonce, _cmd: (0, "Welcome to Ubuntu!\n", ""))
    with pytest.raises(RuntimeError, match="reward content was lost"):
        await _read_reward(sb_banner, fallback=1.0)

    # Exec failure (code != 0) retries and fails loudly instead of awarding fallback
    sb_err = _NonceSandbox(lambda _n, _nonce, _cmd: (1, "", "exec error"))
    with pytest.raises(RuntimeError, match="reward content was lost"):
        await _read_reward(sb_err, fallback=1.0)

    # Valid missing frame returns fallback
    sb_missing = _NonceSandbox(
        lambda _n, nonce, _cmd: (
            0,
            f"MOTD\n__VENUS_REWARD_BEGIN_{nonce}:missing__\n__VENUS_REWARD_END_{nonce}__\n",
            "",
        )
    )
    reward, info = await _read_reward(sb_missing, fallback=1.0)
    assert reward == 1.0 and info["reward_source"] == "exit_code"

    # Explicit boolean reward=false -> 0.0; metadata exit_code=1 not averaged in
    sb_bool = _NonceSandbox(
        lambda _n, nonce, _cmd: (
            0,
            f'__VENUS_REWARD_BEGIN_{nonce}:json__\n{{"reward": false, "exit_code": 1}}\n__VENUS_REWARD_END_{nonce}__\n',
            "",
        )
    )
    reward_b, _ = await _read_reward(sb_bool, fallback=1.0)
    assert reward_b == 0.0

    sb_meta = _NonceSandbox(
        lambda _n, nonce, _cmd: (
            0,
            f'__VENUS_REWARD_BEGIN_{nonce}:json__\n{{"passed": false, "exit_code": 1}}\n__VENUS_REWARD_END_{nonce}__\n',
            "",
        )
    )
    reward_m, _ = await _read_reward(sb_meta, fallback=1.0)
    assert reward_m == 0.0

    # NaN rejected
    sb_nan = _NonceSandbox(
        lambda _n, nonce, _cmd: (0, f"__VENUS_REWARD_BEGIN_{nonce}:text__\nNaN\n__VENUS_REWARD_END_{nonce}__\n", "")
    )
    with pytest.raises(RuntimeError, match="finite"):
        await _read_reward(sb_nan, fallback=1.0)

    # Hidden files path traversal rejected
    with pytest.raises(ValueError, match="unsafe verifier hidden_files destination"):
        _hidden_files({"hidden_files": [{"source": "/tmp/a", "destination": "../etc/passwd"}]})
    with pytest.raises(ValueError, match="unsafe verifier hidden_files destination"):
        _hidden_files({"hidden_files": [{"source": "/tmp/a", "destination": "/etc/passwd"}]})

    # reward.txt=0 with exit code 0 sets passed=False, and verify() adapter works!
    def _zero_reward_reply(_n: int, nonce: str, cmd: str):
        if "__VENUS_REWARD_BEGIN_" in cmd:
            return (0, f"__VENUS_REWARD_BEGIN_{nonce}:text__\n0\n__VENUS_REWARD_END_{nonce}__\n", "")
        return (0, "ran", "")

    verifier = BusinessVerifier(lambda **_k: None)
    task = BusinessTask(
        task_id="t1",
        instruction="x",
        harness="codex",
        session={"workdir": "/custom/work", "verifier": {"name": "command", "kwargs": {"argv": ["true"]}}},
    )
    res = await verifier.evaluate_business(task, tmp_path / "art", live_sandbox=_NonceSandbox(_zero_reward_reply))
    assert res.reward == 0.0 and res.passed is False and res.status == "failed"

    res_via_verify = await verifier.verify(
        _NonceSandbox(_zero_reward_reply),
        workdir="/custom/work",
        kwargs={"argv": ["true"]},
        session_artifact_root=tmp_path / "art2",
    )
    assert res_via_verify.reward == 0.0 and res_via_verify.passed is False


@pytest.mark.asyncio
async def test_lifecycle_multiturn_messages_resume_guards_nonzero_exit_and_cancel(tmp_path: Path) -> None:
    import asyncio

    from venus.harness.lifecycle import _proxy_messages, verify_trace_media

    rec = RecordedSession(
        session_id="s-mt",
        turns=[
            RecordedTurn(
                turn_id="t1",
                request_messages=[{"role": "user", "content": "hi"}],
                tools=[],
                response_message={"role": "assistant", "content": "calling tool"},
                finish_reason="tool_calls",
            ),
            RecordedTurn(
                turn_id="t2",
                request_messages=[
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "calling tool"},
                    {"role": "tool", "content": "tool-output"},
                ],
                tools=[],
                response_message={"role": "assistant", "content": "final"},
                finish_reason="stop",
            ),
        ],
    )
    msgs = _proxy_messages(rec)
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "assistant"]
    assert msgs[2]["content"] == "tool-output"

    # verify_checkpoint_artifacts rejects path traversal
    with pytest.raises(ValueError, match="escapes bundle root"):
        verify_checkpoint_artifacts(tmp_path, {"../outside.txt": "deadbeef"})

    # verify_trace_media catches dangling media ref absent from manifest
    trace_file = tmp_path / "trace" / "normalized-trace.json"
    trace_file.parent.mkdir(parents=True, exist_ok=True)
    dangling = {
        "schema_version": "venus.normalized-trace.v3",
        "pool": {},
        "turns": [
            {
                "request_messages": [
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": media_ref("a" * 64)}}]}
                ]
            }
        ],
        "media": {},
    }
    trace_file.write_text(json.dumps(dangling), encoding="utf-8")
    with pytest.raises(ValueError, match="missing media"):
        verify_trace_media(tmp_path, "trace/normalized-trace.json")

    class _NoopSandbox:
        sandbox_id = "sb-nz"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

    class _FailExitHarness:
        async def run(self, sb, **kwargs) -> int:
            del sb, kwargs
            return 2

    async def _fin() -> SessionMaterialization:
        slc = TrajectorySlice(
            branch_id="b0",
            segment_index=0,
            messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "partial"}],
            trainable_message_indices=[1],
            turn_ids=["t1"],
            token_evidence=[None],
        )
        return SessionMaterialization(recorded_session=rec, trajectory_slices=[slc])

    # Non-zero exit must NOT be marked SUCCEEDED or eligible=True
    nz_dir = tmp_path / "nz"
    ctx_nz = LifecycleContext(
        task_id="task-nz", session_id="s-nz", output_dir=nz_dir, harness=_FailExitHarness(), prompt="hi"
    )
    res_nz = await run_lifecycle(
        ctx_nz, sandbox=_NoopSandbox(), adapter_url="http://127.0.0.1:9", finalize_session=_fin
    )
    assert res_nz.status is SessionStatus.TOOL_ERROR
    sample_doc = json.loads((nz_dir / "samples" / "sample-000000.json").read_text(encoding="utf-8"))
    assert sample_doc["source"]["eligible"] is False
    assert try_resume_checkpoint(ctx_nz) is None

    # CancelledError must revoke samples and re-raise
    cancel_dir = tmp_path / "cancel"
    (cancel_dir / "samples").mkdir(parents=True, exist_ok=True)
    (cancel_dir / "samples" / "sample-000000.json").write_text(
        json.dumps({"source": {"eligible": True}}), encoding="utf-8"
    )

    class _CancelHarness:
        async def run(self, sb, **kwargs) -> int:
            del sb, kwargs
            raise asyncio.CancelledError()

    ctx_cancel = LifecycleContext(
        task_id="task-c", session_id="s-c", output_dir=cancel_dir, harness=_CancelHarness(), prompt="hi"
    )
    with pytest.raises(asyncio.CancelledError):
        await run_lifecycle(ctx_cancel, sandbox=_NoopSandbox(), adapter_url="http://127.0.0.1:9")
    revoked = json.loads((cancel_dir / "samples" / "sample-000000.json").read_text(encoding="utf-8"))
    assert revoked["source"]["eligible"] is False and revoked["source"]["exclusion_reason"] == "cancelled"


def test_sft_marker_leaks_all_schemas_atomic_write_and_trace_sibling_cleanup(tmp_path: Path) -> None:
    from venus.harness.sft import ProxyContentLeak, proxy_marker_leaks, write_normalized_trace

    assert proxy_marker_leaks({"tools": [{"name": "unavailable_bash"}]}) == ["tool name 'unavailable_bash'"]
    assert proxy_marker_leaks(
        {"messages": [{"role": "assistant", "content": [{"type": "tool_use", "name": "unavailable_search"}]}]}
    ) == ["tool name 'unavailable_search'"]
    assert proxy_marker_leaks({"input": [{"type": "function_call", "name": "unavailable_exec"}]}) == [
        "tool name 'unavailable_exec'"
    ]
    assert proxy_marker_leaks({"system": "hello <|venus-probe|>"}) == ["<|venus-"]

    # Slice 2 leak must prevent writing slice 0
    s0 = TrajectorySlice(
        "b0", 0, [{"role": "user", "content": "ok"}, {"role": "assistant", "content": "ok"}], [1], ["t1"], [None]
    )
    s1 = TrajectorySlice(
        "b1",
        0,
        [{"role": "user", "content": "bad <|venus-x|>"}, {"role": "assistant", "content": "x"}],
        [1],
        ["t2"],
        [None],
    )
    sdir = tmp_path / "samples"
    with pytest.raises(ProxyContentLeak):
        write_sft_samples([s0, s1], sdir)
    assert not list(sdir.glob("sample-*.json"))

    # Stale sample pruning on re-run with fewer slices
    write_sft_samples([s0, s0], sdir)
    assert len(list(sdir.glob("sample-*.json"))) == 2
    write_sft_samples([s0], sdir)
    assert [p.name for p in sdir.glob("sample-*.json")] == ["sample-000000.json"]

    # Stale uncompressed .json removed when writing .json.xz
    rec = RecordedSession(session_id="s-xz", turns=[])
    raw_trace = tmp_path / "trace" / "normalized-trace.json"
    xz_trace = tmp_path / "trace" / "normalized-trace.json.xz"
    write_normalized_trace(rec, raw_trace, compression=None)
    assert raw_trace.is_file()
    write_normalized_trace(rec, xz_trace, compression="xz")
    assert xz_trace.is_file() and not raw_trace.exists()


@pytest.mark.asyncio
async def test_tool_runtime_installer_executor_builtins_events_and_contracts(tmp_path: Path) -> None:
    import asyncio

    from venus.harness.tool_runtime import (
        NativeToolContext,
        ToolExecutor,
        ToolIdempotency,
        ToolInvocation,
        ToolPolicy,
        ToolState,
        UnknownToolOutcomeError,
        execute_bash,
        preview,
    )
    from venus.harness.tool_runtime.installer import install_tool_runtime

    # Contracts reject NaN and bool
    with pytest.raises(ValueError):
        ToolPolicy(timeout_sec=float("nan"))
    with pytest.raises(ValueError):
        ToolPolicy(max_attempts=True)  # type: ignore[arg-type]

    # Events preview redacts non-JSON fallback repr
    class _Opaque:
        def __repr__(self) -> str:
            return "Opaque(api_key=sk-supersecret123456)"

    assert "sk-supersecret123456" not in preview(_Opaque())
    assert "[REDACTED]" in preview(_Opaque())

    # Installer targets venus/harness/tool_runtime with chmod a+rX
    written: list[str] = []
    execs: list[str] = []

    class _InstallSb:
        async def exec(self, cmd: str, **_kwargs):
            execs.append(cmd)
            return 0, "", ""

        async def write_file(self, path: str, content: str, **_kwargs):
            del content
            written.append(path)

    await install_tool_runtime(_InstallSb())
    assert any(p.endswith("/venus/harness/__init__.py") for p in written)
    assert any(p.endswith("/venus/harness/tool_runtime/executor.py") for p in written)
    assert any("chmod -R a+rX" in c and "import venus.harness.tool_runtime" in c for c in execs)

    # Executor: propagate UnknownToolOutcomeError, async callable instance, backoff cancel WAL
    events: list[dict] = []

    class _ListSink:
        def emit(self, ev):
            events.append(dict(ev))

    executor = ToolExecutor(_ListSink())

    class _AsyncCallable:
        async def __call__(self) -> str:
            return "async-callable-ok"

    res_ac = await executor.execute(ToolInvocation(tool_name="ac"), _AsyncCallable())
    assert res_ac.state is ToolState.SUCCEEDED and res_ac.output == "async-callable-ok"

    def _unknown():
        raise UnknownToolOutcomeError("severed")

    with pytest.raises(UnknownToolOutcomeError):
        await executor.execute(
            ToolInvocation(tool_name="u", policy=ToolPolicy(propagate_exceptions=True)),
            _unknown,
        )

    def _flaky():
        raise RuntimeError("transient")

    task = asyncio.create_task(
        executor.execute(
            ToolInvocation(
                tool_name="flaky",
                policy=ToolPolicy(max_attempts=3, backoff_sec=10.0, idempotency=ToolIdempotency.READ_ONLY),
            ),
            _flaky,
        )
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert any(e["tool_name"] == "flaky" and e["state"] == ToolState.CANCELLED.value for e in events)

    # execute_bash rejects non-string command and bounds large stdout
    ctx = NativeToolContext(workdir=str(tmp_path))
    with pytest.raises(ValueError):
        await execute_bash(ctx, {"command": None})
    big = await execute_bash(ctx, {"command": "python3 -c 'print(\"x\" * 400000)'"})
    assert big.exit_code == 0 and len(big.stdout or "") <= 100_000


def test_session_task_codec_session_config_and_fanout_fixes(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from venus.harness.fanout import FanoutPlan, FanoutState, load_state, save_state
    from venus.harness.session import SessionOutput, SessionStatus, run_sessions
    from venus.harness.session_config import validate_session_options
    from venus.harness.task import HarnessTarget, Task
    from venus.harness.task_codec import BusinessTask, resolve_task_session, session_execution_semantics

    plan = FanoutPlan("sid-1", Task("t1", "do it"), HarnessTarget("codex"), 0, 1)
    # bool score and bad metrics are isolated per-session
    res_bool, res_bad_metric = run_sessions(
        [plan, plan],
        lambda p: (
            SessionOutput(messages=({"role": "assistant", "content": "ok"},), score=True)  # type: ignore[arg-type]
            if p is plan
            else SessionOutput(messages=({"role": "assistant", "content": "ok"},), score=1.0)
        ),
    )
    assert res_bool.status is SessionStatus.VERIFIER_ERROR
    (res_m,) = run_sessions(
        [plan],
        lambda _p: SessionOutput(messages=({"role": "assistant", "content": "ok"},), score=1.0, metrics={"x": "bad"}),  # type: ignore[arg-type]
    )
    assert res_m.status is SessionStatus.VERIFIER_ERROR

    # session_config detects normalized duplicate mount targets
    with pytest.raises(ValueError, match="unique"):
        validate_session_options(
            {
                "sandbox": {
                    "provider": "tcloud",
                    "storage": {
                        "name": "vol",
                        "mounts": [
                            {"source": "a", "target": "/mnt/data"},
                            {"source": "b", "target": "/mnt//data/"},
                        ],
                    },
                }
            },
            harness_name="codex",
        )

    # task_codec includes network_policy in session_execution_semantics and merges runtime.sandbox before compile
    sample = SimpleNamespace(metadata={"venus": {"task_id": "t1", "instruction": "hi", "harness": "codex"}})
    args = SimpleNamespace(
        venus_config={
            "runtime": {"sandbox": {"provider": "tcloud", "max_concurrency": 4}},
            "harness": {
                "name": "codex",
                "sandbox": {
                    "storage": {"name": "vol", "mounts": [{"source": "s", "target": "/data"}]},
                    "network_policy": {"mode": "offline"},
                },
            },
        }
    )
    _, _, session = resolve_task_session(sample, args)
    assert session["sandbox"]["provider"] == "tcloud" and session["sandbox"]["max_concurrency"] == 4
    bt = BusinessTask("t1", "hi", "codex", session=session)
    sem = session_execution_semantics(bt)
    assert "network_policy" in sem["sandbox"]

    # fanout atomic save/load
    st_path = tmp_path / "fanout.json"
    st = FanoutState(fingerprint="abc", completed_session_ids=frozenset({"sid-1"}))
    save_state(st, st_path)
    assert load_state(st_path) == st


@pytest.mark.asyncio
async def test_harnesses_security_and_shell_fixes(monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses
    import subprocess
    import sys
    import types

    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib

    stub_pydantic = types.ModuleType("pydantic")
    stub_pydantic.BaseModel = type("BaseModel", (), {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pydantic", stub_pydantic)
    stub_stirrup = types.ModuleType("stirrup")
    stub_stirrup.Agent = object  # type: ignore[attr-defined]
    stub_stirrup_clients = types.ModuleType("stirrup.clients")
    stub_stirrup_clients.OpenResponsesClient = object  # type: ignore[attr-defined]
    stub_stirrup_tools = types.ModuleType("stirrup.tools")
    stub_stirrup_tools.LocalCodeExecToolProvider = type("LocalCodeExecToolProvider", (), {})  # type: ignore[attr-defined]
    stub_stirrup_tools.default_tools = lambda: []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "stirrup", stub_stirrup)
    monkeypatch.setitem(sys.modules, "stirrup.clients", stub_stirrup_clients)
    monkeypatch.setitem(sys.modules, "stirrup.tools", stub_stirrup_tools)

    from venus.harness.base import HarnessContext
    from venus.harnesses import (
        base_assets,
        claude_code,
        codex,
        mini_swe_agent_runner,
        opencode,
        pi,
        stirrup_runner,
        swe_agent,
        trae_agent,
        vibe,
    )

    # _node_setup_command: no head -1 SIGPIPE, and _python_index_environment includes PIP_BREAK_SYSTEM_PACKAGES
    node_cmd = base_assets._node_setup_command("22.23.3")
    assert "head -1" not in node_cmd and "awk" in node_cmd
    assert base_assets._python_index_environment()["PIP_BREAK_SYSTEM_PACKAGES"] == "1"

    class _RecSb:
        def __init__(self) -> None:
            self.files: dict[str, str] = {}
            self.cmds: list[str] = []

        async def exec(self, cmd: str, **_kwargs):
            self.cmds.append(cmd)
            return 0, "", ""

        async def write_file(self, path: str, content, **_kwargs):
            self.files[path] = str(content)

    # Codex and Vibe produce valid TOML even with quotes/newlines in model & kwargs
    evil_ctx = HarnessContext(
        workdir="/workspace",
        session_id="s1",
        adapter_url='http://127.0.0.1:9/a"b',
        model_label='m"\n[injected]\nx=1',
        kwargs={"reasoning_effort": 'high"\nfoo=1', "thinking": 'high"\nbar=2'},
    )
    sb_codex = _RecSb()
    monkeypatch.setattr(codex, "configured_mcp_servers", lambda: {})
    monkeypatch.setattr(codex, "upload_skill_sources", lambda *_a, **_k: _async_val(None))
    await codex.CodexHarness().write_config(sb_codex, evil_ctx)  # type: ignore[arg-type]
    parsed_codex = tomllib.loads(sb_codex.files["/home/agent/.codex/config.toml"])
    assert "injected" not in parsed_codex and parsed_codex["model"] == evil_ctx.model_label

    sb_vibe = _RecSb()
    monkeypatch.setattr(vibe, "configured_mcp_servers", lambda: {})
    monkeypatch.setattr(vibe, "upload_skill_sources", lambda *_a, **_k: _async_val(None))
    await vibe.VibeHarness().write_config(sb_vibe, evil_ctx)  # type: ignore[arg-type]
    parsed_vibe = tomllib.loads(sb_vibe.files["/home/agent/.vibe/config.toml"])
    assert "injected" not in parsed_vibe

    # Trae rejects remote MCP and passes `--` before prompt
    with pytest.raises(ValueError, match="does not support"):
        trae_agent._trae_config(evil_ctx, {"r": {"transport": "sse", "url": "https://x"}})
    assert '"--", prompt' in trae_agent._SKILL_LAUNCHER

    # SweAgent groups post-&& block with { ...; }
    swe_cmds: list[str] = []

    async def _cap_exec_and_wait(_sb, *, cmd: str, **_kwargs):
        swe_cmds.append(cmd)
        return 0, ""

    monkeypatch.setattr(swe_agent, "exec_and_wait", _cap_exec_and_wait)
    monkeypatch.setattr(swe_agent, "configured_mcp_servers", lambda: {})
    await swe_agent.SweAgentHarness().launch_and_wait(
        _RecSb(), HarnessContext(workdir="/workspace", session_id="s1", adapter_url="http://127.0.0.1:9"), "fix", 60  # type: ignore[arg-type]
    )
    assert "&& { " in swe_cmds[0] and swe_cmds[0].rstrip().endswith("; }")

    # Pi uses `--` before prompt and awk (exits 0 under pipefail when all lines filtered)
    pi_cmds: list[str] = []

    async def _cap_run_agent(_sb, *, start_cmd: str, **_kwargs):
        pi_cmds.append(start_cmd)
        return 0

    monkeypatch.setattr(pi, "run_agent", _cap_run_agent)
    await pi.PiHarness().launch_and_wait(
        _RecSb(), HarnessContext(workdir="/workspace", session_id="s1", adapter_url="http://127.0.0.1:9"), "-my prompt", 60  # type: ignore[arg-type]
    )
    assert "-- '-my prompt'" in pi_cmds[0] and "grep -v" not in pi_cmds[0] and "awk" in pi_cmds[0]
    proc = subprocess.run(
        [
            "bash",
            "-o",
            "pipefail",
            "-c",
            'printf \'{"type":"message_update"}\\n\' | awk \'index($0, "\\"type\\":\\"message_update\\"") == 0\'',
        ],
        check=False,
        capture_output=True,
    )
    assert proc.returncode == 0 and proc.stdout == b""

    # ClaudeCode stdin writes to control dir instead of workdir
    cc_sb = _RecSb()
    monkeypatch.setattr(claude_code, "run_agent", _cap_run_agent)
    await claude_code.ClaudeCodeHarness().launch_and_wait(
        cc_sb,
        HarnessContext(workdir="/workspace", session_id="s1", adapter_url="http://127.0.0.1:9", kwargs={"prompt_transport": "stdin"}),  # type: ignore[arg-type]
        "hello",
        60,
    )
    assert not any(k.startswith("/workspace/") for k in cc_sb.files)
    assert any(k.startswith("/tmp/venus-harness/") for k in cc_sb.files)

    # OpenCode uses BusyBox-compatible timeout -s TERM -k 5
    oc_cmds: list[str] = []

    async def _cap_oc(_sb, *, start_cmd: str, **_kwargs):
        oc_cmds.append(start_cmd)
        return 0

    monkeypatch.setattr(opencode, "run_agent", _cap_oc)
    await opencode.OpenCodeHarness().launch_and_wait(
        _RecSb(), HarnessContext(workdir="/workspace", session_id="s1", adapter_url="http://127.0.0.1:9"), "hi", 60  # type: ignore[arg-type]
    )
    assert "timeout -s TERM -k 5 60 " in oc_cmds[0] and "grep -q" not in oc_cmds[0]

    # stirrup_runner._jsonable recurses into dataclasses
    @dataclasses.dataclass
    class _Nested:
        p: Path

    assert stirrup_runner._jsonable(_Nested(Path("/tmp/x"))) == {"p": "/tmp/x"}

    # mini_swe_agent_runner handles malformed MCP tool names gracefully
    assert mini_swe_agent_runner._call({}, "mcp__bad", "{}").startswith("[error]")
    assert mini_swe_agent_runner._call({}, "mcp__srv__tool", "[1,2]").startswith("[error]")
