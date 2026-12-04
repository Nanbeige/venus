"""Unit tests for venus.agent multimodal media store, v3 trace codec, and session handling."""

from __future__ import annotations

import base64
import copy
import json
import os
from array import array
from pathlib import Path

import pytest

from venus.agent.media_store import (
    MEDIA_REF_PREFIX,
    MediaBlob,
    SessionMediaStore,
    blob_resolver,
    collect_media_refs,
    file_resolver,
    media_manifest,
    media_ref,
    replace_media_refs,
    write_media_files,
)
from venus.agent.trace_codec import (
    SFT_SAMPLE_SCHEMA_V1,
    SFT_SAMPLE_SCHEMA_V2,
    TRACE_SCHEMA_V2,
    TRACE_SCHEMA_V3,
    decode_sft_sample,
    decode_trace,
    encode_trace,
)
from venus.agent.trace_paths import read_normalized_trace, read_sft_sample

pytestmark = pytest.mark.unit


def _make_png_data_uri(seed_bytes: bytes) -> str:
    raw = b"\x89PNG\r\n\x1a\n" + seed_bytes
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def test_media_store_intern_dedup_and_non_destructive_blobs(tmp_path: Path) -> None:
    uri = _make_png_data_uri(b"A" * 5000)
    bare = uri.split(",", 1)[1]
    store = SessionMediaStore()
    msg_a = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]}
    msg_b = {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": bare}}]}

    snap = copy.deepcopy([msg_a, msg_b])
    store.intern(snap, "s1")
    ref_a = snap[0]["content"][0]["image_url"]["url"]
    ref_b = snap[1]["content"][0]["source"]["data"]
    assert ref_a.startswith(MEDIA_REF_PREFIX)
    assert ref_b.startswith(MEDIA_REF_PREFIX)
    assert ref_a != ref_b  # different original string form

    # Non-destructive snapshot lets two callers both read blobs before drop()
    blobs1 = store.blobs("s1")
    blobs2 = store.blobs("s1")
    assert blobs1.keys() == blobs2.keys()
    assert len(blobs1) == 2

    # Same underlying decoded bytes -> written once to disk
    media_dir = tmp_path / "media"
    names = write_media_files(blobs1, media_dir)
    assert len(set(names.values())) == 1
    assert list(media_dir.iterdir())[0].suffix == ".png"

    # Round-trip lossless expansion
    restored = replace_media_refs(snap, blob_resolver(blobs1))
    assert restored == [msg_a, msg_b]

    store.drop("s1")
    assert store.blobs("s1") == {}
    assert store.session_bytes("s1") == 0


def test_scoped_media_refs_ignore_literal_media_uri_in_plain_text() -> None:
    """Plain text or tool args containing media://sha256/<64hex> literals must not fail."""
    fake_ref = media_ref("a" * 64)
    payload = {
        "messages": [
            {"role": "user", "content": fake_ref},
            {"role": "assistant", "content": [{"type": "text", "text": fake_ref}]},
            {"role": "tool", "content": fake_ref},
        ]
    }
    assert collect_media_refs(payload, scoped=True) == set()
    # Unscoped scan still sees it if explicitly requested
    assert collect_media_refs(payload, scoped=False) == {"a" * 64}


def test_session_media_store_respects_memory_cap() -> None:
    """Keep oversized payloads inline when max_session_bytes would be exceeded."""
    uri1 = _make_png_data_uri(b"1" * 5000)
    uri2 = _make_png_data_uri(b"2" * 5000)
    store = SessionMediaStore(max_session_bytes=6000)
    msgs = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri1}}]},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri2}}]},
    ]
    store.intern(msgs, "s-cap")
    assert msgs[0]["content"][0]["image_url"]["url"].startswith(MEDIA_REF_PREFIX)
    assert msgs[1]["content"][0]["image_url"]["url"] == uri2  # kept inline past cap


def test_file_resolver_blocks_path_traversal(tmp_path: Path) -> None:
    """file_resolver rejects paths escaping the bundle root."""
    bundle = tmp_path / "bundle"
    trace_dir = bundle / "trace"
    trace_dir.mkdir(parents=True)
    secret = tmp_path / "outside.bin"
    secret.write_bytes(b"secret")
    digest = MediaBlob.from_string(base64.b64encode(b"secret").decode("ascii")).digest
    manifest = {digest: {"path": "../../outside.bin", "encoding": "base64", "bytes": 6}}
    resolver = file_resolver(manifest, trace_dir, allowed_root=bundle)
    with pytest.raises(ValueError, match="escapes allowed bundle directory"):
        resolver(digest)


def test_trace_codec_v3_lossless_roundtrip_and_empty_media_guard(tmp_path: Path) -> None:
    """v3 encodes/decodes losslessly and fails when media={} hides media references."""
    uri = _make_png_data_uri(os.urandom(5000))
    store = SessionMediaStore()
    tools = [{"type": "function", "function": {"name": "inspect", "description": "x" * 300}}]
    t1_msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]}]
    t2_msgs = [*t1_msgs, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]

    v2_original = {
        "schema_version": TRACE_SCHEMA_V2,
        "session_id": "s-rt",
        "metadata": {},
        "turns": [
            {"turn_id": "1", "request_messages": copy.deepcopy(t1_msgs), "tools": tools},
            {"turn_id": "2", "request_messages": copy.deepcopy(t2_msgs), "tools": tools},
        ],
        "provider_failures": [],
        "unmatched_provider_calls": [],
    }
    v2_interned = copy.deepcopy(v2_original)
    store.intern(v2_interned["turns"][0]["request_messages"], "s-rt")
    store.intern(v2_interned["turns"][1]["request_messages"], "s-rt")

    blobs = store.blobs("s-rt")
    trace_dir = tmp_path / "trace"
    media_dir = tmp_path / "media"
    trace_dir.mkdir()
    names = write_media_files(blobs, media_dir)
    manifest = media_manifest(blobs, None, media_dir=media_dir, names=names, relative_to=trace_dir)

    v3 = encode_trace(v2_interned, media=manifest)
    assert v3["schema_version"] == TRACE_SCHEMA_V3
    # Turn 2 keeps Turn 1's message prefix by delta
    assert v3["turns"][1]["request_messages"]["keep"] == 1
    assert len(v3["turns"][1]["request_messages"]["add"]) == 2

    trace_file = trace_dir / "normalized-trace.json"
    trace_file.write_text(json.dumps(v3), encoding="utf-8")
    decoded = read_normalized_trace(trace_file)
    assert decoded == v2_original

    # Regression #3: tampered empty media manifest must NOT silently return unresolved refs
    tampered = copy.deepcopy(v3)
    tampered["media"] = {}
    with pytest.raises(ValueError, match="missing from the media manifest"):
        decode_trace(tampered, base_dir=trace_dir, resolve_media=True)

    # SFT sample v2 -> v1 decoding
    sample_dir = tmp_path / "samples"
    sample_dir.mkdir()
    sample_manifest = media_manifest(blobs, None, media_dir=media_dir, names=names, relative_to=sample_dir)
    sample_v2 = {
        "schema_version": SFT_SAMPLE_SCHEMA_V2,
        "messages": v2_interned["turns"][0]["request_messages"],
        "media": sample_manifest,
    }
    sample_file = sample_dir / "sample-000000.json"
    sample_file.write_text(json.dumps(sample_v2), encoding="utf-8")
    decoded_sample = read_sft_sample(sample_file)
    assert decoded_sample["schema_version"] == SFT_SAMPLE_SCHEMA_V1
    assert decoded_sample["messages"] == t1_msgs
    assert decode_sft_sample(sample_v2, base_dir=sample_dir, resolve_media=False) == sample_v2


def test_compact_int_array_prompt_ids_equality_and_concatenation() -> None:
    """Verify `_CompactIntArray` prompt_ids supports direct equality and list concatenation without `list()` copies."""
    pytest.importorskip("torch")
    from slime.agent.trajectory import TurnRecord, _CompactIntArray

    t1 = TurnRecord(prompt_ids=[10, 20, 30], output_ids=[40, 50], finish_reason="stop")
    t2 = TurnRecord(prompt_ids=array("i", [10, 20, 30]), output_ids=[40, 50], finish_reason="stop")
    t3 = TurnRecord(prompt_ids=[10, 20, 99], output_ids=[40, 50], finish_reason="stop")
    assert isinstance(t1.prompt_ids, _CompactIntArray)
    assert t1.prompt_ids == t2.prompt_ids
    assert not (t1.prompt_ids != t2.prompt_ids)
    assert t1.prompt_ids != t3.prompt_ids
    assert t1.prompt_ids == [10, 20, 30]
    spliced = t1.prompt_ids + t1.output_ids + [60, 70]
    assert isinstance(spliced, list)
    assert spliced == [10, 20, 30, 40, 50, 60, 70]


def test_venus_session_mixin_and_thin_slime_adapter_boundary() -> None:
    """slime/agent/adapters/common.py must stay free of venus.* imports; VenusSessionMixin owns recording."""
    import logging
    from types import SimpleNamespace

    from venus.agent import VenusSessionMixin

    common_src = (Path(__file__).resolve().parent.parent / "slime/agent/adapters/common.py").read_text(
        encoding="utf-8"
    )
    assert "from venus." not in common_src
    assert "import venus" not in common_src

    class _StubBase:
        logger = logging.getLogger("stub")
        log_prefix = "stub"

        def __init__(self, *, tokenizer, sglang_url, client_max_size=64 * 1024 * 1024, **_kwargs):
            self.store = {}
            self.closed = set()
            self._sid_turn_count = {}
            self.tokenizer = tokenizer
            self.sglang_url = sglang_url
            self.client_max_size = client_max_size
            self.manager = SimpleNamespace(iter_branch_chains=lambda _sid: [], drop_session=lambda _sid: None)

        def open_session(self, sid: str, **_kwargs):
            self.store[sid] = SimpleNamespace()

        async def shutdown_session(self, sid: str, **_kwargs):
            self._tombstone_session(sid)

        async def drop_session(self, sid: str, **_kwargs):
            self.store.pop(sid, None)

    class _VenusStubAdapter(VenusSessionMixin, _StubBase):
        pass

    adapter = _VenusStubAdapter(tokenizer=object(), sglang_url="http://stub", strict_sessions=True)
    adapter.open_session("s1")
    uri = _make_png_data_uri(b"A" * 5000)
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]}]
    recorded = adapter._on_turn_recorded(
        sid="s1",
        request_id="req-1",
        translated=msgs,
        tools_schema=None,
        reply=SimpleNamespace(manager_message={"role": "assistant", "content": "hello"}),
        finish_reason="stop",
        usage={"prompt_tokens": 5, "completion_tokens": 2},
        turn=None,
        session=adapter.store["s1"],
    )
    assert recorded is not None
    assert recorded[0]["content"][0]["image_url"]["url"].startswith(MEDIA_REF_PREFIX)
    assert adapter.last_assistant_text("s1") == "hello"

    class _AnthropicStyleBase(_StubBase):
        def _session_error(self, status: int, message: str) -> dict[str, object]:
            return {"type": "error", "status": status, "message": message}

    class _VenusAnthropicStub(VenusSessionMixin, _AnthropicStyleBase):
        pass

    anth = _VenusAnthropicStub(tokenizer=object(), sglang_url="http://stub", strict_sessions=True)
    assert anth._session_error(401, "nope") == {"type": "error", "status": 401, "message": "nope"}


@pytest.mark.asyncio
async def test_venus_concrete_adapters_wire_catalog_strict_sessions_backend_and_materialize() -> None:
    """Real aiohttp TestClient round-trip on VenusOpenAIAdapter & VenusAnthropicAdapter via catalog."""
    pytest.importorskip("torch")
    from aiohttp.test_utils import TestClient, TestServer

    from slime.agent.adapters import AnthropicAdapter, BaseAdapter, OpenAIAdapter, ResponsesAdapter
    from slime.agent.parsing import ParsedModelOutput
    from venus.agent import ModelTurnResult, VenusSessionMixin
    from venus.agent.adapters import VenusAnthropicAdapter, VenusOpenAIAdapter, VenusResponsesAdapter
    from venus.harness.spec import builtin_registry

    # Catalog & registry resolve concrete Venus adapters combining VenusSessionMixin + Slime adapters.
    reg = builtin_registry()
    assert reg.resolve("aider").adapter_cls is VenusOpenAIAdapter
    assert reg.resolve("claude-code").adapter_cls is VenusAnthropicAdapter
    assert reg.resolve("codex").adapter_cls is VenusResponsesAdapter
    assert reg.resolve("gemini-cli").adapter_cls is None
    assert issubclass(VenusOpenAIAdapter, (VenusSessionMixin, OpenAIAdapter, BaseAdapter))
    assert issubclass(VenusAnthropicAdapter, (VenusSessionMixin, AnthropicAdapter, BaseAdapter))
    assert issubclass(VenusResponsesAdapter, (VenusSessionMixin, ResponsesAdapter, BaseAdapter))

    # Plain upstream adapter keeps tokenizer & sglang_url required and 64 MiB default body limit.
    with pytest.raises(TypeError):
        OpenAIAdapter()  # type: ignore[call-arg]
    plain = OpenAIAdapter(tokenizer=object(), sglang_url="http://unused")
    assert plain.app._client_max_size == 64 * 1024 * 1024

    class _FakeBackend:
        async def generate(self, *, request_id, session_id, messages, tools, body, session):
            del request_id, session_id, messages, tools, body, session
            parsed = ParsedModelOutput(text="venus-ok", reasoning=None, tool_uses=[])
            return ModelTurnResult(
                parsed=parsed,
                finish_reason="stop",
                input_tokens=4,
                output_tokens=2,
                usage={"prompt_tokens": 4, "completion_tokens": 2},
                token_evidence=None,
            )

    # 1. VenusOpenAIAdapter with strict_sessions=True and backend= (no tokenizer required, 128 MiB limit)
    oai = VenusOpenAIAdapter(backend=_FakeBackend(), strict_sessions=True)
    assert oai.app._client_max_size == 128 * 1024 * 1024
    oai.open_session("s-open")
    async with TestClient(TestServer(oai.app)) as client:
        # Unknown session -> 401 OpenAI error payload
        resp = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer s-unknown"},
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status == 401
        err = await resp.json()
        assert err["error"]["code"] == "invalid_api_key"

        # Open session -> 200, turn recorded
        resp = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer s-open"},
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status == 200
        data = await resp.json()
        assert data["choices"][0]["message"]["content"] == "venus-ok"
        assert oai.last_assistant_text("s-open") == "venus-ok"

        # Finalize via materialize_session -> closed session returns 410
        mat = await oai.materialize_session("s-open")
        assert len(mat.recorded_session.turns) == 1
        assert mat.recorded_session.turns[0].response_message["content"] == "venus-ok"

        resp = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer s-open"},
            json={"model": "m", "messages": [{"role": "user", "content": "after"}]},
        )
        assert resp.status == 410
        assert (await resp.json())["error"]["code"] == "session_closed"

    # 2. VenusAnthropicAdapter preserves Anthropic error JSON on strict 401/410
    anth = VenusAnthropicAdapter(backend=_FakeBackend(), strict_sessions=True)
    anth.open_session("a-open")
    async with TestClient(TestServer(anth.app)) as client:
        resp = await client.post(
            "/v1/messages",
            headers={"x-api-key": "a-unknown"},
            json={"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status == 401
        err = await resp.json()
        assert err["type"] == "error" and err["error"]["type"] == "authentication_error"

        resp = await client.post(
            "/v1/messages",
            headers={"x-api-key": "a-open"},
            json={"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status == 200
        await anth.materialize_session("a-open")
        resp = await client.post(
            "/v1/messages",
            headers={"x-api-key": "a-open"},
            json={"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "again"}]},
        )
        assert resp.status == 410
        err = await resp.json()
        assert err["type"] == "error" and err["error"]["type"] == "not_found_error"

    # 2b. VenusResponsesAdapter (/v1/responses) enforces strict 401/200/410, recording, and TypeError without backend
    with pytest.raises(TypeError):
        VenusResponsesAdapter()
    responses = VenusResponsesAdapter(backend=_FakeBackend(), strict_sessions=True)
    responses.open_session("r-open")
    async with TestClient(TestServer(responses.app)) as client:
        resp = await client.post(
            "/v1/responses",
            headers={"Authorization": "Bearer r-unknown"},
            json={"model": "m", "input": "hi"},
        )
        assert resp.status == 401

        resp = await client.post(
            "/v1/responses",
            headers={"Authorization": "Bearer r-open"},
            json={"model": "m", "input": "hi"},
        )
        assert resp.status == 200
        assert responses.last_assistant_text("r-open") == "venus-ok"

        mat = await responses.materialize_session("r-open")
        assert len(mat.recorded_session.turns) == 1
        assert mat.recorded_session.turns[0].response_message["content"] == "venus-ok"

        resp = await client.post(
            "/v1/responses",
            headers={"Authorization": "Bearer r-open"},
            json={"model": "m", "input": "after"},
        )
        assert resp.status == 410

    # 3. Non-strict VenusOpenAIAdapter returns 503 after close
    nonstrict = VenusOpenAIAdapter(backend=_FakeBackend(), strict_sessions=False)
    await nonstrict.shutdown_session("ns-1")
    async with TestClient(TestServer(nonstrict.app)) as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer ns-1"},
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status == 503


def test_trajectory_manager_native_dict_routing_and_zero_venus_coupling() -> None:
    """Verify native dict== routing, no digest cache, and zero venus.* imports in trajectory.py."""
    pytest.importorskip("torch")
    import time

    from slime.agent.trajectory import MessageNode, TrajectoryManager, TurnRecord

    traj_src = (Path(__file__).resolve().parent.parent / "slime/agent/trajectory.py").read_text(encoding="utf-8")
    assert "venus" not in traj_src.lower()
    assert "_canonical_message_identity" not in traj_src
    assert "_message_identity_digest" not in traj_src
    assert not hasattr(MessageNode, "identity")
    assert not isinstance(getattr(MessageNode, "message", None), property)

    mgr = TrajectoryManager()
    history: list[dict[str, object]] = []
    t0 = time.perf_counter()
    for step in range(40):
        user_msg = {"role": "user", "content": f"turn-{step}:" + ("x" * 2048)}
        asst_msg = {"role": "assistant", "content": f"reply-{step}:" + ("y" * 1024)}
        prompt = [*history, user_msg]
        mgr.record_turn(
            "perf-sid",
            turn=TurnRecord(prompt_ids=[1, 2, step], output_ids=[10, 11], finish_reason="stop"),
            prompt_messages=prompt,
            response_message=asst_msg,
            metadata={"sid": "perf-sid", "turn_id": f"t-{step}"},
        )
        history = [*prompt, asst_msg]
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    chains = mgr.iter_branch_chains("perf-sid")
    assert len(chains) == 1
    assert len(chains[0]) == 80

    # Branching from root produces a second chain without disturbing the first.
    mgr.record_turn(
        "perf-sid",
        turn=TurnRecord(prompt_ids=[9, 9], output_ids=[12], finish_reason="stop"),
        prompt_messages=[{"role": "user", "content": "alt-branch"}],
        response_message={"role": "assistant", "content": "alt-reply"},
        metadata={"sid": "perf-sid", "turn_id": "t-alt"},
    )
    assert len(mgr.iter_branch_chains("perf-sid")) == 2


def test_compact_int_array_zero_copy_eq_and_sequence_contract() -> None:
    """_CompactIntArray.__eq__ short-circuits without tolist() copies and satisfies Sequence[int]."""
    pytest.importorskip("torch")
    import pickle
    from collections.abc import Sequence

    from slime.agent.trajectory import _CompactIntArray

    class _NoCopyArray(_CompactIntArray):
        def tolist(self):
            raise AssertionError("_CompactIntArray.__eq__ must not copy via tolist()")

    arr = _NoCopyArray([10, 20, 30, 40])
    assert isinstance(arr, Sequence)
    assert arr == [10, 20, 30, 40]
    assert [10, 20, 30, 40] == arr
    assert not (arr == [99, 20, 30, 40])
    assert arr != [99, 20, 30, 40]
    assert not (arr == [10, 20])
    assert not (arr == [10, "bad", 30, 40])

    plain = _CompactIntArray([1, 2, 3])
    assert pickle.loads(pickle.dumps(plain)) == [1, 2, 3]
    assert copy.deepcopy(plain) == [1, 2, 3]
    assert json.dumps(list(plain)) == "[1, 2, 3]"


@pytest.mark.asyncio
async def test_materialize_session_preserves_tools_synthesizes_slices_and_dedups_prompt_prefixes() -> None:
    """materialize_session keeps tools, synthesizes tokenizer-free slices, and dedups prompt_prefixes."""
    pytest.importorskip("torch")
    from aiohttp.test_utils import TestClient, TestServer

    from slime.agent.parsing import ParsedModelOutput
    from slime.agent.trajectory import TurnRecord
    from venus.agent import ModelTurnResult
    from venus.agent.adapters import VenusOpenAIAdapter

    tool_a = {
        "type": "function",
        "function": {"name": "search", "description": "find docs", "parameters": {"type": "object", "properties": {}}},
    }
    tool_b = {
        "type": "function",
        "function": {"name": "calc", "description": "compute", "parameters": {"type": "object", "properties": {}}},
    }

    # Part A: tokenizer-free backend (token_evidence=None) with multi-turn + branched/reset history
    class _TextBackend:
        def __init__(self) -> None:
            self.replies = ["a1", "a2", "sub_a"]

        async def generate(self, *, request_id, session_id, messages, tools, body, session):
            del request_id, session_id, messages, tools, body, session
            text = self.replies.pop(0)
            return ModelTurnResult(
                parsed=ParsedModelOutput(text=text, reasoning=None, tool_uses=[]),
                finish_reason="stop",
                input_tokens=5,
                output_tokens=2,
                usage={"prompt_tokens": 5, "completion_tokens": 2},
                token_evidence=None,
            )

    ext_adapter = VenusOpenAIAdapter(backend=_TextBackend(), strict_sessions=True)
    ext_adapter.open_session("s-ext")
    async with TestClient(TestServer(ext_adapter.app)) as client:
        r1 = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer s-ext"},
            json={"model": "m", "messages": [{"role": "user", "content": "q1"}], "tools": [tool_a]},
        )
        assert r1.status == 200
        r2 = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer s-ext"},
            json={
                "model": "m",
                "messages": [
                    {"role": "user", "content": "q1"},
                    {"role": "assistant", "content": "a1"},
                    {"role": "user", "content": "q2"},
                ],
                "tools": [tool_a],
            },
        )
        assert r2.status == 200
        r3 = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer s-ext"},
            json={
                "model": "m",
                "messages": [{"role": "system", "content": "sub"}, {"role": "user", "content": "sub_q"}],
                "tools": [tool_b],
            },
        )
        assert r3.status == 200

    mat_ext = await ext_adapter.materialize_session("s-ext")
    assert len(mat_ext.recorded_session.turns) == 3
    assert len(mat_ext.trajectory_slices) == 2
    main_slice, sub_slice = mat_ext.trajectory_slices
    assert [m["content"] for m in main_slice.messages] == ["q1", "a1", "q2", "a2"]
    assert main_slice.trainable_message_indices == [1, 3]
    assert len(main_slice.turn_ids) == 2
    assert main_slice.token_evidence == [None, None]
    assert main_slice.tools == [tool_a]
    assert [m["content"] for m in sub_slice.messages] == ["sub", "sub_q", "sub_a"]
    assert sub_slice.trainable_message_indices == [2]
    assert len(sub_slice.turn_ids) == 1
    assert sub_slice.tools == [tool_b]

    # Part B: TrajectoryManager-backed backend (TurnRecord present) preserves tools & deduplicates prompt_prefixes
    class _TokenBackend:
        async def generate(self, *, request_id, session_id, messages, tools, body, session):
            del request_id, session_id, messages, tools, body, session
            return ModelTurnResult(
                parsed=ParsedModelOutput(text="tok-reply", reasoning=None, tool_uses=[]),
                finish_reason="stop",
                input_tokens=3,
                output_tokens=2,
                usage={"prompt_tokens": 3, "completion_tokens": 2},
                token_evidence=TurnRecord(
                    prompt_ids=[1, 2, 3],
                    output_ids=[4, 5],
                    finish_reason="stop",
                    output_log_probs=[-0.1, -0.2],
                ),
            )

    class _MultimodalVenusOpenAIAdapter(VenusOpenAIAdapter):
        def _translate(self, body):
            _, tools_schema = super()._translate(body)
            return copy.deepcopy(body.get("messages") or []), tools_schema

    uri = _make_png_data_uri(b"P" * 5000)
    tok_adapter = _MultimodalVenusOpenAIAdapter(backend=_TokenBackend(), strict_sessions=True)
    tok_adapter.open_session("s-tok")
    async with TestClient(TestServer(tok_adapter.app)) as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer s-tok"},
            json={
                "model": "m",
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]}],
                "tools": [tool_a],
            },
        )
        assert resp.status == 200
        # common.py must store deduplicated recorded_messages in prompt_prefixes (not raw base64 translated)
        prefix_msgs = tok_adapter.store["s-tok"].prompt_prefixes[0].messages
        stored_url = prefix_msgs[0]["content"][0]["image_url"]["url"]
        assert stored_url.startswith(MEDIA_REF_PREFIX)

    mat_tok = await tok_adapter.materialize_session("s-tok")
    assert len(mat_tok.trajectory_slices) == 1
    slc = mat_tok.trajectory_slices[0]
    assert slc.tools == [tool_a]
    assert slc.trainable_message_indices == [1]
    assert slc.token_evidence[0] is not None


@pytest.mark.asyncio
async def test_anthropic_session_error_moved_out_of_upstream_slime() -> None:
    """Upstream slime/agent/adapters/anthropic.py has no _session_error; VenusAnthropicAdapter owns it."""
    pytest.importorskip("torch")
    from slime.agent.adapters.anthropic import AnthropicAdapter
    from venus.agent.adapters import VenusAnthropicAdapter

    upstream_src = (Path(__file__).resolve().parent.parent / "slime/agent/adapters/anthropic.py").read_text(
        encoding="utf-8"
    )
    assert "def _session_error" not in upstream_src
    assert not hasattr(AnthropicAdapter, "_session_error")
    assert hasattr(VenusAnthropicAdapter, "_session_error")

    adapter = VenusAnthropicAdapter(backend=object(), strict_sessions=True)
    resp_401 = adapter._session_error(401, "bad key")
    resp_410 = adapter._session_error(410, "closed")
    assert resp_401.status == 401
    assert json.loads(resp_401.text) == {
        "type": "error",
        "error": {"type": "authentication_error", "message": "bad key"},
    }
    assert resp_410.status == 410
    assert json.loads(resp_410.text) == {
        "type": "error",
        "error": {"type": "not_found_error", "message": "closed"},
    }


@pytest.mark.asyncio
async def test_pre_auth_before_json_and_nonstrict_closed_session_never_resurrects() -> None:
    """Header auth rejects before request.json() and non-strict closed sessions never resurrect."""
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from aiohttp.test_utils import TestClient, TestServer

    from slime.agent.parsing import ParsedModelOutput
    from venus.agent import ModelTurnResult
    from venus.agent.adapters import VenusAnthropicAdapter, VenusOpenAIAdapter

    class _OkBackend:
        async def generate(self, *, request_id, session_id, messages, tools, body, session):
            del request_id, session_id, messages, tools, body, session
            return ModelTurnResult(
                parsed=ParsedModelOutput(text="ok", reasoning=None, tool_uses=[]),
                finish_reason="stop",
                input_tokens=2,
                output_tokens=1,
                usage={"prompt_tokens": 2, "completion_tokens": 1},
                token_evidence=None,
            )

    # 1. Invalid JSON body with unknown/closed Bearer or x-api-key MUST return 401/410 (never parse body).
    oai = VenusOpenAIAdapter(backend=_OkBackend(), strict_sessions=True)
    oai.open_session("s-body")
    oai.open_session("s-closed")
    await oai.shutdown_session("s-closed")
    async with TestClient(TestServer(oai.app)) as client:
        r_unk = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer s-unknown", "Content-Type": "application/json"},
            data=b"<<<INVALID JSON>>>",
        )
        assert r_unk.status == 401

        r_closed = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer s-closed", "Content-Type": "application/json"},
            data=b"<<<INVALID JSON>>>",
        )
        assert r_closed.status == 410

        # Body-derived session ID still works when no Authorization header is sent.
        r_body_ok = await client.post(
            "/v1/chat/completions",
            json={"model": "m", "user": "s-body", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_body_ok.status == 200
        r_body_unk = await client.post(
            "/v1/chat/completions",
            json={"model": "m", "user": "s-body-missing", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_body_unk.status == 401

    anth = VenusAnthropicAdapter(backend=_OkBackend(), strict_sessions=True)
    anth.open_session("a-closed")
    await anth.shutdown_session("a-closed")
    async with TestClient(TestServer(anth.app)) as client:
        r_a_unk = await client.post(
            "/v1/messages",
            headers={"x-api-key": "a-unknown", "Content-Type": "application/json"},
            data=b"<<<INVALID JSON>>>",
        )
        assert r_a_unk.status == 401
        r_a_closed = await client.post(
            "/v1/messages",
            headers={"x-api-key": "a-closed", "Content-Type": "application/json"},
            data=b"<<<INVALID JSON>>>",
        )
        assert r_a_closed.status == 410

    # 2. Non-strict closed session must NOT be resurrected by _session_still_open or _on_turn_recorded.
    nonstrict = VenusOpenAIAdapter(backend=_OkBackend(), strict_sessions=False)
    sess_obj = object()
    await nonstrict.shutdown_session("ns-closed")
    assert nonstrict._session_still_open("ns-closed", sess_obj) is False
    uri = _make_png_data_uri(b"R" * 5000)
    res = nonstrict._on_turn_recorded(
        sid="ns-closed",
        request_id="req-late",
        translated=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]}],
        tools_schema=[],
        reply=SimpleNamespace(manager_message={"role": "assistant", "content": "late"}),
        finish_reason="stop",
        usage={},
        turn=None,
        session=sess_obj,
    )
    assert res is None
    assert "ns-closed" not in nonstrict.sessions
    assert nonstrict.media_store.blobs("ns-closed") == {}


def test_venus_session_mixin_thread_safety_stress() -> None:
    """Concurrent cross-thread open/_refuse/_tombstone/_on_turn_recorded is lock-safe."""
    import logging
    import threading
    from types import SimpleNamespace

    from venus.agent import VenusSessionMixin

    class _StubBase:
        logger = logging.getLogger("stress")
        log_prefix = "stress"

        def __init__(self, **_kwargs):
            self.store = {}
            self.closed = set()
            self._sid_turn_count = {}
            self.max_turns_per_sid = 1000
            self.manager = SimpleNamespace(iter_branch_chains=lambda _sid: [], drop_session=lambda _sid: None)

        def open_session(self, sid: str, **_kwargs):
            if sid in self.store:
                raise ValueError("dup")
            self.store[sid] = SimpleNamespace(sid=sid)

        def _resolve_session(self, sid: str):
            return self.store.setdefault(sid, SimpleNamespace(sid=sid))

        def _check_turn_cap(self, sid: str):
            self._sid_turn_count[sid] = self._sid_turn_count.get(sid, 0) + 1
            return None

    class _StressAdapter(VenusSessionMixin, _StubBase):
        max_closed_sessions = 32

    adapter = _StressAdapter(tokenizer=object(), sglang_url="http://stub", strict_sessions=True)
    errors: list[BaseException] = []

    def _caller_worker(worker_id: int) -> None:
        try:
            for i in range(150):
                sid = f"w{worker_id}-s{i}"
                adapter.open_session(sid)
                adapter._tombstone_session(sid)
                with adapter._session_lock:
                    adapter.store.pop(sid, None)
                    adapter.sessions.pop(sid, None)
                    adapter._sid_turn_count.pop(sid, None)
        except BaseException as exc:  # pragma: no cover - failure reporting
            errors.append(exc)

    def _aiohttp_worker(worker_id: int) -> None:
        try:
            for i in range(150):
                sid = f"w{worker_id % 3}-s{i}"
                adapter._refuse_session(sid)
                resolved = adapter._resolve_session(sid)
                adapter._session_still_open(sid, resolved)
                adapter._check_turn_cap(sid)
                adapter.last_assistant_text(sid)
                adapter._on_turn_recorded(
                    sid=sid,
                    request_id=f"r-{i}",
                    translated=[{"role": "user", "content": "hi"}],
                    tools_schema=[],
                    reply=SimpleNamespace(manager_message={"role": "assistant", "content": "ok"}),
                    finish_reason="stop",
                    usage={},
                    turn=None,
                    session=resolved,
                )
        except BaseException as exc:  # pragma: no cover - failure reporting
            errors.append(exc)

    threads = [threading.Thread(target=_caller_worker, args=(w,)) for w in range(3)] + [
        threading.Thread(target=_aiohttp_worker, args=(w,)) for w in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert not errors, f"Concurrent session operations raised: {errors!r}"


def test_media_store_pool_response_gemini_system_outputs_and_path_validation(tmp_path: Path) -> None:
    """Verify explicit pool handling, response media, Gemini systemInstruction.parts, output unification, and path errors."""
    uri = _make_png_data_uri(b"M" * 5000)
    bare = uri.split(",", 1)[1]
    store = SessionMediaStore()

    # 1. No len(k)==32 heuristic mis-trigger outside "pool"
    non_pool = {
        "a" * 32: {"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]},
        "metadata": {"b" * 32: {"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]}},
    }
    snap_non_pool = copy.deepcopy(non_pool)
    store.intern(snap_non_pool, "s-nopool")
    assert snap_non_pool == non_pool
    assert store.blobs("s-nopool") == {}

    # Explicit "pool" key works regardless of pool key length
    with_pool = {"pool": {"k1": {"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]}}}
    store.intern(with_pool, "s-pool")
    assert with_pool["pool"]["k1"]["content"][0]["image_url"]["url"].startswith(MEDIA_REF_PREFIX)
    assert len(collect_media_refs(with_pool)) == 1

    # 2. response_message and provider.response model-generated images are interned and resolved
    resp_doc = {
        "turns": [
            {
                "response_message": {
                    "role": "assistant",
                    "content": [{"type": "image_url", "image_url": {"url": uri}}],
                },
                "provider": {
                    "response": {
                        "role": "assistant",
                        "content": [{"type": "image", "source": {"type": "base64", "data": bare}}],
                    }
                },
            }
        ]
    }
    resp_interned = copy.deepcopy(resp_doc)
    store.intern(resp_interned, "s-resp")
    assert resp_interned["turns"][0]["response_message"]["content"][0]["image_url"]["url"].startswith(MEDIA_REF_PREFIX)
    assert resp_interned["turns"][0]["provider"]["response"]["content"][0]["source"]["data"].startswith(
        MEDIA_REF_PREFIX
    )
    assert len(collect_media_refs(resp_interned)) == 2
    assert replace_media_refs(resp_interned, blob_resolver(store.blobs("s-resp"))) == resp_doc

    # 3. Gemini systemInstruction.parts symmetry across v2 and v3 pool roundtrip
    v2_gemini = {
        "schema_version": TRACE_SCHEMA_V2,
        "session_id": "s-gem",
        "metadata": {},
        "turns": [
            {
                "turn_id": "1",
                "request_messages": [{"role": "user", "content": "hi"}],
                "tools": [],
                "provider": {
                    "request": {
                        "systemInstruction": {
                            "parts": [
                                {"text": "x" * 300},
                                {"inlineData": {"mimeType": "image/png", "data": bare}},
                            ]
                        },
                        "contents": [{"role": "user", "parts": [{"text": "go"}]}],
                    }
                },
            }
        ],
        "provider_failures": [],
        "unmatched_provider_calls": [],
    }
    v2_gem_interned = copy.deepcopy(v2_gemini)
    store.intern(v2_gem_interned, "s-gem")
    gem_refs_v2 = collect_media_refs(v2_gem_interned)
    assert len(gem_refs_v2) == 1
    blobs_gem = store.blobs("s-gem")
    trace_dir = tmp_path / "trace"
    media_dir = tmp_path / "media"
    trace_dir.mkdir()
    names = write_media_files(blobs_gem, media_dir)
    manifest = media_manifest(blobs_gem, None, media_dir=media_dir, names=names, relative_to=trace_dir)
    v3_gem = encode_trace(v2_gem_interned, media=manifest)
    assert collect_media_refs(v3_gem) == gem_refs_v2
    assert decode_trace(v3_gem, base_dir=trace_dir, resolve_media=True) == v2_gemini

    # 4. Unified output-item predicate (_OUTPUT_ITEM_TYPES, call_id, tool_call_id)
    out_items = {
        "input": [
            {"type": "function_call_output", "output": [{"type": "image_url", "image_url": {"url": uri}}]},
            {"call_id": "c1", "output": [{"type": "image_url", "image_url": {"url": uri}}]},
            {"tool_call_id": "tc1", "output": [{"type": "image_url", "image_url": {"url": uri}}]},
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "function_call_output", "output": [{"type": "image_url", "image_url": {"url": uri}}]},
                    {"call_id": "c2", "output": [{"type": "image_url", "image_url": {"url": uri}}]},
                    {"tool_call_id": "tc2", "output": [{"type": "image_url", "image_url": {"url": uri}}]},
                ],
            }
        ],
    }
    out_interned = copy.deepcopy(out_items)
    store.intern(out_interned, "s-out")
    for entry in out_interned["input"]:
        assert entry["output"][0]["image_url"]["url"].startswith(MEDIA_REF_PREFIX)
    for part in out_interned["messages"][0]["content"]:
        assert part["output"][0]["image_url"]["url"].startswith(MEDIA_REF_PREFIX)
    assert len(collect_media_refs(out_interned)) == 1
    assert replace_media_refs(out_interned, blob_resolver(store.blobs("s-out"))) == out_items

    # 5. file_resolver defaults allowed_root to base_dir and raises ValueError on missing/dir path
    sibling = tmp_path / "sibling.bin"
    sibling.write_bytes(b"hello")
    dig = MediaBlob.from_string(base64.b64encode(b"hello").decode("ascii")).digest
    with pytest.raises(ValueError, match="escapes allowed bundle directory"):
        file_resolver({dig: {"path": "../sibling.bin", "encoding": "base64"}}, trace_dir)(dig)
    with pytest.raises(ValueError, match="missing a valid 'path'"):
        file_resolver({dig: {"encoding": "base64"}}, trace_dir)(dig)
    with pytest.raises(ValueError, match="points to a directory"):
        file_resolver({dig: {"path": ".", "encoding": "base64"}}, trace_dir)(dig)


def test_trace_codec_delta_keep_validation_json_chunks_cli_and_newer_trace_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify delta.keep bounds/type check, json_chunks CLI exactness, and newer-mtime trace selection."""
    from venus.agent.trace_codec import json_chunks
    from venus.agent.trace_codec import main as trace_codec_main
    from venus.agent.trace_paths import normalized_trace_path

    v2 = {
        "schema_version": TRACE_SCHEMA_V2,
        "session_id": "s-codec",
        "metadata": {"lang": "中文"},
        "turns": [
            {"turn_id": "1", "request_messages": [{"role": "user", "content": "one"}], "tools": []},
            {
                "turn_id": "2",
                "request_messages": [{"role": "user", "content": "one"}, {"role": "user", "content": "two"}],
                "tools": [],
            },
        ],
        "provider_failures": [],
        "unmatched_provider_calls": [],
    }
    v3 = encode_trace(v2)

    for bad_keep in (-1, 5, True, False, "1"):
        tampered = copy.deepcopy(v3)
        tampered["turns"][1]["request_messages"]["keep"] = bad_keep
        with pytest.raises(ValueError, match="invalid delta keep count"):
            decode_trace(tampered, resolve_media=False)

    # json_chunks matches json.dumps byte-for-byte across containers and CLI output
    sample_doc = {"a": [1, (2, 3), {}], "b": {"中文": True, "empty": []}, "c": {1: "intkey"}}
    assert "".join(json_chunks(sample_doc)) == json.dumps(sample_doc, ensure_ascii=False)

    trace_dir = tmp_path / "trace"
    trace_dir.mkdir()
    json_file = trace_dir / "normalized-trace.json"
    json_file.write_text(json.dumps(v3, ensure_ascii=False), encoding="utf-8")
    assert trace_codec_main([str(json_file)]) == 0
    captured = capsys.readouterr().out
    assert captured == json.dumps(v2, ensure_ascii=False) + "\n"

    # normalized_trace_path picks whichever of .json / .json.xz has newer mtime
    xz_file = trace_dir / "normalized-trace.json.xz"
    xz_file.write_bytes(b"placeholder")
    os.utime(json_file, (1_000_000, 1_000_000))
    os.utime(xz_file, (2_000_000, 2_000_000))
    assert normalized_trace_path(tmp_path) == xz_file
    os.utime(json_file, (3_000_000, 3_000_000))
    assert normalized_trace_path(tmp_path) == json_file
