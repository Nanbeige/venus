"""Unit tests for Venus modular OPD registry, arguments, and Slime hooks."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from venus.opd.arguments import add_venus_opd_arguments
from venus.opd.hooks import has_custom_opd_strategy

pytestmark = pytest.mark.unit


def test_venus_opd_cli_arguments_parse_defaults_and_json_configs() -> None:
    parser = argparse.ArgumentParser()
    add_venus_opd_arguments(parser)
    ns = parser.parse_args(
        [
            "--opd-objective",
            "gopd",
            "--opd-signal-source",
            "offline_cache",
            "--opd-strategy-config",
            '{"beta": 0.5}',
            "--opd-signal-config",
            '{"topk": 16}',
            "--opd-reward-clip",
            "5.0",
        ]
    )
    assert ns.opd_objective == "gopd"
    assert ns.opd_signal_source == "offline_cache"
    assert ns.opd_strategy_config == {"beta": 0.5}
    assert ns.opd_signal_config == {"topk": 16}
    assert ns.opd_reward_clip == 5.0


def test_has_custom_opd_strategy_respects_flags() -> None:
    assert has_custom_opd_strategy(argparse.Namespace(use_opd=False, opd_objective="gopd")) is False
    assert (
        has_custom_opd_strategy(argparse.Namespace(use_opd=True, opd_objective="vanilla", opd_strategy_path=None))
        is False
    )
    assert (
        has_custom_opd_strategy(argparse.Namespace(use_opd=True, opd_objective="gopd", opd_strategy_path=None)) is True
    )
    assert (
        has_custom_opd_strategy(argparse.Namespace(use_opd=True, opd_objective="vanilla", opd_strategy_path="pkg:fn"))
        is True
    )


def test_opd_registry_and_submodules_exist_and_compile() -> None:
    opd_root = Path(__file__).resolve().parent.parent / "venus" / "opd"
    py_files = sorted(opd_root.rglob("*.py"))
    assert len(py_files) >= 30
    for expected in ("registry.py", "contracts.py", "divergences.py", "strategy.py", "arguments.py", "hooks.py"):
        assert (opd_root / expected).is_file()
    for strat in ("vanilla.py", "gopd.py", "uni.py", "power.py", "tropd.py", "many_faces.py"):
        assert (opd_root / "strategies" / strat).is_file()
    for py_file in py_files:
        compile(py_file.read_text(encoding="utf-8"), str(py_file), "exec")


def test_vanilla_opd_without_strategy_path_skips_custom_hooks() -> None:
    from venus.opd.hooks import opd_extra_batch_keys, prepare_actor_opd_aux

    args = argparse.Namespace(use_opd=True, opd_objective="vanilla", opd_strategy_path=None)
    assert opd_extra_batch_keys(args) == []
    rollout_data: dict[str, object] = {}
    prepare_actor_opd_aux(args, rollout_data, device="cpu", slice_log_prob_with_cp=lambda x, *_: x)
    assert rollout_data == {}


def test_ropd_extract_json_objects_handles_fences_and_embedded_json() -> None:
    from venus.opd.recipes.ropd_core import extract_json_objects

    fenced = '```json\n{"schema_version": "v1", "ok": true}\n```'
    assert extract_json_objects(fenced, required_schema_version="v1") == [{"schema_version": "v1", "ok": True}]
    embedded = 'prefix {"schema_version": "old"} middle {"schema_version": "v1", "score": 1} suffix'
    assert extract_json_objects(embedded, required_schema_version="v1") == [{"schema_version": "v1", "score": 1}]


def test_opd_registry_resolves_all_documented_objectives_including_exopd() -> None:
    pytest.importorskip("torch")
    from venus.opd.registry import create_strategy, registered_objectives

    for name in (*registered_objectives(), "exopd", "many-faces"):
        strat = create_strategy(name)
        assert strat is not None
    assert type(create_strategy("exopd")) is type(create_strategy("gopd"))


def test_validate_venus_opd_args_rejects_unknown_objective_early() -> None:
    from venus.opd.arguments import validate_venus_opd_args

    validate_venus_opd_args(argparse.Namespace(use_opd=True, opd_objective="exopd", opd_strategy_path=None))
    with pytest.raises(ValueError, match="unknown Venus OPD objective"):
        validate_venus_opd_args(argparse.Namespace(use_opd=True, opd_objective="typo_obj", opd_strategy_path=None))


def test_venus_opd_arguments_import_and_validate_without_torch() -> None:
    import subprocess
    import sys

    probe = """
import argparse, sys
class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "slime", "megatron", "ray", "sglang"}:
            raise ImportError(f"blocked: {fullname}")
        return None
sys.meta_path.insert(0, _Blocker())
sys.path.insert(0, ".")
from venus.opd import add_venus_opd_arguments
from venus.opd.arguments import validate_venus_opd_args
p = argparse.ArgumentParser()
add_venus_opd_arguments(p)
ns = p.parse_args(["--opd-objective", "exopd"])
ns.use_opd = True
validate_venus_opd_args(ns)
ns_bad_topk = p.parse_args(["--opd-monitor-topk", "-1"])
ns_bad_topk.use_opd = True
try:
    validate_venus_opd_args(ns_bad_topk)
    raise SystemExit("expected ValueError for negative topk")
except ValueError as exc:
    assert "non-negative" in str(exc)
ns_mf = p.parse_args(["--opd-objective", "many_faces"])
ns_mf.use_opd = True
try:
    validate_venus_opd_args(ns_mf)
    raise SystemExit("expected ValueError for many_faces topk=0")
except ValueError as exc:
    assert "opd-monitor-topk" in str(exc)
"""
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run([sys.executable, "-I", "-c", probe], cwd=repo_root, capture_output=True, text=True)
    assert proc.returncode == 0, f"{proc.stderr}\n{proc.stdout}"


def test_validate_venus_opd_args_invokes_strategy_validation_and_topk_checks() -> None:
    pytest.importorskip("torch")
    from venus.opd.arguments import validate_venus_opd_args

    with pytest.raises(ValueError, match="opd-monitor-topk"):
        validate_venus_opd_args(
            argparse.Namespace(use_opd=True, opd_objective="many_faces", opd_strategy_path=None, opd_monitor_topk=0)
        )
    validate_venus_opd_args(
        argparse.Namespace(
            use_opd=True,
            opd_objective="many_faces",
            opd_signal_source="self_pi",
            opd_strategy_path=None,
            opd_monitor_topk=16,
        )
    )
    with pytest.raises(ValueError, match="reference.url"):
        validate_venus_opd_args(
            argparse.Namespace(
                use_opd=True,
                opd_objective="gopd",
                opd_signal_source="online_teacher",
                opd_strategy_config={"reward_scale": 2.0},
                opd_signal_config={},
                opd_strategy_path=None,
            )
        )


def test_dispatch_exopd_alias_lightning_evaluation_and_rubric_outcome() -> None:
    pytest.importorskip("torch")
    from venus.opd.recipes import dispatch

    exopd_args = argparse.Namespace(opd_objective="exopd", opd_signal_source="online_teacher")
    assert dispatch._objective(exopd_args) == "gopd"
    assert dispatch._signal_adapter(exopd_args) is dispatch.SIGNAL_ADAPTERS[("gopd", "online_teacher")]

    rubric_args = argparse.Namespace(opd_objective="vanilla", opd_signal_source="rubric")
    outcome_args = argparse.Namespace(opd_objective="vanilla", opd_signal_source="outcome")
    assert dispatch._signal_adapter(rubric_args) is dispatch.SIGNAL_ADAPTERS[("vanilla", "rubric")]
    assert dispatch._signal_adapter(outcome_args) is dispatch.SIGNAL_ADAPTERS[("vanilla", "outcome")]

    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="training only"):
        dispatch.lightning_generate_rollout(argparse.Namespace(), 0, None, evaluation=True)


def test_many_faces_teacher_input_ids_avoids_double_templating(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    import types

    from venus.opd.recipes import many_faces

    template_calls: list[list[dict[str, str]]] = []
    encode_calls: list[str] = []

    class _FakeTokenizer:
        bos_token = "<|bos|>"

        def apply_chat_template(self, messages, **kwargs):
            template_calls.append(messages)
            return [10, 11, 12]

        def encode(self, text, add_special_tokens=False):
            encode_calls.append(text)
            return [20, 21, 22]

    monkeypatch.setattr(many_faces, "_get_tokenizer", lambda _path: _FakeTokenizer())
    cfg = many_faces.ManyFacesConfig(
        enabled=True,
        pi_type=many_faces.PI_SHARED_RULE_CONCISE,
        pi_train_available=True,
        pi_test_available=False,
        topk_stop_gradient=True,
        zero_rl_reward=True,
        teacher_adaptation_stage="frozen_external",
        tokenizer_path="/fake",
        log_path="",
        manifest_path="",
        experiment_name="",
        topk=8,
    )

    # Case 1: raw chat messages in metadata take precedence over pre-templated prompt string.
    s_raw = types.SimpleNamespace(
        prompt="<|im_start|>user\nSolve 2+2<|im_end|>\n<|im_start|>assistant\n",
        metadata={"raw_prompt": [{"role": "user", "content": "Solve 2+2"}]},
        tokens=[1, 2, 3, 4, 5],
        response_length=2,
    )
    ids1, info1 = many_faces.teacher_input_ids(s_raw, cfg)
    assert ids1 == [10, 11, 12, 4, 5]
    assert len(template_calls) == 1
    assert template_calls[0][0]["role"] == "system"
    assert template_calls[0][1] == {"role": "user", "content": "Solve 2+2"}
    assert info1["teacher_prompt_mode"] == "chat_template_pi_context_plus_student_response"

    # Case 2: already-templated string without metadata raw messages must not be double-templated.
    template_calls.clear()
    encode_calls.clear()
    s_pre = types.SimpleNamespace(
        prompt="<|im_start|>user\nSolve 2+2<|im_end|>\n<|im_start|>assistant\n",
        metadata={},
        tokens=[1, 2, 3, 4, 5],
        response_length=2,
    )
    ids2, info2 = many_faces.teacher_input_ids(s_pre, cfg)
    assert ids2 == [20, 21, 22, 4, 5]
    assert template_calls == []
    assert any(
        text.startswith("<|im_start|>system\n") and text.count("<|im_start|>user") == 1 for text in encode_calls
    )
    assert info2["teacher_prompt_mode"] == "pretemplated_pi_context_plus_student_response"


def test_many_faces_signal_uses_canonical_dispatch_paths() -> None:
    src = (Path(__file__).resolve().parent.parent / "venus" / "opd" / "signals" / "many_faces.py").read_text(
        encoding="utf-8"
    )
    assert "venus.opd_dispatch" not in src
    assert "venus.opd.recipes.dispatch.reward_func" in src
    assert "venus.opd.recipes.dispatch.post_process_rewards" in src


def test_ropd_client_reuses_session_and_rejects_non_dict_and_defaults_builtin(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    import asyncio

    from venus.opd.recipes import ropd_client, ropd_rewards

    created_sessions: list[object] = []
    responses = [{"text": "first"}, {"text": "second"}, ["not-a-dict"]]

    class _FakeResp:
        status = 200

        def __init__(self, payload):
            self._payload = payload

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return self._payload

    class _FakeSession:
        def __init__(self, timeout=None):
            self.closed = False
            created_sessions.append(self)

        def post(self, url, json=None):
            return _FakeResp(responses.pop(0))

        async def close(self):
            self.closed = True

    monkeypatch.setattr(ropd_client.aiohttp, "ClientSession", _FakeSession)

    async def _run():
        client = ropd_client.SGLangTextClient(
            ropd_client.ROPDClientConfig(url="http://127.0.0.1:9/generate", retries=0)
        )
        assert await client.generate_text("p1", temperature=0.0, max_new_tokens=8) == "first"
        assert await client.generate_text("p2", temperature=0.0, max_new_tokens=8) == "second"
        assert len(created_sessions) == 1
        with pytest.raises(RuntimeError, match="JSON object"):
            await client.generate_text("p3", temperature=0.0, max_new_tokens=8)
        await client.close()
        assert created_sessions[0].closed is True

    asyncio.run(_run())

    # Verify ropd_rewards defaults to builtin pipeline (does not raise official NotImplementedError).
    ropd_src = Path(ropd_rewards.__file__).read_text(encoding="utf-8")
    assert '.get("pipeline", "builtin")' in ropd_src


def test_lightning_cache_sample_from_record_attaches_teacher_topk() -> None:
    pytest.importorskip("torch")
    from venus.opd.recipes.lightning_cache import CacheRecord, sample_from_record

    record = CacheRecord(
        cache_key="k1",
        prompt_id="p1",
        tokens=[1, 2, 3, 4],
        response_length=2,
        teacher_log_probs=[-0.3, -0.7],
        prompt="hi",
        teacher_topk_ids=[[3, 5], [4, 6]],
        teacher_topk_log_probs=[[-0.3, -1.2], [-0.7, -0.9]],
    )
    sample = sample_from_record(record, index=7, rollout_id=1)
    assert sample.index == 7
    assert sample.teacher_log_probs == [-0.3, -0.7]
    assert sample.teacher_topk_ids == [[3, 5], [4, 6]]
    assert sample.teacher_topk_log_probs == [[-0.3, -1.2], [-0.7, -0.9]]


def test_tropd_rollout_multimodal_guard_and_score_centering_top_p(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import types

    pytest.importorskip("torch")
    pytest.importorskip("numpy")
    from slime.utils.types import Sample
    from venus.opd.recipes import tropd_rollout

    class _FakeState:
        tokenizer = types.SimpleNamespace(encode=lambda text, add_special_tokens=False: [1, 2, 3])
        processor = None

    monkeypatch.setattr(tropd_rollout, "GenerateState", lambda _args: _FakeState())
    args = argparse.Namespace(
        opd_signal_config={"teacher_prefix": {"enabled": True, "beta": 0.5, "max_len": 4}},
        rollout_max_response_len=16,
        num_rollout=10,
        use_score_centering=True,
        rollout_top_p=0.9,
    )

    # Multimodal sample must raise NotImplementedError rather than silently corrupting continuation.
    mm_sample = Sample(prompt="desc", multimodal_inputs={"images": ["fake-img"]})
    with pytest.raises(NotImplementedError, match="multimodal"):
        asyncio.run(tropd_rollout.generate_with_teacher_prefix(args, mm_sample, {"max_new_tokens": 16}))

    # Score centering + rollout_top_p < 1: prefix append must leave rollout_top_p_log_probs initialized cleanly.
    async def _fake_prefix(a, s, *, prompt_ids, max_new_tokens):
        return [10, 11], "ab", {}

    async def _fake_generate(a, s, sp):
        # Student continuation appends trainable tokens; verify rollout_log_probs and top_p buffers are aligned.
        assert s.rollout_log_probs == [0.0, 0.0]
        assert s.rollout_top_p_log_probs is not None
        assert len(s.rollout_top_p_token_offsets) == 3
        return s

    monkeypatch.setattr(tropd_rollout, "_generate_teacher_prefix", _fake_prefix)
    monkeypatch.setattr(tropd_rollout, "generate", _fake_generate)

    text_sample = Sample(prompt="solve", index=0)
    out = asyncio.run(tropd_rollout.generate_with_teacher_prefix(args, text_sample, {"max_new_tokens": 16}))
    assert out.tokens == [1, 2, 3, 10, 11]
    assert out.opd_aux["teacher_prefix_token_count"] == 2
