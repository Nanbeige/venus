"""Unit tests for Venus NVFP4/FP8/INT4/INT8 QAT & QAD CLI, validation, and isolated modules."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from venus.qat import add_venus_qat_arguments, validate_venus_qat_args

pytestmark = pytest.mark.unit


def test_venus_qat_cli_arguments_and_validation() -> None:
    parser = argparse.ArgumentParser()
    add_venus_qat_arguments(parser)
    ns = parser.parse_args(
        [
            "--qat-format",
            "nvfp4",
            "--qat-calibration-samples",
            "32",
            "--qat-unquantized-layers",
            "*embed*",
            "*lm_head*",
            "--qat-fp8-layers",
            "*layers.0.*",
            "--qat-kl-coef",
            "0.5",
            "--qad-kd-head-tokens",
            "16",
            "--qad-kd-tail-tokens",
            "32",
            "--response-only-logits",
        ]
    )
    assert ns.qat_format == "nvfp4"
    assert ns.qat_calibration_samples == 32
    assert ns.qat_unquantized_layers == ["*embed*", "*lm_head*"]
    assert ns.qat_fp8_layers == ["*layers.0.*"]
    assert ns.qat_kl_coef == 0.5
    assert ns.qad_kd_head_tokens == 16
    assert ns.qad_kd_tail_tokens == 32
    assert ns.response_only_logits is True

    # response-only-logits rejects CP > 1 or OPD
    with pytest.raises(ValueError, match="context and pipeline parallel size 1"):
        validate_venus_qat_args(argparse.Namespace(response_only_logits=True, context_parallel_size=2))
    with pytest.raises(ValueError, match="does not support OPD"):
        validate_venus_qat_args(argparse.Namespace(response_only_logits=True, use_opd=True))


def test_venus_qat_submodules_present_and_compile() -> None:
    qat_root = Path(__file__).resolve().parent.parent / "venus" / "qat"
    expected = [
        "actor.py",
        "arguments.py",
        "config.py",
        "dense_int4_qat.py",
        "loss.py",
        "model_provider.py",
        "native_resume_audit.py",
        "qad.py",
        "response_logits.py",
        "runtime.py",
        "sglang_qdq.py",
        "w8a16_quantizer.py",
        "weight_sync.py",
    ]
    for name in expected:
        assert (qat_root / name).is_file(), f"missing venus/qat/{name}"
    for py_file in sorted(qat_root.rglob("*.py")):
        compile(py_file.read_text(encoding="utf-8"), str(py_file), "exec")


def test_venus_qat_int4_sets_env_without_modelopt_and_rejects_int8(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    monkeypatch.delenv("OPEN_TRAINING_INT4_FAKE_QAT_FLAG", raising=False)
    parser = argparse.ArgumentParser()
    add_venus_qat_arguments(parser)
    ns = parser.parse_args(["--qat-format", "int4"])
    validate_venus_qat_args(ns)
    assert os.environ.get("OPEN_TRAINING_INT4_FAKE_QAT_FLAG") == "1"

    with pytest.raises(ValueError, match="cannot be combined with Transformer Engine --fp8"):
        validate_venus_qat_args(argparse.Namespace(qat_format="int4", fp8=True, response_only_logits=False))

    with pytest.raises(SystemExit):
        parser.parse_args(["--qat-format", "int8"])


def test_response_only_logits_rejects_sequence_parallel_with_tp_gt_1() -> None:
    with pytest.raises(ValueError, match="sequence-parallel"):
        validate_venus_qat_args(
            argparse.Namespace(
                response_only_logits=True,
                sequence_parallel=True,
                tensor_model_parallel_size=2,
            )
        )
    # TP=1 with sequence_parallel flag does not shard sequence dimension.
    validate_venus_qat_args(
        argparse.Namespace(
            response_only_logits=True,
            sequence_parallel=True,
            tensor_model_parallel_size=1,
        )
    )


def test_venus_qat_arguments_import_and_validate_without_torch() -> None:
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
from venus.qat import add_venus_qat_arguments, validate_venus_qat_args
p = argparse.ArgumentParser()
add_venus_qat_arguments(p)
ns = p.parse_args(["--response-only-logits"])
ns.sequence_parallel = True
ns.tensor_model_parallel_size = 2
try:
    validate_venus_qat_args(ns)
    raise SystemExit("expected ValueError")
except ValueError as exc:
    assert "sequence-parallel" in str(exc)
"""
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run([sys.executable, "-I", "-c", probe], cwd=repo_root, capture_output=True, text=True)
    assert proc.returncode == 0, f"{proc.stderr}\n{proc.stdout}"


def test_dense_int4_hooks_wired_into_transformer_engine_extensions(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    torch = pytest.importorskip("torch")
    from slime.backends.megatron_utils.transformer_engine import install_transformer_engine_extensions

    class _FakeTELinear(torch.nn.Module):
        def __init__(self, input_size, output_size, *, parallel_mode="column", is_expert=False, name="fc"):
            super().__init__()
            self.weight_names = ["weight"]
            self.weight = torch.nn.Parameter(torch.randn(output_size, input_size, dtype=torch.float32))

        def _get_weight_tensors(self):
            return [self.weight]

    class _FakeTELayerNormColumnParallelLinear(torch.nn.Module):
        def __init__(self, input_size, output_size, *, is_expert=False, name="ln_fc"):
            super().__init__()
            self.weight_names = ["weight"]
            self.weight = torch.nn.Parameter(torch.randn(output_size, input_size, dtype=torch.float32))

        def _get_weight_tensors(self):
            return [self.weight]

    class _FakeTEGroupedLinear(torch.nn.Module):
        def _get_weight_tensors(self):
            return []

    fake_te = types.ModuleType("megatron.core.extensions.transformer_engine")
    fake_te.TELinear = _FakeTELinear
    fake_te.TELayerNormColumnParallelLinear = _FakeTELayerNormColumnParallelLinear
    fake_te.TEGroupedLinear = _FakeTEGroupedLinear
    fake_ext = types.ModuleType("megatron.core.extensions")
    fake_ext.transformer_engine = fake_te
    fake_core = types.ModuleType("megatron.core")
    fake_core.extensions = fake_ext
    fake_megatron = types.ModuleType("megatron")
    fake_megatron.core = fake_core

    monkeypatch.setitem(sys.modules, "megatron", fake_megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", fake_core)
    monkeypatch.setitem(sys.modules, "megatron.core.extensions", fake_ext)
    monkeypatch.setitem(sys.modules, "megatron.core.extensions.transformer_engine", fake_te)
    monkeypatch.setenv("OPEN_TRAINING_INT4_FAKE_QAT_FLAG", "1")
    monkeypatch.setenv("OPEN_TRAINING_INT4_GROUP_SIZE", "32")

    install_transformer_engine_extensions()
    # Second call must be idempotent.
    install_transformer_engine_extensions()

    dense = _FakeTELinear(32, 8, parallel_mode="column")
    assert dense.weight.parallel_mode == "column"
    q_weights = dense._get_weight_tensors()
    assert len(q_weights) == 1
    assert q_weights[0] is not dense.weight
    q_weights[0].sum().backward()
    assert dense.weight.grad is not None and torch.isfinite(dense.weight.grad).all()
    assert dense._venus_dense_qat_calls == 1

    fused = _FakeTELayerNormColumnParallelLinear(32, 8)
    fused_q = fused._get_weight_tensors()
    assert len(fused_q) == 1 and fused_q[0] is not fused.weight
    assert fused._venus_dense_qat_calls == 1


def test_sglang_health_endpoint_validates_qat_format_values(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib
    import sys
    import types

    pytest.importorskip("ray")
    pytest.importorskip("torch")
    if "sglang" not in sys.modules:
        fake_sa = types.ModuleType("sglang.srt.server_args")
        fake_sa.ServerArgs = type("ServerArgs", (), {})
        fake_http = types.ModuleType("sglang.srt.entrypoints.http_server")
        fake_http.launch_server = lambda *_a, **_kw: None
        fake_ep = types.ModuleType("sglang.srt.entrypoints")
        fake_ep.http_server = fake_http
        fake_srt = types.ModuleType("sglang.srt")
        fake_srt.server_args = fake_sa
        fake_srt.entrypoints = fake_ep
        fake_sg = types.ModuleType("sglang")
        fake_sg.srt = fake_srt
        for mod_name, mod in [
            ("sglang", fake_sg),
            ("sglang.srt", fake_srt),
            ("sglang.srt.server_args", fake_sa),
            ("sglang.srt.entrypoints", fake_ep),
            ("sglang.srt.entrypoints.http_server", fake_http),
        ]:
            monkeypatch.setitem(sys.modules, mod_name, mod)
        sys.modules.pop("slime.backends.sglang_utils.sglang_engine", None)
    sglang_engine = importlib.import_module("slime.backends.sglang_utils.sglang_engine")

    seen_urls: list[str] = []

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, headers=None, timeout=None):
            seen_urls.append(url)
            return types.SimpleNamespace(status_code=200)

    monkeypatch.setattr(sglang_engine.requests, "Session", _FakeSession)

    for value, expected_suffix in [
        ("nvfp4", "/health"),
        ("fp8", "/health"),
        ("int4", "/health_generate"),
        ("none", "/health_generate"),
        ("", "/health_generate"),
    ]:
        seen_urls.clear()
        monkeypatch.setenv("VENUS_QAT_FORMAT", value)
        sglang_engine._wait_server_healthy("http://127.0.0.1:8000", "k", lambda: True)
        assert seen_urls == [f"http://127.0.0.1:8000{expected_suffix}"]


def test_health_monitor_retires_engine_when_insight_telemetry_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    pytest.importorskip("ray")
    from slime.utils import health_monitor

    retired: list[int] = []

    class _FakeEngine:
        class _Remote:
            def remote(self, timeout=None):
                return "handle-0"

        health_generate = _Remote()

    class _FakeServerGroup:
        engines = [_FakeEngine()]
        all_engines = engines

        def retire_engine(self, engine_id, timeout=None):
            retired.append(engine_id)

    fake_insight = types.ModuleType("venus_insight.integrations.slime.runtime")

    def _boom(*args, **kwargs):
        raise RuntimeError("telemetry boom")

    fake_insight.log_engine_event = _boom
    monkeypatch.setitem(sys.modules, "venus_insight.integrations.slime.runtime", fake_insight)
    monkeypatch.setattr(health_monitor.ray, "wait", lambda handles, **kwargs: (handles, []))
    monkeypatch.setattr(
        health_monitor.ray, "get", lambda handle, **kwargs: (_ for _ in ()).throw(RuntimeError("dead"))
    )

    args = argparse.Namespace(
        rollout_health_check_interval=1.0,
        rollout_health_check_timeout=1.0,
        rollout_health_check_first_wait=0.0,
    )
    monitor = health_monitor.RolloutHealthMonitor(_FakeServerGroup(), args)
    monitor._run_health_checks(force=True)
    assert retired == [0]


def test_release_train_save_model_refreshes_qat_resume(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("ray")
    from slime.ray import actor_group

    ckpt_root = tmp_path / "ckpt"
    (ckpt_root / "iter_0000001").mkdir(parents=True)
    (ckpt_root / "latest_checkpointed_iteration.txt").write_text("1", encoding="utf-8")
    recipe_dir = ckpt_root / "qat_recipe"
    recipe_dir.mkdir(parents=True)
    (recipe_dir / "iter_0000001.json").write_text('{"format": "fp8"}', encoding="utf-8")

    class _FakeActor:
        class _Save:
            def remote(self, rollout_id, force_sync=False):
                return ("saved", rollout_id, force_sync)

        save_model = _Save()

    monkeypatch.setattr(actor_group.ray, "get", lambda refs: refs)

    args = argparse.Namespace(
        release_train=True,
        qat_format="fp8",
        qat_resume=None,
        load=None,
        save=str(ckpt_root),
        ckpt_step=None,
        finetune=True,
        no_save_optim=False,
        no_load_optim=True,
        no_load_rng=True,
        update_weight_start_version=0,
    )
    group = actor_group.RayTrainGroup(args, 1, 1, pg=(None, [0], [0]), role="actor")
    group._actor_handlers = [_FakeActor()]
    group.save_model(rollout_id=1, force_sync=True)
    assert group.args.load == str(ckpt_root)
    assert group.args.finetune is False
    assert group.args.qat_resume == {
        "checkpoint": str(ckpt_root / "iter_0000001"),
        "recipe": {"format": "fp8"},
    }
