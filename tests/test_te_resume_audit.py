"""CPU contract for the TE remainder master + full model resume audit."""

import importlib.util
import pathlib
import types
import unittest.mock as mock

import pytest
import torch

AUDIT_PATH = pathlib.Path(__file__).parents[1] / "venus/qat/native_resume_audit.py"


def _load_audit():
    spec = importlib.util.spec_from_file_location("venus_resume_under_test", AUDIT_PATH)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    return audit


def _optimizer():
    param = torch.tensor([1.0, -2.0], dtype=torch.bfloat16)
    remainder = torch.tensor([17, -23], dtype=torch.int16)
    inner = types.SimpleNamespace(param_groups=[{"params": [param]}], state={param: {"master_param": remainder}})
    return param, remainder, types.SimpleNamespace(optimizer=inner, shard_fp32_from_float16_groups=[[None]])


def _finish(audit, report, optimizer, **kwargs):
    scheduler = types.SimpleNamespace(state_dict=lambda: {"iteration": 7})
    with (
        mock.patch.object(audit, "full_optimizer_state", return_value={"optimizer": "exact"}),
        mock.patch.object(audit, "full_model_state", return_value={"model": "exact"}),
        mock.patch.object(audit, "full_rng_state", return_value={"rng": "exact"}),
        mock.patch.object(audit, "persist"),
    ):
        audit.finish_audit(report, optimizer, 7, object(), scheduler, **kwargs)


def test_te_remainder_resume_preserves_full_audit():
    audit = _load_audit()
    param, remainder, optimizer = _optimizer()
    report = {
        "mode": "full_optimizer",
        "optimizer_load_calls": [{"completed": True}],
        "rng_setter_calls": [{"kind": k} for k in ["python", "numpy", "torch_cpu", "cuda"]],
    }
    _finish(audit, report, optimizer)
    expected = ((param.view(torch.int16).to(torch.int32) << 16) + remainder.to(torch.int32)).view(torch.float32)
    assert report["masters"][0]["sha256"] == audit.digest(expected)
    assert report["masters"][0]["source"] == "te_param_remainder"
    assert report["model_state"] == {"model": "exact"}
    assert report["scheduler_state"] == {"iteration": 7}


def test_rng_check_follows_no_load_rng():
    audit = _load_audit()
    _, _, optimizer = _optimizer()
    report = {"mode": "full_optimizer", "optimizer_load_calls": [{"completed": True}], "rng_setter_calls": []}
    with pytest.raises(RuntimeError, match="RNG restore incomplete"):
        _finish(audit, dict(report), optimizer)
    _finish(audit, report, optimizer, expect_rng=False)
    assert report["masters"]
