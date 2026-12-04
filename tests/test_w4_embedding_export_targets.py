"""Regression: token embeddings must reach dummy/offloaded engines as BF16."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture
def exporter(monkeypatch):
    path = (
        Path(__file__).resolve().parents[1]
        / "slime/backends/megatron_utils/megatron_to_hf/processors/quantizer_compressed_tensors.py"
    )
    spec = importlib.util.spec_from_file_location("w4_export_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.accelerator, "device", lambda: torch.device("cpu"))
    calls = []

    def pack(w, group_size, symmetric):
        calls.append(w)
        return (
            torch.zeros((w.shape[0], w.shape[1] // 8), dtype=torch.int32),
            torch.ones((w.shape[0], w.shape[1] // group_size), dtype=torch.bfloat16),
            None,
        )

    monkeypatch.setattr(mod, "pack_layer", pack)
    return mod, calls


def config():
    return {
        "quant_method": "compressed-tensors",
        "ignore": ["lm_head"],
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {"num_bits": 4, "type": "int", "group_size": 128, "symmetric": True},
            }
        },
    }


@pytest.mark.parametrize("name", ["model.embed_tokens.weight", "model.language_model.embed_tokens.weight"])
def test_linear_targets_preserve_embedding_name_and_bits(exporter, name):
    mod, calls = exporter
    w = torch.arange(256, dtype=torch.bfloat16).reshape(2, 128)
    out = mod.quantize_params_compressed_tensors([(name, w)], config())
    assert len(out) == 1 and out[0][0] == name and out[0][1] is w
    assert torch.equal(out[0][1].view(torch.uint8), w.view(torch.uint8))
    assert not calls


def test_linear_is_still_packed_and_bias_and_lm_head_preserved(exporter):
    mod, calls = exporter
    w = torch.ones((8, 128), dtype=torch.bfloat16)
    b = torch.ones(8, dtype=torch.bfloat16)
    out = dict(
        mod.quantize_params_compressed_tensors(
            [
                ("model.layers.0.self_attn.q_proj.weight", w),
                ("model.layers.0.self_attn.q_proj.bias", b),
                ("lm_head.weight", w),
            ],
            config(),
        )
    )
    assert out["model.layers.0.self_attn.q_proj.weight_packed"].dtype == torch.int32
    assert out["model.layers.0.self_attn.q_proj.weight_scale"].dtype == torch.bfloat16
    assert out["model.layers.0.self_attn.q_proj.bias"] is b and out["lm_head.weight"] is w
    assert len(calls) == 1


def test_original_ignore_remains_supported(exporter):
    mod, calls = exporter
    c = config()
    c["ignore"].append("model.embed_tokens")
    w = torch.ones((8, 128), dtype=torch.bfloat16)
    out = mod.quantize_params_compressed_tensors([("model.embed_tokens.weight", w)], c)
    assert out[0][1] is w and not calls


def test_w8a16_quantizer_preserves_embed_tokens_and_high_dim_weights():
    from venus.qat.w8a16_quantizer import export_weights

    cfg = {
        "format": "pack-quantized",
        "quant_method": "compressed-tensors",
        "ignore": ["lm_head"],
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 8,
                    "type": "int",
                    "strategy": "group",
                    "group_size": 128,
                    "symmetric": True,
                    "dynamic": False,
                },
            }
        },
    }
    emb = torch.randn(4, 128, dtype=torch.bfloat16)
    conv3d = torch.randn(8, 4, 3, dtype=torch.bfloat16)
    conv4d = torch.randn(8, 4, 3, 3, dtype=torch.bfloat16)
    linear = torch.randn(8, 128, dtype=torch.bfloat16)
    out = dict(
        export_weights(
            [
                ("model.embed_tokens.weight", emb),
                ("model.language_model.embed_tokens.weight", emb),
                ("model.layers.0.linear_attn.conv1d.weight", conv3d),
                ("model.visual.patch_embed.proj.weight", conv4d),
                ("model.layers.0.mlp.down_proj.weight", linear),
            ],
            cfg,
        )
    )
    assert out["model.embed_tokens.weight"] is emb
    assert out["model.language_model.embed_tokens.weight"] is emb
    assert out["model.layers.0.linear_attn.conv1d.weight"] is conv3d
    assert out["model.visual.patch_embed.proj.weight"] is conv4d
    assert out["model.layers.0.mlp.down_proj.weight_packed"].dtype == torch.int32
    assert out["model.layers.0.mlp.down_proj.weight_scale"].dtype == torch.bfloat16


def test_processors_quantize_params_guards_none_weights_and_groups(monkeypatch):
    from slime.backends.megatron_utils.megatron_to_hf.processors import quantize_params
    from slime.backends.megatron_utils.megatron_to_hf.processors import quantizer_compressed_tensors as qct

    w = torch.randn(4, 8, dtype=torch.bfloat16)
    fallback_calls = []
    monkeypatch.setattr(
        qct, "quantize_params_compressed_tensors", lambda params, cfg: (fallback_calls.append(cfg), params)[1]
    )

    for bad_cfg in (
        {"quant_method": "compressed-tensors", "config_groups": None},
        {"quant_method": "compressed-tensors", "config_groups": {"group_0": {"weights": None}}},
        {"quant_method": "compressed-tensors", "config_groups": {"group_0": None}},
    ):
        out = quantize_params(
            args=None,
            megatron_name="module.decoder.layers.0.mlp.linear_fc2.weight",
            converted_named_params=[("model.layers.0.mlp.down_proj.weight", w)],
            quantization_config=bad_cfg,
        )
        assert out[0][1] is w
    assert len(fallback_calls) == 3
