"""Candidate W8A16 group128 symmetric exporter and shared training STE.

BF16 master, activation and scales; signed [-127,127] codes serialized as
uint8b128 in int32 words. This is not W8A8 or INT8 training arithmetic.
"""

import re

import torch


def quantize_weight(weight, group_size=128):
    if weight.dtype != torch.bfloat16:
        raise ValueError(f"W8A16 candidate requires BF16, received {weight.dtype}")
    if weight.ndim != 2 or group_size != 128 or weight.shape[1] % group_size:
        raise ValueError("W8A16 candidate requires 2D group128 with complete input groups")
    if not torch.isfinite(weight).all():
        raise ValueError("W8A16 source contains non-finite weights")
    grouped = weight.detach().float().reshape(weight.shape[0], -1, group_size)
    scales = (grouped.abs().amax(-1) / 127).clamp_min(torch.finfo(torch.bfloat16).tiny).to(torch.bfloat16)
    codes = (grouped / scales.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).reshape_as(weight)
    qdq = (codes.float().reshape_as(grouped) * scales.float().unsqueeze(-1)).reshape_as(weight).to(torch.bfloat16)
    return codes, scales, qdq


class _W8STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, group_size):
        return quantize_weight(weight, group_size)[2]

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def fake_quantize_weight(weight, group_size=128):
    return _W8STE.apply(weight, group_size)


def pack_weight(weight, group_size=128):
    codes, scale, _ = quantize_weight(weight, group_size)
    unsigned = codes.to(torch.int32) + 128
    shifts = torch.arange(4, device=weight.device, dtype=torch.int32) * 8
    packed = (unsigned.reshape(weight.shape[0], -1, 4) << shifts).sum(-1, dtype=torch.int32)
    return packed, scale, torch.tensor(weight.shape, dtype=torch.int32, device=weight.device)


def export_weights(named_params, config):
    groups = config.get("config_groups") or {}
    if set(groups) != {"group_0"}:
        raise ValueError("W8A16 exporter requires one group_0")
    group = groups["group_0"]
    w = (group.get("weights") or {}) if isinstance(group, dict) else {}
    if (
        config.get("format") != "pack-quantized"
        or w.get("num_bits") != 8
        or type(w.get("num_bits")) is not int
        or w.get("type") != "int"
        or w.get("strategy") != "group"
        or w.get("group_size") != 128
        or w.get("symmetric") is not True
        or w.get("dynamic", False)
        or w.get("actorder") not in (None, False)
        or group.get("input_activations") is not None
        or group.get("output_activations") is not None
    ):
        raise ValueError(
            "Only static symmetric W8A16 group128 pack-quantized; W8A8/FP8/asymmetric/activation ordering unsupported"
        )
    ignored = config.get("ignore", [])
    linear_targets = group.get("targets") == ["Linear"]
    out = []
    for name, param in named_params:
        skip = any(
            (r.startswith("re:") and re.match(r[3:], name)) or r == name or name.startswith(r + ".") for r in ignored
        )
        is_token_embedding = linear_targets and (
            name == "embed_tokens.weight" or name.endswith(".embed_tokens.weight")
        )
        if skip or is_token_embedding or not name.endswith(".weight") or param.ndim != 2:
            out.append((name, param))
            continue
        packed, scale, shape = pack_weight(param)
        stem = name[: -len(".weight")]
        out.extend(
            [(stem + ".weight_packed", packed), (stem + ".weight_scale", scale), (stem + ".weight_shape", shape)]
        )
    return out
