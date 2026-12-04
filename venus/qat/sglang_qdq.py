"""Software QDQ for SGLang linears: BF16 weights plus the scales calibrated by the trainer.

This reproduces the trainer's quantization numerics during rollout; it is not a
low-precision kernel. The scales arrive with every full weight update.
"""

import os

import torch
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.base_config import LinearMethodBase, QuantizationConfig
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from torch import nn
from torch.nn import functional as F

from .config import ROLLOUT_QUANT_METHOD


def is_unquantized(prefix):
    """Mirror of config.UNQUANTIZED_MODULES in SGLang module names."""
    parts = prefix.split(".")
    if any(part in parts for part in ("visual", "vision", "vision_tower", "lm_head", "embed_tokens")):
        return True
    return "linear_attn" in parts and parts[-1] in ("in_proj_ba", "in_proj_a", "in_proj_b", "conv1d")


def make_quantizer(fmt):
    from modelopt.torch.quantization import QuantizerAttributeConfig
    from modelopt.torch.quantization.nn import TensorQuantizer

    if fmt == "nvfp4":
        attributes = {"num_bits": (2, 1), "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)}}
    else:
        attributes = {"num_bits": (4, 3)}
    return TensorQuantizer(QuantizerAttributeConfig(axis=None, fake_quant=True, **attributes))


def load_amax(param, loaded_weight, shard_id=None):
    """Weight loader for the per-shard amax vectors of merged q/k/v and gate/up linears."""
    if isinstance(shard_id, tuple):
        for shard in shard_id:
            load_amax(param, loaded_weight, shard)
        return
    shard = {"q": 0, "k": 1, "v": 2}.get(shard_id, shard_id)
    if shard is None:
        param.data.copy_(loaded_weight.reshape(param.shape))
    else:
        param.data[shard] = loaded_weight.reshape(())


class QDQLinearMethod(LinearMethodBase):
    def __init__(self, fmt):
        self.fmt = fmt
        self.unquantized = UnquantizedLinearMethod()

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        self.unquantized.create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        layer.qat_partition_sizes = tuple(output_partition_sizes)
        # NaN until the first weight update delivers the calibrated scales.
        for name in ("qat_weight_amax", "qat_input_amax"):
            amax = nn.Parameter(torch.full((len(output_partition_sizes),), float("nan")), requires_grad=False)
            amax.weight_loader = load_amax
            layer.register_parameter(name, amax)
        layer.qat_weight_quantizers = nn.ModuleList(make_quantizer(self.fmt) for _ in output_partition_sizes)
        layer.qat_input_quantizer = make_quantizer(self.fmt)

    def process_weights_after_loading(self, layer):
        pass

    def apply(self, layer, x, bias=None):
        # Merged projections share one input quantizer in the trainer, so every shard
        # carries the same input amax.
        layer.qat_input_quantizer._amax = layer.qat_input_amax[0]
        weights = []
        for quantizer, amax, weight in zip(
            layer.qat_weight_quantizers,
            layer.qat_weight_amax,
            layer.weight.split(layer.qat_partition_sizes, dim=0),
            strict=True,
        ):
            # Rebind on every call: weight updates may replace the parameter storage.
            quantizer._amax = amax
            weights.append(quantizer(weight))
        return F.linear(layer.qat_input_quantizer(x), torch.cat(weights), bias)


class QDQConfig(QuantizationConfig):
    def __init__(self, fmt):
        super().__init__()
        self.fmt = fmt

    @classmethod
    def get_name(cls):
        return ROLLOUT_QUANT_METHOD

    @classmethod
    def get_supported_act_dtypes(cls):
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls):
        return 80

    @classmethod
    def get_config_filenames(cls):
        return []

    @classmethod
    def from_config(cls, config):
        return cls(config["format"])

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, LinearBase):
            return None
        return UnquantizedLinearMethod() if is_unquantized(prefix) else QDQLinearMethod(self.fmt)

    def get_scaled_act_names(self):
        return []


def quantization_from_env(quant_config):
    """The QDQ config when the trainer exported VENUS_QAT_FORMAT, else SGLang's own config."""
    fmt = os.environ.get("VENUS_QAT_FORMAT")
    if not fmt:
        return quant_config
    if quant_config is not None:
        raise ValueError("VENUS_QAT_FORMAT runs QDQ on BF16 weights; unset the SGLang quantization")
    return QDQConfig(fmt)
