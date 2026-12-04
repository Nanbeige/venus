"""Experimental dense W4 fake-quantization at the actual TE weight getter.

The master Parameter and optimizer namespace stay unchanged. The returned
floating tensor is a differentiable QDQ view, not an INT4 compute kernel.
"""

from __future__ import annotations

import inspect
import json
import os
from functools import wraps

import torch


class _CudaBFloat16Int4STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, group_size):
        # The deployed exporter quantizes BF16 scales in its CUDA extension.
        # Reuse that exact quantizer to avoid a FP32-scale learner mismatch.
        import fake_int4_quant_cuda

        codes, scale, _ = fake_int4_quant_cuda.fake_int4_quant_cuda(weight.contiguous(), (1, group_size), True)
        groups = weight.shape[1] // group_size
        return (
            (codes.reshape(weight.shape[0], groups, group_size) * scale.reshape(weight.shape[0], groups, 1))
            .reshape_as(weight)
            .contiguous()
        )

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def dense_fake_quantize(weight, group_size, reference_fake_quantize):
    if weight.is_cuda and weight.dtype == torch.bfloat16:
        return _CudaBFloat16Int4STE.apply(weight, group_size)
    # CPU is a reference numerical path; FP16 forward is useful in isolation,
    # but the installed CUDA exporter rejects Half, so not an end-to-end mode.
    return reference_fake_quantize(weight, group_size)


def enabled():
    return os.environ.get("OPEN_TRAINING_INT4_FAKE_QAT_FLAG", "0") == "1"


def _validate(module, weights, group_size):
    meta = module._venus_dense_qat_metadata
    config = getattr(module, "config", None)
    if group_size <= 0:
        raise ValueError("INT4 QAT group size must be positive")
    if meta["is_expert"]:
        raise ValueError("Dense INT4 QAT does not validate expert communication layouts")
    if (
        getattr(module, "fp8", False)
        or getattr(module, "fp8_calibration", False)
        or getattr(module, "te_quant_params", None) is not None
        or getattr(config, "fp8", None)
    ):
        raise ValueError("Dense INT4 QAT cannot be combined with TE FP8/other quantized compute")
    if getattr(module, "fuse_wgrad_accumulation", False) or getattr(config, "gradient_accumulation_fusion", False):
        raise ValueError(
            "Dense INT4 QAT requires --no-gradient-accumulation-fusion until fused main_grad semantics are GPU validated"
        )
    if getattr(config, "delay_wgrad_compute", False) or getattr(module, "is_fsdp2", False):
        raise ValueError("Dense INT4 QAT does not yet support delayed wgrad or TE FSDP2")
    if len(weights) != 1 or len(getattr(module, "weight_names", ())) != 1:
        raise ValueError("Dense INT4 QAT currently supports one unsplit weight Parameter per TE module")
    weight = weights[0]
    original = getattr(module, module.weight_names[0])
    if (
        type(original) is not torch.nn.Parameter
        or weight is not original
        or weight.ndim != 2
        or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise ValueError(
            "Dense INT4 QAT requires an ordinary floating torch Parameter, not a quantized/sharded wrapper"
        )
    mode = meta["parallel_mode"]
    global_input = meta["input_size"]
    local_input = weight.shape[1]
    if global_input % group_size:
        raise ValueError("Global input width must divide INT4 group size exactly for the current CUDA exporter")
    if mode in ("column", "duplicated"):
        if local_input != global_input:
            raise ValueError("Column/duplicated QAT weight must retain the full input axis")
    elif mode == "row":
        if global_input % local_input or local_input % group_size:
            raise ValueError("INT4 quantization group crosses row-parallel shard boundary")
    else:
        raise ValueError(f"Unsupported logical dense parallel mode {mode!r}")


def install_dense_int4_hooks(fake_quantize, *, classes=None):
    """Install into Megatron classes whose TE forward consumes this getter.

    classes is an explicit injection seam for CPU interface fixtures; production
    uses the actual installed Megatron TELinear and fused LayerNormLinear.
    """
    if classes is None:
        from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear, TELinear

        classes = ((TELinear, None), (TELayerNormColumnParallelLinear, "column"))
    for cls, fixed_mode in classes:
        if cls.__dict__.get("_venus_dense_int4_installed", False):
            continue
        getter = getattr(cls, "_get_weight_tensors", None)
        if getter is None:
            raise RuntimeError(f"{cls.__name__} has no TE _get_weight_tensors interface")
        original_init = cls.__init__
        signature = inspect.signature(original_init)

        def make_init(original_init, signature, fixed_mode):
            @wraps(original_init)
            def init(self, *args, **kwargs):
                bound = signature.bind(self, *args, **kwargs)
                bound.apply_defaults()
                original_init(self, *args, **kwargs)
                self._venus_dense_qat_metadata = {
                    "input_size": int(bound.arguments["input_size"]),
                    "parallel_mode": fixed_mode or bound.arguments["parallel_mode"],
                    "is_expert": bool(bound.arguments.get("is_expert", False)),
                    "name": bound.arguments.get("name")
                    or bound.arguments.get("tp_comm_buffer_name")
                    or type(self).__name__,
                }
                self._venus_dense_qat_calls = 0

            return init

        def make_getter(original_getter):
            @wraps(original_getter)
            def get_weight_tensors(self):
                weights = original_getter(self)
                if not enabled():
                    return weights
                group_size = int(os.environ.get("OPEN_TRAINING_INT4_GROUP_SIZE", "128"))
                _validate(self, weights, group_size)
                quantized = dense_fake_quantize(weights[0], group_size, fake_quantize)
                self._venus_dense_qat_calls += 1
                if self._venus_dense_qat_calls == 1:
                    from venus._insight import emit_runtime_event

                    emit_runtime_event(
                        "infra",
                        "dense_int4_qat_weight_view",
                        "instant",
                        outcome="applied",
                        resource_id=f"{self._venus_dense_qat_metadata['name']}:{id(self)}",
                        detail=json.dumps(
                            {
                                **self._venus_dense_qat_metadata,
                                "group_size": group_size,
                                "weight_shape": list(weights[0].shape),
                                "dtype": str(weights[0].dtype),
                                "compute": "floating QDQ forward; STE backward",
                                "bits": 4,
                                "quantizer": (
                                    "exporter CUDA BF16"
                                    if weights[0].is_cuda and weights[0].dtype == torch.bfloat16
                                    else "reference FP32-scale"
                                ),
                            },
                            sort_keys=True,
                        ),
                    )
                return [quantized]

            return get_weight_tensors

        cls.__init__ = make_init(original_init, signature, fixed_mode)
        cls._get_weight_tensors = make_getter(getter)
        cls._venus_dense_int4_installed = True


def dense_qat_coverage(model):
    return [
        {"module": name, **module._venus_dense_qat_metadata, "forward_weight_reads": module._venus_dense_qat_calls}
        for name, module in model.named_modules()
        if hasattr(module, "_venus_dense_qat_metadata")
    ]
