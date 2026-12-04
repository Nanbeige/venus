"""Publish calibrated QAT scales next to the BF16 weights in rollout weight updates."""

from fnmatch import fnmatch

from .config import ROLLOUT_QUANT_METHOD, UNQUANTIZED_MODULES


def _canonical_name(name):
    while name.startswith("module."):
        name = name.removeprefix("module.")
    return name.removeprefix("vp_stages.0.").removeprefix("language_model.")


def _scalar(amax):
    return amax.detach().float().reshape(()).cpu()


def quantization_config(args, model):
    """CPU copies of the scales of every quantized linear, keyed by its MCore weight name.

    The scales are static after calibration, so one snapshot serves every update. A
    train-only run publishes nothing, and may keep linears the engine would quantize in BF16.
    """
    if args.debug_train_only:
        return None
    from .runtime import unwrap

    scales = {}
    for name, module in unwrap(model[0]).named_modules():
        weight_quantizer = getattr(module, "weight_quantizer", None)
        if weight_quantizer is None:
            continue
        if weight_quantizer._disabled:
            # The rollout engine quantizes every linear outside UNQUANTIZED_MODULES.
            if not any(fnmatch(f"{name}.weight_quantizer", pattern) for pattern in UNQUANTIZED_MODULES):
                raise ValueError(f"{name} is unquantized in training but would be served with QDQ and no scales")
            continue
        entry = {"weight": _scalar(weight_quantizer._amax), "input": _scalar(module.input_quantizer._amax)}
        if hasattr(weight_quantizer, "_qat_slice_amax"):
            entry["weight_slices"] = weight_quantizer._qat_slice_amax.detach().float().cpu()
        scales[_canonical_name(f"{name}.weight")] = entry
    return {"quant_method": ROLLOUT_QUANT_METHOD, "scales": scales}


def process_weights(megatron_name, converted_named_params, quantization_config):
    """Append ``qat_weight_amax``/``qat_input_amax`` after each converted logical weight."""
    scales = quantization_config["scales"].get(_canonical_name(megatron_name))
    if scales is None:
        return converted_named_params
    weight_amax = iter(scales["weight_slices"]) if "weight_slices" in scales else None
    result = []
    for name, tensor in converted_named_params:
        result.append((name, tensor))
        if not name.endswith(".weight"):
            continue
        prefix = name.removesuffix("weight")
        amax = scales["weight"] if weight_amax is None else next(weight_amax)
        result.append((prefix + "qat_weight_amax", amax.to(tensor.device)))
        result.append((prefix + "qat_input_amax", scales["input"].to(tensor.device)))
    return result
