from .padding_remover import remove_padding

__all__ = ["quantize_params", "remove_padding"]


def quantize_params(args, megatron_name, converted_named_params, quantization_config, transform_ue8m0=True):
    if quantization_config is None:
        return converted_named_params

    # Export calibrated FP8/NVFP4 QDQ weights and scale factors for SGLang serving engines.
    if quantization_config.get("quant_method") == "venus_modelopt_qdq":
        from venus.qat.weight_sync import process_weights

        return process_weights(megatron_name, converted_named_params, quantization_config)

    if quantization_config["quant_method"] == "fp8":
        from .quantizer_fp8 import quantize_params_fp8

        return quantize_params_fp8(args, megatron_name, converted_named_params, quantization_config, transform_ue8m0)

    if quantization_config["quant_method"] == "compressed-tensors":
        # Dispatch 8-bit compressed-tensors configs to the W8A16 exporter while keeping
        # 4-bit configs on the existing INT4 packing path below.
        groups = quantization_config.get("config_groups") or {}
        bits = {(group.get("weights") or {}).get("num_bits") for group in groups.values() if isinstance(group, dict)}
        if bits == {8}:
            from venus.qat.w8a16_quantizer import export_weights

            return export_weights(converted_named_params, quantization_config)
        from .quantizer_compressed_tensors import quantize_params_compressed_tensors

        return quantize_params_compressed_tensors(converted_named_params, quantization_config)

    # Unknown quant method (e.g. mxfp4) — pass through BF16 params as-is
    return converted_named_params
