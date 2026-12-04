import torch
from sglang.srt.models.qwen3 import Qwen3ForCausalLM as _Qwen3ForCausalLM
from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM as _Qwen3_5ForCausalLM
from sglang.srt.models.qwen3_5 import Qwen3_5ForConditionalGeneration as _Qwen3_5ForConditionalGeneration

from venus.qat.sglang_qdq import quantization_from_env

FP32_PARAMETERS = ("A_log", "dt_bias", "qat_weight_amax", "qat_input_amax")


class _FP32ParametersMixin:
    """Keep the GDN decay parameters and the QAT scales in FP32 when SGLang casts the model."""

    def _fp32_parameters(self, *, recurse: bool = True):
        modules = self.modules() if recurse else (self,)
        for module in modules:
            for name, param in module._parameters.items():
                if name in FP32_PARAMETERS and param is not None:
                    yield module, name, param

    def _promote_fp32_parameters(self):
        for _, _, param in self._fp32_parameters():
            param.data = param.data.float()

    def _apply(self, fn, recurse=True):
        kept = list(self._fp32_parameters(recurse=recurse))
        for module, name, _ in kept:
            del module._parameters[name]
        try:
            result = super()._apply(fn, recurse=recurse)
        finally:
            for module, name, param in kept:
                module._parameters[name] = param
        with torch.no_grad():
            for module, name, param in kept:
                if param.is_meta:
                    new_data = fn(param.data).to(dtype=torch.float32)
                else:
                    probe = fn(torch.empty(0, device=param.device, dtype=torch.float32))
                    if probe.dtype == torch.float32:
                        new_data = fn(param.data).to(dtype=torch.float32)
                    else:
                        new_data = param.data.to(device=probe.device, dtype=torch.float32)
                if param.is_meta != new_data.is_meta:
                    module._parameters[name] = torch.nn.Parameter(new_data, requires_grad=param.requires_grad)
                else:
                    param.data = new_data
        return result


class Qwen3_5ForCausalLM(_FP32ParametersMixin, _Qwen3_5ForCausalLM):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config, quant_config=quantization_from_env(quant_config), prefix=prefix)
        self._promote_fp32_parameters()


class Qwen3_5ForConditionalGeneration(_FP32ParametersMixin, _Qwen3_5ForConditionalGeneration):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config, quant_config=quantization_from_env(quant_config), prefix=prefix)
        self._promote_fp32_parameters()


class Qwen3ForCausalLM(_FP32ParametersMixin, _Qwen3ForCausalLM):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config, quant_config=quantization_from_env(quant_config), prefix=prefix)
        self._promote_fp32_parameters()


EntryClass = [Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration]
