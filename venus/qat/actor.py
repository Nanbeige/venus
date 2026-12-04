"""Megatron train actor for ModelOpt QAT."""

from contextlib import contextmanager

import torch.distributed as dist

from slime.backends.megatron_utils.actor import MegatronTrainRayActor

from .runtime import publish_recipe, unwrap


@contextmanager
def quantizers_disabled(model_chunks):
    from modelopt.torch.quantization.nn import TensorQuantizer

    quantizers = [m for chunk in model_chunks for m in chunk.modules() if isinstance(m, TensorQuantizer)]
    disabled = [quantizer._disabled for quantizer in quantizers]
    for quantizer in quantizers:
        quantizer.disable()
    try:
        yield
    finally:
        for quantizer, was_disabled in zip(quantizers, disabled, strict=True):
            if not was_disabled:
                quantizer.enable()


class QATTrainRayActor(MegatronTrainRayActor):
    def _rollout_quantization_config(self):
        from .weight_sync import quantization_config

        return quantization_config(self.args, self.model)

    def compute_log_prob(self, data_iterator, num_microbatches, store_prefix="", **kwargs):
        # Reference and teacher weights are swapped into the same quantized modules;
        # they are BF16 models and must run without QDQ.
        if store_prefix in ("ref_", "teacher_"):
            with quantizers_disabled(self.model):
                return super().compute_log_prob(data_iterator, num_microbatches, store_prefix, **kwargs)
        return super().compute_log_prob(data_iterator, num_microbatches, store_prefix, **kwargs)

    def save_model(self, rollout_id, force_sync=False):
        if not self.args.debug_rollout_only and dist.get_rank() == 0:
            publish_recipe(self.args, rollout_id, unwrap(self.model[0]).qat_recipe)
        super().save_model(rollout_id, force_sync=force_sync)
