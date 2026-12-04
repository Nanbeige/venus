"""Insert ModelOpt quantizers into the MCore model before DDP wrapping and checkpoint load."""

from pathlib import Path

import torch

from .config import quant_config


def wrap_model_provider(provider, args):
    def qat_model_provider(pre_process=True, post_process=True, **kwargs):
        return quantize_model(args, provider(pre_process=pre_process, post_process=post_process, **kwargs))

    return qat_model_provider


def qat_checkpoint_dir(args):
    """The QAT checkpoint being resumed, or None when the loaded model still needs
    quantizers and calibration (see config.resume_state)."""
    return None if args.qat_resume is None else Path(args.qat_resume["checkpoint"])


def quantize_model(args, model):
    import modelopt.torch.quantization as mtq

    # Registers ModelOpt's TE/MCore module conversions and sharded extra_state.
    import modelopt.torch.quantization.plugins.megatron  # noqa: F401

    checkpoint_dir = qat_checkpoint_dir(args)
    if checkpoint_dir is not None:
        _restore_quantizers(model, checkpoint_dir)
        return model
    return mtq.quantize(model, quant_config(args, mtq), forward_loop=None)


def _restore_quantizers(model, checkpoint_dir):
    """Recreate the saved quantizers and their amax buffers so the native load can fill them."""
    from megatron.core import dist_checkpointing
    from modelopt.torch.opt.plugins import restore_sharded_modelopt_state
    from modelopt.torch.quantization.nn import TensorQuantizer
    from torch.distributed.checkpoint import FileSystemReader

    restore_sharded_modelopt_state([model], checkpoint_dir)

    # Loading the TE extra_state alone makes ModelOpt create the amax buffers of TE modules.
    metadata = dist_checkpointing.load_content_metadata(str(checkpoint_dir))
    extra_state = {
        key: value
        for key, value in model.sharded_state_dict(metadata=metadata).items()
        if key.endswith("_extra_state")
    }
    model.load_state_dict(dist_checkpointing.load(extra_state, str(checkpoint_dir)), strict=False)

    # Plain torch linears (e.g. the GDN projections) carry no extra_state; size their
    # buffers from the checkpoint index instead.
    index = FileSystemReader(str(checkpoint_dir)).read_metadata().state_dict_metadata
    for name, module in model.named_modules():
        if not isinstance(module, TensorQuantizer) or module._disabled:
            continue
        entry = index.get(f"{name}._amax")
        if entry is not None and getattr(module, "_amax", None) is None:
            module.register_buffer("_amax", torch.empty(tuple(entry.size), dtype=entry.properties.dtype))
