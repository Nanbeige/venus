"""QAT setup that needs the loaded weights: static calibration and training-graph fixes."""

import hashlib
import json
import types
from pathlib import Path

import torch

from .config import RECIPE_DIR, check_restored_recipe
from .model_provider import qat_checkpoint_dir


def unwrap(module):
    while hasattr(module, "module"):
        module = module.module
    return module


def prepare_model(args, model):
    """Run once the native checkpoint (HF import or MCore resume) is loaded."""
    from modelopt.torch.quantization.nn import TensorQuantizer

    core = unwrap(model[0])
    checkpoint_dir = qat_checkpoint_dir(args)
    if checkpoint_dir is None:
        calibrate(args, core)
    projections = install_projection_scales(args, core, calibrated=checkpoint_dir is None)
    core.qat_recipe = recipe_metadata(args, core, projections)
    if checkpoint_dir is not None:
        check_restored_recipe(args.qat_resume, core.qat_recipe)

    for name, module in core.named_modules():
        if isinstance(module, TensorQuantizer) and not module._disabled:
            if getattr(module, "_amax", None) is None and not getattr(module, "is_dynamic", False):
                raise ValueError(f"Static quantizer {name} has no calibrated or restored amax")

    if not core.embedding.word_embeddings.weight.requires_grad:
        core.embedding.register_forward_hook(_require_grad)


def recipe_metadata(args, core, projections):
    """What this run trains and serves: its QAT settings, every quantizer as created and,
    for fused linears, the logical projections in the order of their weight scales."""
    from modelopt.torch.quantization.nn import TensorQuantizer

    quantizers = {
        name: {
            "enabled": not module._disabled,
            "num_bits": module.num_bits,
            "axis": module.axis,
            "block_sizes": module.block_sizes,
        }
        for name, module in core.named_modules()
        if isinstance(module, TensorQuantizer)
    }
    recipe = {
        "format": args.qat_format,
        "unquantized_layers": args.qat_unquantized_layers,
        "fp8_layers": args.qat_fp8_layers,
        "quantizers": quantizers,
        "projections": projections,
        "projection_amax": {
            name: core.get_submodule(name).weight_quantizer._qat_slice_amax.tolist() for name in projections
        },
    }
    # In JSON form, so it compares equal to the copy saved with the checkpoint.
    return json.loads(json.dumps(recipe, default=str))


def publish_recipe(args, rollout_id, recipe):
    """Write the recipe of checkpoint ``rollout_id``. It is written before the checkpoint,
    so the iteration Megatron's tracker names always has its recipe."""
    path = Path(args.save) / RECIPE_DIR / f"iter_{rollout_id:07d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(recipe))
    temporary.replace(path)


def _require_grad(module, inputs, output):
    # With frozen embeddings, no input of Megatron's reentrant full-recompute checkpoint
    # requires grad, so the recomputed decoder layers would receive no gradient.
    if torch.is_grad_enabled() and not output.requires_grad:
        output.requires_grad_(True)


def calibrate(args, core):
    import modelopt.torch.quantization as mtq
    from megatron.core.packed_seq_params import PackedSeqParams

    sequences = load_calibration_sequences(args)
    device = next(core.parameters()).device

    def forward_loop(model):
        # The LM head is unquantized, so stop at the decoder output instead of
        # materializing full-vocabulary logits.
        post_process = model.post_process
        model.post_process = False
        try:
            with torch.no_grad():
                for tokens in sequences:
                    cu_seqlens = torch.tensor([0, len(tokens)], device=device, dtype=torch.int32)
                    packed_seq_params = PackedSeqParams(
                        cu_seqlens_q=cu_seqlens,
                        cu_seqlens_kv=cu_seqlens,
                        max_seqlen_q=len(tokens),
                        max_seqlen_kv=len(tokens),
                        qkv_format="thd",
                    )
                    model(
                        input_ids=torch.tensor([tokens], device=device),
                        position_ids=None,
                        attention_mask=None,
                        labels=None,
                        packed_seq_params=packed_seq_params,
                    )
        finally:
            model.post_process = post_process

    # Every DP rank calibrates on the same data, so the static scales agree without
    # communication; calibration must not advance the training RNG streams.
    with torch.random.fork_rng(devices=[device]):
        mtq.calibrate(core, algorithm="max", forward_loop=forward_loop)


def load_calibration_sequences(args):
    """Tokenized calibration conversations, optionally cut to their last N tokens."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
    sequences = []
    with open(args.qat_calibration_data) as f:
        for line in f:
            if not line.strip():
                continue
            tokens = tokenizer.apply_chat_template(
                json.loads(line)[args.input_key],
                tokenize=True,
                add_generation_prompt=False,
                return_dict=False,
                **args.apply_chat_template_kwargs,
            )
            if args.qat_calibration_tail_tokens:
                tokens = tokens[-args.qat_calibration_tail_tokens :]
            sequences.append(list(tokens))
            if len(sequences) == args.qat_calibration_samples:
                return sequences
    raise ValueError(
        f"{args.qat_calibration_data} has {len(sequences)} conversations, "
        f"fewer than --qat-calibration-samples={args.qat_calibration_samples}"
    )


def install_projection_scales(args, core, calibrated):
    """Quantize each logical HF projection inside a fused linear_qkv/linear_fc1 with its
    own weight amax, as separately stored projections are and as the rollout engine does."""
    from transformers import AutoConfig

    hf_config = AutoConfig.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
    model_name = args.model_name or type(hf_config).__name__.lower()
    projections = {}
    for name, module in core.named_modules():
        quantizer = getattr(module, "weight_quantizer", None)
        if not name.endswith((".linear_qkv", ".linear_fc1")) or quantizer is None or quantizer._disabled:
            continue
        weight = module.weight.detach()
        groups = logical_row_groups(args, model_name, name, weight.shape)
        # The row digests also pin how the converter cuts the weight, not only the order.
        projections[name] = [[hf_name, _row_digest(rows)] for hf_name, rows in groups]
        row_groups = [rows.to(weight.device) for _, rows in groups]
        if calibrated:
            amax = torch.stack([weight[rows].abs().amax().float() for rows in row_groups])
        else:
            saved = args.qat_resume["recipe"].get("projection_amax", {}).get(name, ())
            if len(saved) != len(row_groups):
                raise ValueError(f"{name} was saved without one weight scale per projection of this layout")
            amax = weight.new_tensor(saved, dtype=torch.float32)
        # ModelOpt's MCore exporter reshapes persistent weight amax buffers by
        # output channels. Projection scales are stored in the QAT recipe instead.
        quantizer.register_buffer("_qat_slice_amax", amax, persistent=False)
        quantizer._qat_row_groups = row_groups
        quantizer._fake_quantize = types.MethodType(_sliced_fake_quantize, quantizer)
    return projections


def logical_row_groups(args, model_name, name, shape):
    """``(HF name, rows)`` of each logical projection the HF converter cuts from a fused MCore weight."""
    from slime.backends.megatron_utils.megatron_to_hf import convert_to_hf

    # Exact in float32 for any realistic number of rows.
    row_ids = torch.arange(shape[0], dtype=torch.float32)[:, None].expand(shape).contiguous()
    converted = convert_to_hf(args, model_name, f"module.module.{name}.weight", row_ids)
    return [(hf_name, tensor[:, 0].long()) for hf_name, tensor in converted]


def _row_digest(rows):
    return hashlib.sha256(rows.cpu().numpy().tobytes()).hexdigest()[:16]


def _sliced_fake_quantize(self, inputs):
    outputs = torch.empty_like(inputs)
    amax = self._amax
    try:
        for rows, slice_amax in zip(self._qat_row_groups, self._qat_slice_amax, strict=True):
            self._amax = slice_amax
            outputs[rows] = type(self)._fake_quantize(self, inputs[rows])
    finally:
        self._amax = amax
    return outputs
