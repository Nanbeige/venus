"""QAT recipe and argument checks; importable without ModelOpt or a GPU."""

import json
import math
import os
import re
from copy import deepcopy
from pathlib import Path

# Modules that stay in BF16: embeddings, the LM head, vision towers and the small
# GDN projections/convolution that feed the recurrent state directly.
UNQUANTIZED_MODULES = (
    "*output_layer*",
    "*word_embeddings*",
    "*vision*",
    "*visual*",
    "*linear_attn.conv1d*",
    "*linear_attn.in_proj_a*",
    "*linear_attn.in_proj_b*",
    "*output_quantizer*",
    "*bmm_quantizer*",
)
FP8_PER_TENSOR = {"num_bits": (4, 3), "axis": None}
# <save>/qat_recipe/iter_NNNNNNN.json: each checkpoint's quantization recipe, written before it.
RECIPE_DIR = "qat_recipe"
ROLLOUT_QUANT_METHOD = "venus_modelopt_qdq"
QAD_ROLLOUT = "venus.qat.qad.generate_rollout"


def _validate_rollout_qdq_args(args) -> None:
    # The rollout engine runs venus.qat.sglang_qdq on one GPU per engine and
    # receives the scales together with every full in-memory weight update.
    if args.rollout_num_gpus_per_engine != 1:
        raise ValueError("QAT rollout QDQ currently requires --rollout-num-gpus-per-engine=1")
    if getattr(args, "sglang_quantization", None) is not None:
        raise ValueError("QAT rollout runs QDQ on BF16 weights; unset --sglang-quantization")
    if not getattr(args, "sglang_disable_cuda_graph", False):
        raise ValueError("QAT rollout QDQ requires --sglang-disable-cuda-graph")
    if args.update_weight_mode != "full" or args.update_weight_transport == "disk":
        raise ValueError("QAT rollout QDQ requires full in-memory weight updates")
    if args.qat_unquantized_layers or args.qat_fp8_layers:
        raise ValueError(
            "The rollout engine applies --qat-format to every linear; per-layer overrides need --debug-train-only"
        )


def validate_args(args):
    for name in (
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "context_parallel_size",
        "expert_model_parallel_size",
    ):
        if getattr(args, name) != 1:
            raise ValueError(f"--qat-format currently requires --{name.replace('_', '-')}=1")
    if "1" in (os.environ.get("OPEN_TRAINING_INT4_FAKE_QAT_FLAG"), os.environ.get("OPEN_TRAINING_INT8_FAKE_QAT_FLAG")):
        raise ValueError("--qat-format cannot be combined with dense INT4/INT8 fake-quant QAT")
    if args.fp8:
        raise ValueError("--qat-format cannot be combined with Transformer Engine --fp8 training")
    if args.qat_calibration_data is None:
        raise ValueError("--qat-format requires --qat-calibration-data")
    for name in ("qat_kl_coef", "qat_ce_coef", "qat_kl_temperature"):
        if not finite_number(getattr(args, name)):
            raise ValueError(f"--{name.replace('_', '-')} must be a finite number")
    if min(args.qat_kl_coef, args.qat_ce_coef) < 0 or args.qat_kl_temperature <= 0 or args.qat_loss_chunk_size <= 0:
        raise ValueError("QAT loss coefficients must be non-negative, the temperature and chunk size positive")
    if args.qat_kl_coef > 0 and args.qat_teacher_model is None:
        raise ValueError("--qat-kl-coef > 0 requires --qat-teacher-model")
    if args.rollout_function_path == QAD_ROLLOUT:
        check_qad(
            args.qat_kl_coef,
            args.qat_ce_coef,
            args.n_samples_per_prompt,
            args.qad_kd_head_tokens,
            args.qad_kd_tail_tokens,
        )
        if args.compute_advantages_and_returns:
            raise ValueError("QAD has no rewards for advantages; set --disable-compute-advantages-and-returns")
    if not args.debug_train_only:
        _validate_rollout_qdq_args(args)


def check_qad(kl_coef, ce_coef, n_samples_per_prompt, head_tokens, tail_tokens):
    """QAD settings checked for both the CLI and algorithm.qat in Venus configs."""
    counts = (n_samples_per_prompt, head_tokens, tail_tokens)
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in counts):
        raise ValueError("QAD sample count and KD windows must be integers")
    if not (finite_number(kl_coef) and finite_number(ce_coef)):
        raise ValueError("QAD kl_coef and ce_coef must be finite numbers")
    if not (kl_coef > 0 and ce_coef == 0):
        raise ValueError("QAD minimizes only the KL to the teacher; set kl_coef > 0 and ce_coef 0")
    if n_samples_per_prompt != 1:
        raise ValueError("QAD replays one teacher sample per prompt; set n_samples_per_prompt to 1")
    if head_tokens < 0 or tail_tokens < 0:
        raise ValueError("QAD KD windows must be non-negative")


def quant_config(args, mtq):
    """ModelOpt config that inserts quantizers only; calibration runs after the checkpoint loads."""
    config = deepcopy(mtq.NVFP4_DEFAULT_CFG if args.qat_format == "nvfp4" else mtq.FP8_DEFAULT_CFG)
    overrides = layer_overrides(args) + [(pattern, {"enable": False}) for pattern in UNQUANTIZED_MODULES]
    rules = config["quant_cfg"]
    if isinstance(rules, dict):
        rules.update(overrides)
    else:
        rules.extend({"quantizer_name": pattern, **cfg} for pattern, cfg in overrides)
    config["algorithm"] = None
    return config


def resume_state(args):
    """The checkpoint this run resumes QAT from and its recipe, or None when QAT starts fresh.

    The checkpoint is the one Megatron loads: --load itself if it names an iteration,
    else --ckpt-step or the tracker of --load. A BF16 Megatron checkpoint without
    ModelOpt state starts QAT fresh, like --finetune or an HF checkpoint.
    """
    if args.load is None or args.finetune:
        return None
    root = Path(args.load)
    tracker = root / "latest_checkpointed_iteration.txt"
    if re.fullmatch(r"iter_\d{7}", root.name):
        root, checkpoint = root.parent, root
    elif tracker.is_file():
        step = args.ckpt_step if args.ckpt_step is not None else int(tracker.read_text())
        checkpoint = root / f"iter_{step:07d}"
    else:
        return None
    path = root / RECIPE_DIR / f"{checkpoint.name}.json"
    if path.exists():
        return {"checkpoint": str(checkpoint), "recipe": json.loads(path.read_text())}
    if (checkpoint / "modelopt_state").is_dir():
        raise FileNotFoundError(f"{path} is missing; cannot resume the QAT checkpoint {checkpoint}")
    return None


def check_restored_recipe(resume, recipe):
    """Compare the recipe a resumed run sets up with the one published with its checkpoint."""
    saved = resume["recipe"]
    differing = sorted(key for key in saved.keys() | recipe.keys() if saved.get(key) != recipe.get(key))
    if differing:
        raise ValueError(
            f"{resume['checkpoint']} was trained with a different QAT recipe: {', '.join(differing)} differ"
        )


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def layer_overrides(args):
    """Per-layer precision: keep matching modules in BF16 or quantize them as per-tensor FP8."""
    overrides = [(f"{pattern}*quantizer", {"enable": False}) for pattern in args.qat_unquantized_layers]
    for pattern in args.qat_fp8_layers:
        overrides.append((f"{pattern}*weight_quantizer", dict(FP8_PER_TENSOR)))
        overrides.append((f"{pattern}*input_quantizer", dict(FP8_PER_TENSOR)))
    return overrides
