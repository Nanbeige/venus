"""CLI arguments for Venus NVFP4 / FP8 / INT4 QAT and QAD."""

from __future__ import annotations

import argparse
import os
from typing import Any


def add_venus_qat_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach Venus QAT/QAD flags to Slime's argument parser."""
    parser.add_argument(
        "--qat-format",
        type=str,
        choices=["nvfp4", "fp8", "int4"],
        default=None,
        help="Enable quantization-aware training (ModelOpt NVFP4/FP8 or dense INT4 fake-QAT).",
    )
    parser.add_argument(
        "--qat-calibration-data",
        type=str,
        default=None,
        help="JSONL of calibration conversations used for static scale initialization on a fresh QAT run.",
    )
    parser.add_argument("--qat-calibration-samples", type=int, default=16)
    parser.add_argument(
        "--qat-calibration-tail-tokens",
        type=int,
        default=None,
        help="Calibrate on only the last N tokens of each conversation.",
    )
    parser.add_argument(
        "--qat-unquantized-layers",
        nargs="*",
        default=[],
        help="Module-name globs (e.g. '*layers.0.*') whose linears stay in BF16.",
    )
    parser.add_argument(
        "--qat-fp8-layers",
        nargs="*",
        default=[],
        help="Module-name globs whose linears use per-tensor FP8 instead of --qat-format.",
    )
    parser.add_argument(
        "--qat-teacher-model",
        type=str,
        default=None,
        help="HF checkpoint of the BF16 teacher for QAT/QAD distillation loss.",
    )
    parser.add_argument("--qat-ce-coef", type=float, default=1.0)
    parser.add_argument(
        "--qat-kl-coef",
        type=float,
        default=0.0,
        help="Weight of full-vocabulary KL(teacher || student) in venus.qat.loss.distill_loss.",
    )
    parser.add_argument("--qat-kl-temperature", type=float, default=1.0)
    parser.add_argument(
        "--qat-loss-chunk-size",
        type=int,
        default=64,
        help="Positions per recomputed chunk of full-vocabulary CE/KL.",
    )
    parser.add_argument(
        "--qad-kd-head-tokens",
        type=int,
        default=0,
        help="Also supervise the first N prompt tokens during offline QAD.",
    )
    parser.add_argument(
        "--qad-kd-tail-tokens",
        type=int,
        default=0,
        help="Also supervise the last N prompt tokens during offline QAD.",
    )
    parser.add_argument(
        "--response-only-logits",
        action="store_true",
        default=False,
        help="Compute lm_head logits only on response positions to cut memory during long-context QAT/RL.",
    )
    return parser


def validate_venus_qat_args(args: Any) -> None:
    """Validate QAT/QAD and response-only-logits constraints."""
    if getattr(args, "response_only_logits", False):
        if getattr(args, "context_parallel_size", 1) > 1 or getattr(args, "pipeline_model_parallel_size", 1) > 1:
            raise ValueError("--response-only-logits requires context and pipeline parallel size 1")
        if getattr(args, "sequence_parallel", False) and getattr(args, "tensor_model_parallel_size", 1) > 1:
            raise ValueError(
                "--response-only-logits does not support --sequence-parallel with tensor parallel size > 1"
            )
        if (
            getattr(args, "use_opd", False)
            or getattr(args, "enable_mtp_training", False)
            or getattr(args, "use_score_centering", False)
            or getattr(args, "rollout_top_p", 1.0) < 1
        ):
            raise ValueError(
                "--response-only-logits does not support OPD, MTP training, score centering or rollout top-p"
            )
    qat_format = getattr(args, "qat_format", None)
    if qat_format in ("nvfp4", "fp8"):
        from venus.qat.config import resume_state
        from venus.qat.config import validate_args as validate_modelopt_qat_args

        args.qat_resume = resume_state(args)
        validate_modelopt_qat_args(args)
    elif qat_format == "int4":
        if getattr(args, "fp8", False):
            raise ValueError("--qat-format int4 cannot be combined with Transformer Engine --fp8 training")
        os.environ["OPEN_TRAINING_INT4_FAKE_QAT_FLAG"] = "1"


__all__ = ["add_venus_qat_arguments", "validate_venus_qat_args"]
