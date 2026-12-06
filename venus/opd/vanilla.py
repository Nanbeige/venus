"""Pure contracts for vanilla sampled reverse-KL distillation."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch


class OPDAlignmentError(ValueError):
    """Raised when student tokens and teacher scores are not one-to-one aligned."""


def extract_sglang_teacher_log_probs(
    reward: Mapping[str, Any],
    *,
    student_tokens: Sequence[int],
    response_length: int,
) -> torch.Tensor:
    """Decode and align an SGLang prefill response with student response tokens.

    SGLang returns one ``[log_prob, token_id, ...]`` entry per input token and
    uses the first entry as a sentinel without a next-token score. The remaining
    token ids must exactly equal the submitted student tokens from position one.
    """
    if response_length < 0 or response_length > max(len(student_tokens) - 1, 0):
        raise OPDAlignmentError(
            f"OPD response_length={response_length} is incompatible with {len(student_tokens)} student tokens."
        )

    try:
        entries = reward["meta_info"]["input_token_logprobs"]
    except (KeyError, TypeError) as error:
        raise OPDAlignmentError("SGLang teacher response is missing meta_info.input_token_logprobs.") from error

    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise OPDAlignmentError("SGLang input_token_logprobs must be a sequence.")
    scored_entries = entries[1:]
    expected_tokens = [int(token) for token in student_tokens[1:]]
    if len(scored_entries) != len(expected_tokens):
        raise OPDAlignmentError(
            "SGLang teacher score length does not match submitted student tokens: "
            f"teacher={len(scored_entries)}, student={len(expected_tokens)}."
        )

    log_probs: list[float] = []
    teacher_tokens: list[int] = []
    for position, entry in enumerate(scored_entries, start=1):
        if not isinstance(entry, Sequence) or len(entry) < 2:
            raise OPDAlignmentError(f"SGLang teacher score at token position {position} is malformed.")
        try:
            log_probs.append(float(entry[0]))
            teacher_tokens.append(int(entry[1]))
        except (TypeError, ValueError) as error:
            raise OPDAlignmentError(f"SGLang teacher score at token position {position} is malformed.") from error

    if teacher_tokens != expected_tokens:
        mismatch = next(
            i
            for i, pair in enumerate(zip(teacher_tokens, expected_tokens, strict=True), start=1)
            if pair[0] != pair[1]
        )
        raise OPDAlignmentError(
            "SGLang teacher token alignment failed at submitted token position "
            f"{mismatch}: teacher={teacher_tokens[mismatch - 1]}, student={expected_tokens[mismatch - 1]}."
        )

    result = torch.tensor(log_probs[-response_length:] if response_length else [], dtype=torch.float32)
    if not torch.isfinite(result).all():
        raise OPDAlignmentError("SGLang teacher returned a non-finite response log-probability.")
    return result


def sampled_reverse_kl(student_log_probs: torch.Tensor, teacher_log_probs: torch.Tensor) -> torch.Tensor:
    """Return the token-wise Monte Carlo estimator ``log p_student - log p_teacher``."""
    if student_log_probs.ndim != 1 or teacher_log_probs.ndim != 1:
        raise OPDAlignmentError(
            "Vanilla OPD requires one-dimensional response log-probabilities; "
            f"student={tuple(student_log_probs.shape)}, teacher={tuple(teacher_log_probs.shape)}."
        )
    if student_log_probs.shape != teacher_log_probs.shape:
        raise OPDAlignmentError(
            "Vanilla OPD teacher/student shape mismatch: "
            f"student={tuple(student_log_probs.shape)}, teacher={tuple(teacher_log_probs.shape)}."
        )
    if not torch.isfinite(student_log_probs).all() or not torch.isfinite(teacher_log_probs).all():
        raise OPDAlignmentError("Vanilla OPD log-probabilities must all be finite.")
    return student_log_probs - teacher_log_probs.to(device=student_log_probs.device, dtype=student_log_probs.dtype)


def teacher_log_probs_from_reverse_kl(student_log_probs: torch.Tensor, reverse_kl: torch.Tensor) -> torch.Tensor:
    """Recover aligned teacher scores on the student's device and partition."""
    if student_log_probs.shape != reverse_kl.shape:
        raise OPDAlignmentError(
            "Vanilla OPD metric shape mismatch: "
            f"student={tuple(student_log_probs.shape)}, reverse_kl={tuple(reverse_kl.shape)}."
        )
    return student_log_probs - reverse_kl.to(
        device=student_log_probs.device,
        dtype=student_log_probs.dtype,
    )


def apply_sampled_reverse_kl(
    advantage: torch.Tensor,
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    coefficient: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the vanilla sampled reverse-KL penalty to a base advantage."""
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError(f"OPD KL coefficient must be non-negative, got {coefficient}.")
    if advantage.shape != student_log_probs.shape or response_mask.shape != student_log_probs.shape:
        raise OPDAlignmentError(
            "Vanilla OPD advantage/mask shape mismatch: "
            f"advantage={tuple(advantage.shape)}, mask={tuple(response_mask.shape)}, "
            f"student={tuple(student_log_probs.shape)}."
        )
    reverse_kl = sampled_reverse_kl(student_log_probs, teacher_log_probs)
    active = response_mask.to(device=advantage.device, dtype=torch.bool)
    adjusted = torch.where(active, advantage - coefficient * reverse_kl, advantage)
    return adjusted, reverse_kl
