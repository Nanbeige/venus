"""TrOPD teacher-prefix rollout utilities.

The custom generate function in this module implements the paper's off-policy
guidance path: teacher-generated prefix tokens are appended as non-RL response
tokens, then the student continues on-policy from that prefix.

Reference:
    Xingrun Xing, Haoqing Wang, Boyan Gao, Ziheng Li, and Yehui Tang.
    *Trust Region On-Policy Distillation* (2026).
    https://arxiv.org/abs/2606.01249
"""

from __future__ import annotations

import math
from argparse import Namespace
from typing import Any

from slime.rollout.sglang_rollout import GenerateState, _prepare_prompt_ids, generate
from slime.utils.processing_utils import encode_image_for_rollout_engine
from slime.utils.types import Sample
from venus.opd.rollout.teacher_client import get_teacher_client
from venus.opd.signals.common import ensure_opd_aux, signal_config


def _prefix_config(args: Namespace) -> dict[str, Any]:
    value = signal_config(args).get("teacher_prefix") or {}
    if isinstance(value, bool):
        return {"enabled": value}
    if not isinstance(value, dict):
        raise TypeError("opd_signal_config.teacher_prefix must be a mapping or boolean.")
    return dict(value)


def _scheduled_prefix_len(args: Namespace, sample: Sample, sampling_params: dict[str, Any]) -> int:
    config = _prefix_config(args)
    beta = float(config.get("beta", getattr(args, "tropd_prefix_beta", 0.0)) or 0.0)
    max_prefix_len = int(config.get("max_len", getattr(args, "tropd_prefix_max_len", 0)) or 0)
    if not bool(config.get("enabled", beta > 0 and max_prefix_len > 0)) or beta <= 0 or max_prefix_len <= 0:
        return 0

    aux = ensure_opd_aux(sample)
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    rollout_id = next(
        (
            val
            for val in (
                aux.get("rollout_id"),
                metadata.get("tropd_rollout_id"),
                metadata.get("opd_rollout_id"),
                getattr(sample, "rollout_id", None),
                getattr(sample, "index", None),
            )
            if val is not None
        ),
        0,
    )
    num_rollout = max(int(getattr(args, "num_rollout", 1) or 1), 1)
    progress = min(max(float(rollout_id) / max(num_rollout - 1, 1), 0.0), 1.0)
    anneal = 0.5 * (1.0 + math.cos(math.pi * progress))

    student_budget = int(sampling_params.get("max_new_tokens", getattr(args, "rollout_max_response_len", 0)) or 0)
    min_student_tokens = int(
        config.get("min_student_tokens", getattr(args, "tropd_prefix_min_student_tokens", 1)) or 0
    )
    cap = max(student_budget - min_student_tokens, 0)
    return min(int(max_prefix_len * anneal), cap)


async def _generate_teacher_prefix(
    args: Namespace,
    sample: Sample,
    *,
    prompt_ids: list[int],
    max_new_tokens: int,
) -> tuple[list[int], str, dict[str, Any]]:
    config = _prefix_config(args)
    prefix_sampling_params = {
        "temperature": float(config.get("temperature", getattr(args, "tropd_prefix_temperature", 1.0)) or 1.0),
        "top_p": float(config.get("top_p", getattr(args, "tropd_prefix_top_p", 1.0)) or 1.0),
        "max_new_tokens": max_new_tokens,
        "stop": getattr(args, "rollout_stop", None),
        "stop_token_ids": getattr(args, "rollout_stop_token_ids", None),
        "skip_special_tokens": getattr(args, "rollout_skip_special_tokens", False),
        "no_stop_trim": True,
        "spaces_between_special_tokens": False,
    }
    payload: dict[str, Any] = {
        "sampling_params": prefix_sampling_params,
        "return_logprob": True,
    }

    images = sample.multimodal_inputs.get("images") if sample.multimodal_inputs else None
    if images:
        payload["image_data"] = [encode_image_for_rollout_engine(image) for image in images]
        payload["text"] = sample.prompt
    else:
        payload["input_ids"] = prompt_ids

    teacher_url = str(config.get("teacher_url") or getattr(args, "rm_url", "") or "")
    if not teacher_url:
        raise ValueError("TrOPD teacher-prefix generation requires args.rm_url or teacher_prefix.teacher_url.")
    client = get_teacher_client(
        teacher_url,
        timeout_seconds=float(getattr(args, "opd_teacher_timeout_seconds", 3600.0)),
        max_connections=int(getattr(args, "opd_teacher_max_connections", 64)),
        retries=int(getattr(args, "opd_teacher_retries", 3)),
    )
    output = await client.generate(payload)
    meta_info = output.get("meta_info", {})
    token_log_probs = meta_info.get("output_token_logprobs") or []
    tokens = [int(item[1]) for item in token_log_probs]
    return tokens, output.get("text", ""), meta_info


async def generate_with_teacher_prefix(
    args: Namespace,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample:
    if evaluation:
        return await generate(args, sample, sampling_params)

    state = GenerateState(args)
    prompt_ids = _prepare_prompt_ids(sample, state.tokenizer, state.processor)
    if not sample.tokens:
        sample.tokens = list(prompt_ids)

    prefix_len = _scheduled_prefix_len(args, sample, sampling_params)
    actual_prefix_len = 0
    teacher_finished = False
    if prefix_len > 0:
        raw_multimodal = sample.multimodal_inputs or {}
        if any(value is not None for value in raw_multimodal.values()):
            raise NotImplementedError(
                "TrOPD teacher-prefix rollout does not support multimodal samples because "
                "sglang_rollout.generate() replays sample.prompt instead of prefix-extended token ids."
            )
        prefix_tokens, prefix_text, meta_info = await _generate_teacher_prefix(
            args,
            sample,
            prompt_ids=prompt_ids,
            max_new_tokens=prefix_len,
        )
        actual_prefix_len = len(prefix_tokens)
        if actual_prefix_len > 0:
            if (
                getattr(args, "rollout_top_p", 1.0) != 1.0
                and not getattr(args, "use_score_centering", False)
                and sample.rollout_top_p_token_offsets is None
            ):
                sample.rollout_top_p_token_ids = []
                sample.rollout_top_p_token_offsets = [0]
            sample.append_response_tokens(
                args,
                tokens=prefix_tokens,
                trainable=False,
                meta_info=meta_info,
                text=prefix_text,
                update_terminal_info=False,
            )
            teacher_finished = (meta_info.get("finish_reason") or {}).get("type") == "stop"

    if teacher_finished:
        # The teacher ended the trajectory inside the prefix window, so there is nothing for the student to continue.
        sample.status = Sample.Status.COMPLETED
    else:
        # generate() subtracts sample.response_length, which already counts the prefix, from max_new_tokens.
        sample = await generate(args, sample, sampling_params.copy())
    teacher_prefix_mask = [1] * actual_prefix_len + [0] * (sample.response_length - actual_prefix_len)
    aux = ensure_opd_aux(sample)
    aux["teacher_prefix_mask"] = teacher_prefix_mask
    aux["teacher_prefix_token_count"] = actual_prefix_len
    aux["teacher_prefix_len"] = actual_prefix_len
    aux["teacher_prefix_beta"] = float(
        _prefix_config(args).get("beta", getattr(args, "tropd_prefix_beta", 0.0)) or 0.0
    )
    if aux.get("rollout_id") is None:
        aux["rollout_id"] = sample.metadata.get(
            "opd_rollout_id", getattr(sample, "rollout_id", getattr(sample, "index", 0))
        )
    sample.metadata["tropd_teacher_prefix_len_requested"] = prefix_len
    sample.metadata["tropd_teacher_prefix_len"] = actual_prefix_len
    sample.metadata["tropd_teacher_prefix_ratio"] = actual_prefix_len / max(sample.response_length, 1)
    return sample
