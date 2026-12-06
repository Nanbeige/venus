from __future__ import annotations

import asyncio
import math
import time
from typing import Any

from venus.opd.recipes.gopd_exopd import reward_kl_decomposition, write_jsonl

from .common import (
    collect_outcome_rewards,
    ensure_opd_aux,
    normalize_training_rewards,
    signal_config,
    strategy_config,
    task_reward,
)
from .teacher import attach_teacher_signal, score_teacher


def _reference_config(args: Any) -> tuple[str, str, float, str, bool]:
    config = signal_config(args)
    reference = config.get("reference") or {}
    if not isinstance(reference, dict):
        raise TypeError("opd_signal_config.reference must be a mapping.")
    url = str(reference.get("url") or "")
    model_id = str(reference.get("model_id") or "none")
    timeout = float(reference.get("request_timeout", config.get("request_timeout", 3600.0)) or 3600.0)
    diagnostics_path = str(config.get("diagnostics_path") or "")
    train_outcome_reward = bool(config.get("train_outcome_reward", False))
    return url, model_id, timeout, diagnostics_path, train_outcome_reward


async def reward_func(args: Any, sample: Any, **kwargs) -> float:
    del kwargs
    configured_scale = strategy_config(args).get("reward_scale")
    if configured_scale is None:
        configured_scale = getattr(args, "opd_reward_scale", 1.0)
    reward_scale = float(1.0 if configured_scale is None else configured_scale)
    reference_url, reference_model_id, timeout, diagnostics_path, _ = _reference_config(args)
    if not reference_url and not math.isclose(reward_scale, 1.0):
        raise ValueError("G-OPD with opd_reward_scale != 1 requires opd_signal_config.reference.url.")

    topk = int(getattr(args, "opd_monitor_topk", 0) or 0)
    teacher_task = score_teacher(args, sample, topk=topk, timeout=timeout)
    reference_task = (
        score_teacher(
            args,
            sample,
            url=reference_url,
            topk=0,
            timeout=timeout,
            service_role="reference",
        )
        if reference_url
        else None
    )
    if reference_task is None:
        teacher_signal = await teacher_task
        reference_signal = None
    else:
        teacher_signal, reference_signal = await asyncio.gather(teacher_task, reference_task)

    attach_teacher_signal(sample, teacher_signal)
    aux = ensure_opd_aux(sample)
    if reference_signal is not None:
        aux["reference_log_probs"] = reference_signal.log_probs
    else:
        aux.pop("reference_log_probs", None)
    aux["reference_model_id"] = reference_model_id
    aux["reward_scale"] = reward_scale
    if reference_signal is not None and reference_signal.log_probs.numel() != teacher_signal.log_probs.numel():
        raise ValueError(
            "G-OPD teacher/reference response alignment mismatch: "
            f"{teacher_signal.log_probs.numel()} != {reference_signal.log_probs.numel()}."
        )

    if getattr(sample, "train_metadata", None) is None:
        sample.train_metadata = {}
    sample.train_metadata["gopd"] = {
        "reward_scale": reward_scale,
        "reference_model_id": reference_model_id,
        "has_reference_log_probs": reference_signal is not None,
    }

    outcome_reward = await task_reward(args, sample)
    aux["outcome_reward"] = outcome_reward
    if diagnostics_path:
        rollout_log_probs = getattr(sample, "rollout_log_probs", None)
        write_jsonl(
            diagnostics_path,
            {
                "time": time.time(),
                "prompt_id": getattr(sample, "index", None),
                "response_length": getattr(sample, "response_length", 0),
                "reward_scale": reward_scale,
                "reference_model_id": reference_model_id,
                "teacher_calls": 1,
                "reference_calls": int(reference_signal is not None),
                "reward_kl_decomposition": reward_kl_decomposition(
                    teacher_log_probs=teacher_signal.log_probs.tolist(),
                    reference_log_probs=None if reference_signal is None else reference_signal.log_probs.tolist(),
                    student_log_probs=None if rollout_log_probs is None else list(rollout_log_probs),
                    reward_scale=reward_scale,
                ),
            },
        )
    return outcome_reward


def post_process_rewards(args: Any, samples: list[Any], **kwargs):
    del kwargs
    raw_rewards = collect_outcome_rewards(args, samples)
    _, _, _, _, train_outcome_reward = _reference_config(args)
    training_rewards = raw_rewards if train_outcome_reward else [0.0] * len(raw_rewards)
    return normalize_training_rewards(args, raw_rewards, training_rewards)
