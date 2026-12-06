from __future__ import annotations

from typing import Any

from venus.opd.recipes.many_faces import append_sample_log, many_faces_config, teacher_input_ids, write_manifest_once

from .common import collect_outcome_rewards, ensure_opd_aux, normalize_training_rewards, task_reward
from .teacher import attach_teacher_signal, score_teacher


async def reward_func(args: Any, sample: Any, **kwargs) -> float:
    del kwargs
    config = many_faces_config(args)
    original_student_tokens = list(sample.tokens)
    teacher_tokens, teacher_request = teacher_input_ids(sample, config)
    write_manifest_once(
        config,
        {
            "custom_rm_path": "venus.opd.recipes.dispatch.reward_func",
            "custom_reward_post_process_path": "venus.opd.recipes.dispatch.post_process_rewards",
            "rm_url": getattr(args, "rm_url", None),
            "opd_monitor_topk": int(getattr(args, "opd_monitor_topk", 0) or 0),
        },
    )
    teacher_signal = await score_teacher(args, sample, input_ids=teacher_tokens)
    if list(sample.tokens) != original_student_tokens:
        raise RuntimeError("Many Faces PI must not mutate the student rollout token sequence.")
    attach_teacher_signal(sample, teacher_signal)

    outcome_reward = await task_reward(args, sample)
    training_reward = 0.0 if config.zero_rl_reward else outcome_reward
    aux = ensure_opd_aux(sample)
    aux.update(
        {
            "outcome_reward": outcome_reward,
            "pi_type": config.pi_type,
            "pi_prefix_tokens": int(teacher_request.get("pi_prefix_tokens", 0) or 0),
            "teacher_prompt_mode": teacher_request.get("teacher_prompt_mode"),
        }
    )
    append_sample_log(
        config,
        sample,
        reward=outcome_reward,
        rl_reward=training_reward,
        teacher_response=teacher_signal.response,
        teacher_request=teacher_request,
    )
    return training_reward


def post_process_rewards(args: Any, samples: list[Any], **kwargs):
    del kwargs
    config = many_faces_config(args)
    raw_rewards = collect_outcome_rewards(args, samples)
    training_rewards = [0.0] * len(raw_rewards) if config.zero_rl_reward else raw_rewards
    return normalize_training_rewards(args, raw_rewards, training_rewards)
