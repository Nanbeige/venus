"""Black-box Rubric On-Policy Distillation (ROPD) reward callback.

Pipeline per prompt group:
1. Sample `teacher_count` reference solutions from the teacher endpoint.
2. Induce a structured weighted verification rubric contrasting teacher & student answers.
3. Score a blind shuffled pool of student (+ optional teacher) responses against the rubric.
4. Persist rubric/verifier/rollout diagnostics and guard against excessive failure rates.

Reference:
    Zhepei Hong, Yukai Wang, Mao Zheng, Mingyang Song, Gengsheng Li, Houcheng Jiang,
    Dan Zhang, Haiyun Guo, Junfeng Fang, and Tat-Seng Chua.
    *Rethinking Black-Box On-Policy Distillation: A Rubric-based Analysis* (2026).
    https://arxiv.org/abs/2605.07396
    Official repository: https://github.com/Peregrine123/ROPD_official (Apache-2.0)
"""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..signals.common import config_mapping
from .ropd_client import BlackBoxROPDGenerator, SGLangTextClient, config_from_args
from .ropd_core import (
    Rubric,
    VerificationResult,
    normalize_rewards_by_group,
    rubric_specificity_report,
    rubric_teacher_agreement,
    stable_prompt_id,
)
from .ropd_logging import (
    artifact_dir_from_env,
    write_failure_record,
    write_rollout_record,
    write_rubric_record,
    write_verifier_record,
)

_FAILURE_LOCK = threading.Lock()
_GROUPS_SEEN = 0
_GROUPS_FAILED = 0
_GROUPS_VALID = 0


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return default
    return float(value)


def _signal_config(args: Any) -> dict[str, Any]:
    return config_mapping(args, "opd_signal_config")


def _signal_value(args: Any, key: str, attr: str, env: str, default: Any) -> Any:
    signal = _signal_config(args)
    if key in signal:
        return signal[key]
    value = getattr(args, attr, None)
    if value is not None:
        return value
    return os.environ.get(env, default)


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)


def _artifact_dir(args: Any):
    value = _signal_config(args).get("artifact_dir")
    return artifact_dir_from_env(None if value is None else str(value))


def _flatten_samples(samples: Sequence[Any]) -> list[Any]:
    flat: list[Any] = []
    for sample in samples:
        if isinstance(sample, list):
            flat.extend(_flatten_samples(sample))
        else:
            flat.append(sample)
    return flat


def _question_from_sample(sample: Any) -> str:
    metadata = getattr(sample, "metadata", None)
    if isinstance(metadata, dict):
        for key in ("question", "raw_prompt", "original_prompt", "problem"):
            value = metadata.get(key)
            if value:
                return str(value)
    return str(getattr(sample, "prompt", ""))


def _prompt_id_from_sample(sample: Any) -> str:
    metadata = getattr(sample, "metadata", None)
    if isinstance(metadata, dict):
        for key in ("prompt_id", "uid", "id", "problem_id"):
            value = metadata.get(key)
            if value is not None:
                return str(value)
    return stable_prompt_id(getattr(sample, "prompt", ""), getattr(sample, "group_index", None))


def _finish_reason(sample: Any) -> str | None:
    status = getattr(sample, "status", None)
    if status is None:
        return None
    return getattr(status, "value", str(status))


def _rule_correctness(sample: Any) -> float | None:
    label = getattr(sample, "label", None)
    if label is None:
        return None
    try:
        from slime.rollout.rm_hub.deepscaler import get_deepscaler_rule_based_reward
    except Exception:
        return None
    try:
        return float(get_deepscaler_rule_based_reward(getattr(sample, "response", "") or "", label))
    except Exception:
        return None


def _metadata(sample: Any) -> dict[str, Any]:
    value = getattr(sample, "metadata", None)
    if not isinstance(value, dict):
        value = {}
        sample.metadata = value
    return value


@dataclass(frozen=True, slots=True)
class _RopdGroupContext:
    args: Any
    group: list[Any]
    prompt_id: str
    question: str
    student_responses: list[str]
    teacher_count: int
    include_teacher: bool
    artifact_dir: Any
    group_seen: int


@dataclass(frozen=True, slots=True)
class _RopdGroupOutcome:
    teacher_responses: Sequence[str]
    rubric: Rubric
    ordered_student_scores: list[VerificationResult]
    student_score_values: list[float]
    verifier_rows: list[dict[str, Any]]
    per_rubric_stats: list[dict[str, Any]]
    agreement: dict[str, Any]
    teacher_calls: int
    group_stats: dict[str, Any]


def _build_group_context(args: Any, group: list[Any]) -> _RopdGroupContext:
    group_seen, _ = _record_group_seen()
    return _RopdGroupContext(
        args=args,
        group=group,
        prompt_id=_prompt_id_from_sample(group[0]),
        question=_question_from_sample(group[0]),
        student_responses=[getattr(sample, "response", "") or "" for sample in group],
        teacher_count=int(_signal_value(args, "teacher_answers", "ropd_teacher_answers", "ROPD_TEACHER_ANSWERS", 4)),
        include_teacher=_as_bool(
            _signal_value(
                args,
                "blind_pool_include_teacher",
                "ropd_blind_pool_include_teacher",
                "ROPD_BLIND_POOL_INCLUDE_TEACHER",
                True,
            )
        ),
        artifact_dir=_artifact_dir(args),
        group_seen=group_seen,
    )


def _public_rollout_record(
    ctx: _RopdGroupContext,
    outcome: _RopdGroupOutcome,
    sample: Any,
    score: VerificationResult,
    correctness: float | None,
) -> dict[str, Any]:
    response_length = int(getattr(sample, "response_length", 0) or 0)
    rubric_score = float(score.pass_rate)
    return {
        "prompt_id": ctx.prompt_id,
        "student_response": getattr(sample, "response", "") or "",
        "teacher_response": list(outcome.teacher_responses),
        "response_length": response_length,
        "finish_reason": _finish_reason(sample),
        "student_logprob": getattr(sample, "rollout_log_probs", None),
        "teacher_logprob": getattr(sample, "teacher_log_probs", None),
        "student_entropy": None,
        "teacher_entropy": None,
        "topk_overlap": None,
        "overlap_mass": None,
        "per_token_reward": {"value": rubric_score, "broadcast_length": response_length},
        "sequence_return": rubric_score,
        "reverse_kl_estimator": None,
        "forward_kl": None,
        "loss": None,
        "grad_norm": None,
        "loss_scale": None,
        "clip_ratio": None,
        "mask_ratio": None,
        "nan_or_inf_count": None,
        "verifier_correct": correctness,
        "pass_at_k": None,
        "avg_at_k": None,
        "correct_return_margin": None,
        "teacher_calls": outcome.teacher_calls,
        "cache_hit_rate": 0.0,
        "local_group_stats": outcome.group_stats,
        "local_valid_rubric_group_count": outcome.group_stats["local_groups_valid"],
        "local_failure_rate": outcome.group_stats["local_failure_rate"],
        "gpu_hours": None,
        "wall_clock_seconds": None,
        "peak_memory_gb": None,
        "tokens_per_second": None,
        "rubric_text": outcome.rubric.to_dict(),
        "rubric_version": f"{outcome.rubric.schema_version}:{outcome.rubric.prompt_template_version}",
        "rubric_score": rubric_score,
        "rubric_teacher_agreement": outcome.agreement,
        "rubric_correctness_auc": None,
        "verifier_judgements": score.to_dict(),
    }


def _summarize_scored_pool(
    ctx: _RopdGroupContext,
    teacher_responses: Sequence[str],
    rubric: Rubric,
    scored_pool: Sequence[tuple[Any, VerificationResult]],
) -> _RopdGroupOutcome:
    student_scores: dict[int, VerificationResult] = {}
    teacher_scores: list[float] = []
    verifier_rows: list[dict[str, Any]] = []
    for entry, score in scored_pool:
        verifier_rows.append({**entry.to_private_dict(), "score": score.to_dict()})
        if entry.role == "student":
            student_scores[entry.original_index] = score
        elif entry.role == "teacher":
            teacher_scores.append(float(score.pass_rate))
    ordered_student_scores = [student_scores[i] for i in range(len(ctx.group))]
    student_score_values = [float(score.pass_rate) for score in ordered_student_scores]
    return _RopdGroupOutcome(
        teacher_responses=teacher_responses,
        rubric=rubric,
        ordered_student_scores=ordered_student_scores,
        student_score_values=student_score_values,
        verifier_rows=verifier_rows,
        per_rubric_stats=_per_rubric_pass_stats(rubric, scored_pool),
        agreement=rubric_teacher_agreement(teacher_scores, student_score_values),
        teacher_calls=ctx.teacher_count + 1 + len(scored_pool),
        group_stats=_record_group_valid(),
    )


def _persist_group_artifacts_and_rewards(ctx: _RopdGroupContext, outcome: _RopdGroupOutcome) -> None:
    write_rubric_record(
        ctx.artifact_dir,
        {
            "prompt_id": ctx.prompt_id,
            "question": ctx.question,
            "teacher_responses": list(outcome.teacher_responses),
            "student_responses": list(ctx.student_responses),
            "student_response_count": len(ctx.student_responses),
            "rubric": outcome.rubric.to_dict(),
            "rubric_specificity": rubric_specificity_report(
                outcome.rubric, ctx.question, outcome.teacher_responses, ctx.student_responses
            ),
            "per_rubric_pass_stats": outcome.per_rubric_stats,
            "teacher_calls": outcome.teacher_calls,
            "cache_hit_rate": 0.0,
            "local_group_stats": outcome.group_stats,
            "local_valid_rubric_group_count": outcome.group_stats["local_groups_valid"],
            "local_failure_rate": outcome.group_stats["local_failure_rate"],
        },
    )
    write_verifier_record(
        ctx.artifact_dir,
        {
            "prompt_id": ctx.prompt_id,
            "blind_pool": outcome.verifier_rows,
            "agreement": outcome.agreement,
            "per_rubric_pass_stats": outcome.per_rubric_stats,
            "include_teacher": ctx.include_teacher,
        },
    )
    for i, (sample, score) in enumerate(zip(ctx.group, outcome.ordered_student_scores, strict=True)):
        correctness = _rule_correctness(sample)
        meta = _metadata(sample)
        meta["ropd"] = {
            "prompt_id": ctx.prompt_id,
            "rubric_version": f"{outcome.rubric.schema_version}:{outcome.rubric.prompt_template_version}",
            "rubric_score": float(score.pass_rate),
            "rubric_weighted_score": int(score.weighted_score),
            "rubric_max_weighted_sum": outcome.rubric.max_weighted_sum,
            "rubric_teacher_agreement": outcome.agreement,
            "verifier_correct": correctness,
            "reward_source": "rubric",
        }
        meta["raw_reward"] = float(score.pass_rate)
        sample.reward = float(score.pass_rate)
        write_rollout_record(
            ctx.artifact_dir,
            _public_rollout_record(ctx, outcome, sample, score, correctness)
            | {"student_index": i, "per_rubric_pass_stats": outcome.per_rubric_stats},
        )


async def score_ropd_group(
    args: Any,
    samples: Sequence[Any],
    *,
    generator: BlackBoxROPDGenerator | None = None,
) -> list[float]:
    """Score one prompt group with ROPD's black-box rubric reward."""
    group = _flatten_samples(list(samples))
    if not group:
        return []
    pipeline = str(_signal_config(args).get("pipeline", "builtin")).strip().lower()
    if generator is None and pipeline == "official":
        return await _score_official_ropd_group(args, group)

    ctx = _build_group_context(args, group)
    owned_client: SGLangTextClient | None = None
    if generator is None:
        owned_client = SGLangTextClient(config_from_args(args))
        generator = BlackBoxROPDGenerator(owned_client)

    try:
        teacher_responses = await generator.generate_teacher_responses(ctx.question, ctx.teacher_count)
        rubric = await generator.induce_rubric(ctx.question, teacher_responses, ctx.student_responses)
        scored_pool = await generator.score_blind_pool(
            ctx.question,
            rubric,
            teacher_responses,
            ctx.student_responses,
            prompt_id=ctx.prompt_id,
            include_teacher=ctx.include_teacher,
        )
    except Exception as exc:
        return _skip_failed_group(ctx, exc)
    finally:
        if owned_client is not None:
            await owned_client.close()

    outcome = _summarize_scored_pool(ctx, teacher_responses, rubric, scored_pool)
    _persist_group_artifacts_and_rewards(ctx, outcome)
    return outcome.student_score_values


async def _score_official_ropd_group(args: Any, group: Sequence[Any]) -> list[float]:
    """Unsupported placeholder for external ROPD judge backends not bundled in open Venus."""
    del args, group
    raise NotImplementedError(
        "External official ROPD judge backend is not bundled; use the built-in Venus ROPD client backend."
    )


def _per_rubric_pass_stats(
    rubric: Rubric,
    scored_pool: Sequence[tuple[Any, VerificationResult]],
) -> list[dict[str, Any]]:
    rows = []
    for idx, item in enumerate(rubric.items):
        teacher_values = []
        student_values = []
        for entry, score in scored_pool:
            passed = bool(score.judgements[idx])
            if entry.role == "teacher":
                teacher_values.append(passed)
            elif entry.role == "student":
                student_values.append(passed)
        teacher_rate = _bool_mean(teacher_values)
        student_rate = _bool_mean(student_values)
        gap = None if teacher_rate is None or student_rate is None else teacher_rate - student_rate
        rows.append(
            {
                "criterion_id": item.criterion_id,
                "category": item.category,
                "weight": item.weight,
                "teacher_pass_rate": teacher_rate,
                "student_pass_rate": student_rate,
                "teacher_student_pass_gap": gap,
                "student_regression_rate": None if gap is None else max(0.0, gap),
                "teacher_count": len(teacher_values),
                "student_count": len(student_values),
            }
        )
    return rows


def _bool_mean(values: Sequence[bool]) -> float | None:
    if not values:
        return None
    return sum(1 for value in values if value) / len(values)


def _record_group_seen() -> tuple[int, int]:
    global _GROUPS_SEEN
    with _FAILURE_LOCK:
        _GROUPS_SEEN += 1
        return _GROUPS_SEEN, _GROUPS_FAILED


def _group_stats_unlocked() -> dict[str, Any]:
    completed = _GROUPS_VALID + _GROUPS_FAILED
    return {
        "local_groups_seen": _GROUPS_SEEN,
        "local_groups_valid": _GROUPS_VALID,
        "local_groups_failed": _GROUPS_FAILED,
        "local_groups_completed": completed,
        "local_failure_rate": (_GROUPS_FAILED / completed) if completed else 0.0,
    }


def _record_group_valid() -> dict[str, Any]:
    global _GROUPS_VALID
    with _FAILURE_LOCK:
        _GROUPS_VALID += 1
        return _group_stats_unlocked()


def _record_group_failed() -> dict[str, Any]:
    global _GROUPS_FAILED
    with _FAILURE_LOCK:
        _GROUPS_FAILED += 1
        return _group_stats_unlocked()


def _skip_failed_group(ctx: _RopdGroupContext, error: Exception) -> list[float]:
    group_stats = _record_group_failed()
    write_failure_record(
        ctx.artifact_dir,
        {
            "prompt_id": ctx.prompt_id,
            "question": ctx.question,
            "error_type": type(error).__name__,
            "error": str(error),
            "group_size": len(ctx.group),
            "teacher_count": ctx.teacher_count,
            "include_teacher": ctx.include_teacher,
            "groups_seen_before_failure": ctx.group_seen,
            **group_stats,
            "action": "skip_prompt_group_remove_sample",
        },
    )
    for i, sample in enumerate(ctx.group):
        meta = _metadata(sample)
        meta["ropd"] = {
            "prompt_id": ctx.prompt_id,
            "reward_source": "rubric",
            "ropd_skipped": True,
            "skip_reason": str(error),
            "local_failure_rate": group_stats["local_failure_rate"],
            "local_group_stats": group_stats,
        }
        sample.remove_sample = True
        sample.reward = 0.0
        write_rollout_record(
            ctx.artifact_dir,
            {
                "prompt_id": ctx.prompt_id,
                "student_index": i,
                "student_response": getattr(sample, "response", "") or "",
                "response_length": int(getattr(sample, "response_length", 0) or 0),
                "finish_reason": _finish_reason(sample),
                "reward_source": "rubric",
                "ropd_skipped": True,
                "sequence_return": None,
                "rubric_score": None,
                "rubric_text": None,
                "rubric_version": None,
                "rubric_teacher_agreement": None,
                "rubric_correctness_auc": None,
                "local_group_stats": group_stats,
                "local_valid_rubric_group_count": group_stats["local_groups_valid"],
                "local_failure_rate": group_stats["local_failure_rate"],
            },
        )
    if _should_abort_for_failure_rate(group_stats, ctx.args):
        raise RuntimeError(
            "ROPD failure-rate guard triggered: "
            f"failed={group_stats['local_groups_failed']} "
            f"completed={group_stats['local_groups_completed']} "
            f"failure_rate={group_stats['local_failure_rate']:.3f}. "
            "No fallback rubric/reward was used."
        )
    return [0.0] * len(ctx.group)


def _should_abort_for_failure_rate(group_stats: dict[str, Any], args: Any = None) -> bool:
    guard: dict[str, Any] = {}
    if args is not None:
        value = _signal_config(args).get("failure_guard") or {}
        if not isinstance(value, dict):
            raise TypeError("opd_signal_config.failure_guard must be a mapping")
        guard = value
    enabled = guard.get("enabled", _env_bool("ROPD_ABORT_ON_EXCESSIVE_FAILURE_RATE", True))
    if not _as_bool(enabled):
        return False
    completed = int(group_stats.get("local_groups_completed") or 0)
    min_groups = int(guard.get("min_groups", _env_int("ROPD_FAILURE_ABORT_MIN_GROUPS", 8)))
    if completed < min_groups:
        return False
    failure_rate = float(group_stats.get("local_failure_rate") or 0.0)
    max_rate = float(guard.get("max_rate", _env_float("ROPD_FAILURE_ABORT_MAX_RATE", 0.95)))
    return failure_rate > max_rate


async def reward_func(args: Any, sample_or_samples: Any, **kwargs: Any) -> float | list[float]:
    """Slime custom RM entrypoint.

    ROPD is a group reward: enable slime's --group-rm so this function receives
    all rollouts for the same prompt. A single-sample fallback is kept only for
    interface compatibility and should not be used for final ROPD runs.
    """

    if isinstance(sample_or_samples, list):
        return await score_ropd_group(args, sample_or_samples)
    allow_single = _signal_value(
        args,
        "allow_single_sample_fallback",
        "ropd_allow_single_sample_fallback",
        "ROPD_ALLOW_SINGLE_SAMPLE_FALLBACK",
        False,
    )
    if not _as_bool(allow_single):
        raise ValueError("ROPD reward requires --group-rm so rubrics are shared across prompt rollouts.")
    scores = await score_ropd_group(args, [sample_or_samples])
    return scores[0]


def post_process_rewards(args: Any, samples: list[Any], **kwargs: Any):
    flat_samples = _flatten_samples(samples)
    raw_rewards = [float(sample.get_reward_value(args)) for sample in flat_samples]
    normalize = bool(getattr(args, "rewards_normalization", True)) and getattr(
        args, "advantage_estimator", "grpo"
    ) in [
        "grpo",
        "gspo",
        "cispo",
        "reinforce_plus_plus_baseline",
    ]
    if not normalize:
        return raw_rewards, raw_rewards
    group_ids = [
        getattr(sample, "group_index", None) if getattr(sample, "group_index", None) is not None else i
        for i, sample in enumerate(flat_samples)
    ]
    # Group reward normalization assumes group_index maps to the same prompt; mismatched groups would normalize scores across unrelated prompts.
    rewards = normalize_rewards_by_group(
        raw_rewards,
        group_ids,
        std_normalization=getattr(args, "advantage_estimator", "grpo") in ["grpo", "gspo", "cispo"]
        and bool(getattr(args, "grpo_std_normalization", True)),
    )
    return raw_rewards, rewards
