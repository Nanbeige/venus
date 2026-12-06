"""Many-Faces OPD recipe utilities for teacher top-k caching and schedule metadata.

Reference:
    Siqi Zhu, Xuyan Ye, Hongyu Lu, Weiye Shi, and Ge Liu.
    *The Many Faces of On-Policy Distillation: Pitfalls, Mechanisms, and Fixes* (2026).
    https://arxiv.org/abs/2605.11182
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from venus.opd.signals.common import signal_config, strategy_config

PI_NONE = "none"
PI_SHARED_RULE_CONCISE = "shared_rule_concise"
PI_SHARED_RULE_FORMAT = "shared_rule_format"
PI_INSTANCE_ANSWER = "instance_answer"
PI_INSTANCE_FULL_RESPONSE = "instance_full_response"

VALID_PI_TYPES = {
    PI_NONE,
    PI_SHARED_RULE_CONCISE,
    PI_SHARED_RULE_FORMAT,
    PI_INSTANCE_ANSWER,
    PI_INSTANCE_FULL_RESPONSE,
}


@dataclass(frozen=True)
class ManyFacesConfig:
    enabled: bool
    pi_type: str
    pi_train_available: bool
    pi_test_available: bool
    topk_stop_gradient: bool
    zero_rl_reward: bool
    teacher_adaptation_stage: str
    tokenizer_path: str
    log_path: str
    manifest_path: str
    experiment_name: str
    topk: int


_TOKENIZER: Any | None = None
_TOKENIZER_PATH: str | None = None


def env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def many_faces_config(args: Any | None = None) -> ManyFacesConfig:
    signal = signal_config(args) if args is not None else {}
    strategy = strategy_config(args) if args is not None else {}
    pi = signal.get("pi") or {}
    if not isinstance(pi, dict):
        raise TypeError("opd_signal_config.pi must be a mapping.")

    pi_type = str(
        pi.get("type")
        or _value(args, "many_faces_pi_type", None)
        or _value(args, "opd_pi_type", None)
        or os.environ.get("MANY_FACES_PI_TYPE", PI_NONE)
    )
    pi_type = {
        "shared_rule": PI_SHARED_RULE_CONCISE,
        "instance_specific": PI_INSTANCE_ANSWER,
    }.get(pi_type, pi_type)
    if pi_type not in VALID_PI_TYPES:
        raise ValueError(f"Unsupported MANY_FACES_PI_TYPE={pi_type!r}; expected one of {sorted(VALID_PI_TYPES)}.")

    enabled = bool(signal.get("enabled", env_flag("MANY_FACES_ENABLED", False))) or pi_type != PI_NONE
    train_default = pi_type != PI_NONE
    log_path = str(
        signal.get("log_path") or _value(args, "many_faces_log_path", os.environ.get("MANY_FACES_LOG_PATH", "")) or ""
    )
    manifest_path = str(
        signal.get("manifest_path")
        or _value(args, "many_faces_manifest_path", os.environ.get("MANY_FACES_MANIFEST_PATH", ""))
        or ""
    )

    exp_dir = os.environ.get("MANY_FACES_EXP_DIR", "")
    if exp_dir and not log_path:
        log_path = str(Path(exp_dir) / "logs" / "many_faces_samples.jsonl")
    if exp_dir and not manifest_path:
        manifest_path = str(Path(exp_dir) / "many_faces_manifest.json")

    return ManyFacesConfig(
        enabled=enabled,
        pi_type=pi_type,
        pi_train_available=bool(pi.get("train_available", env_flag("MANY_FACES_PI_TRAIN_AVAILABLE", train_default))),
        pi_test_available=bool(pi.get("test_available", env_flag("MANY_FACES_PI_TEST_AVAILABLE", False))),
        topk_stop_gradient=bool(strategy.get("stop_gradient_topk", env_flag("MANY_FACES_TOPK_STOP_GRADIENT", True))),
        zero_rl_reward=bool(signal.get("zero_rl_reward", env_flag("MANY_FACES_ZERO_RL_REWARD", True))),
        teacher_adaptation_stage=str(
            signal.get("teacher_stage")
            or _value(args, "many_faces_teacher_stage", os.environ.get("MANY_FACES_TEACHER_STAGE", "frozen_external"))
        ),
        tokenizer_path=str(
            pi.get("tokenizer_path")
            or signal.get("tokenizer_path")
            or os.environ.get("MANY_FACES_TOKENIZER_PATH")
            or _value(args, "hf_checkpoint", "")
        ),
        log_path=log_path,
        manifest_path=manifest_path,
        experiment_name=str(signal.get("experiment_name") or os.environ.get("MANY_FACES_EXP_NAME", "")),
        topk=int(
            strategy.get("monitor_topk")
            or getattr(args, "opd_monitor_topk", 0)
            or os.environ.get("MANY_FACES_TOPK", os.environ.get("OPD_MONITOR_TOPK", "64"))
            or 0
        ),
    )


def build_pi_prefix(config: ManyFacesConfig, sample: Any) -> str:
    if not config.enabled or not config.pi_train_available or config.pi_type == PI_NONE:
        return ""

    if config.pi_type == PI_SHARED_RULE_CONCISE:
        return (
            "Training-time privileged rule: solve the math problem concisely and correctly. "
            "Avoid unnecessary elaboration, repeated self-correction, and restating the problem. "
            "Keep only the key reasoning steps needed to reach the answer, and preserve the requested final answer format.\n\n"
        )

    if config.pi_type == PI_SHARED_RULE_FORMAT:
        return (
            "Training-time privileged rule: produce a well-formed solution and put the final answer exactly in the requested "
            "boxed or Answer format. Do not emit malformed thinking-control tokens.\n\n"
        )

    if config.pi_type == PI_INSTANCE_ANSWER:
        label = _sample_label(sample)
        if label is None or str(label) == "":
            raise ValueError("instance_answer PI requires sample.label.")
        return (
            "Training-time privileged information for this example: the final answer is "
            f"{label}. Use this information only to guide the teacher distribution; the student will not receive it at test time.\n\n"
        )

    if config.pi_type == PI_INSTANCE_FULL_RESPONSE:
        response = _sample_reference_response(sample)
        if not response:
            raise ValueError(
                "instance_full_response PI requires a reference/full response field; no fallback is used because that would mock the paper setting."
            )
        return (
            "Training-time privileged full solution for this example. The student will not receive this at test time.\n\n"
            f"{response}\n\n"
        )

    raise ValueError(f"Unhandled PI type: {config.pi_type}")


def teacher_input_ids(sample: Any, config: ManyFacesConfig) -> tuple[list[int], dict[str, Any]]:
    original_tokens = _as_int_list(sample.tokens)
    prefix = build_pi_prefix(config, sample)
    if not prefix:
        return original_tokens, {"pi_prefix": "", "pi_prefix_tokens": 0, "teacher_prompt_mode": "student_prompt"}

    response_length = int(getattr(sample, "response_length", 0) or 0)
    if response_length < 0 or response_length > len(original_tokens):
        raise ValueError(f"Many Faces response_length must be in [0, {len(original_tokens)}], got {response_length}.")
    raw_prompt = _resolve_raw_prompt(sample)
    if raw_prompt in (None, ""):
        raise ValueError(
            "Many Faces PI conditioning requires sample.prompt so the teacher chat template can be rebuilt exactly."
        )

    tokenizer = _get_tokenizer(config.tokenizer_path)
    if isinstance(raw_prompt, str) and _is_pretemplated_prompt(raw_prompt, tokenizer):
        teacher_prompt = _inject_pi_into_pretemplated_prompt(raw_prompt, prefix, tokenizer)
        teacher_prompt_tokens = _as_int_list(tokenizer.encode(teacher_prompt, add_special_tokens=False))
        prompt_mode = "pretemplated_pi_context_plus_student_response"
    else:
        messages = _teacher_messages(raw_prompt, prefix)
        template_kwargs = dict(getattr(sample, "apply_chat_template_kwargs", None) or {})
        template_kwargs.pop("tokenize", None)
        template_kwargs.pop("add_generation_prompt", None)
        template_kwargs.pop("return_dict", None)
        teacher_prompt_tokens = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            **template_kwargs,
        )
        teacher_prompt_tokens = _as_int_list(teacher_prompt_tokens)
        prompt_mode = "chat_template_pi_context_plus_student_response"
    response_tokens = original_tokens[-response_length:] if response_length else []
    prefix_tokens = _encode_prefix(prefix, config.tokenizer_path)
    return (
        [*teacher_prompt_tokens, *response_tokens],
        {
            "pi_prefix": prefix,
            "pi_prefix_tokens": len(prefix_tokens),
            "teacher_prompt_tokens": len(teacher_prompt_tokens),
            "student_response_tokens_preserved": len(response_tokens),
            "teacher_prompt_mode": prompt_mode,
        },
    )


_CHAT_TEMPLATE_MARKERS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|start_header_id|>",
    "<|begin_of_text|>",
    "<|user|>",
    "<|assistant|>",
    "<start_of_turn>",
    "[INST]",
    "<｜User｜>",
    "<｜Assistant｜>",
)


def _resolve_raw_prompt(sample: Any) -> Any:
    for container in (getattr(sample, "metadata", None), getattr(sample, "extra_info", None)):
        if isinstance(container, Mapping):
            for key in ("raw_prompt", "messages", "prompt_messages", "original_prompt"):
                candidate = container.get(key)
                if isinstance(candidate, list) and candidate and all(isinstance(m, Mapping) for m in candidate):
                    return candidate
    return getattr(sample, "prompt", None)


def _is_pretemplated_prompt(prompt: str, tokenizer: Any) -> bool:
    if any(marker in prompt for marker in _CHAT_TEMPLATE_MARKERS):
        return True
    bos = getattr(tokenizer, "bos_token", None)
    return isinstance(bos, str) and bool(bos) and prompt.startswith(bos)


def _inject_pi_into_pretemplated_prompt(prompt: str, prefix: str, tokenizer: Any) -> str:
    pi_content = prefix.strip()
    chatml_system = "<|im_start|>system\n"
    if chatml_system in prompt:
        return prompt.replace(chatml_system, f"{chatml_system}{pi_content}\n\n", 1)
    if "<|im_start|>" in prompt:
        idx = prompt.index("<|im_start|>")
        return f"{prompt[:idx]}<|im_start|>system\n{pi_content}<|im_end|>\n{prompt[idx:]}"
    bos = getattr(tokenizer, "bos_token", None)
    if isinstance(bos, str) and bos and prompt.startswith(bos):
        return f"{bos}{prefix}{prompt[len(bos):]}"
    return f"{prefix}{prompt}"


def _teacher_messages(raw_prompt: Any, prefix: str) -> list[dict[str, str]]:
    pi_content = prefix.strip()
    if isinstance(raw_prompt, list):
        if not raw_prompt or not all(isinstance(message, dict) for message in raw_prompt):
            raise TypeError("Many Faces list prompts must contain chat-message mappings.")
        messages = [dict(message) for message in raw_prompt]
        if messages[0].get("role") == "system":
            existing = str(messages[0].get("content", "")).strip()
            messages[0]["content"] = f"{pi_content}\n\n{existing}" if existing else pi_content
        else:
            messages.insert(0, {"role": "system", "content": pi_content})
        return messages
    return [
        {"role": "system", "content": pi_content},
        {"role": "user", "content": str(raw_prompt)},
    ]


def write_manifest_once(config: ManyFacesConfig, extra: dict[str, Any] | None = None) -> None:
    if not config.enabled or not config.manifest_path:
        return
    path = Path(config.manifest_path)
    if path.exists():
        return
    payload = {
        **asdict(config),
        "created_at_unix": time.time(),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    }
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        tmp.replace(path)
    except FileExistsError:
        tmp.unlink(missing_ok=True)


def append_sample_log(
    config: ManyFacesConfig,
    sample: Any,
    *,
    reward: float,
    rl_reward: float | None = None,
    teacher_response: dict[str, Any],
    teacher_request: dict[str, Any],
) -> None:
    if not config.enabled or not config.log_path:
        return

    record = build_sample_record(
        config,
        sample,
        reward=reward,
        rl_reward=rl_reward,
        teacher_response=teacher_response,
        teacher_request=teacher_request,
    )
    path = Path(config.log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")


def build_sample_record(
    config: ManyFacesConfig,
    sample: Any,
    *,
    reward: float,
    rl_reward: float | None = None,
    teacher_response: dict[str, Any],
    teacher_request: dict[str, Any],
) -> dict[str, Any]:
    teacher_logprob = _tensorish_to_list(getattr(sample, "teacher_log_probs", None))
    student_logprob = _first_attr_list(
        sample,
        "student_log_probs",
        "log_probs",
        "logprobs",
        "response_log_probs",
        "old_log_probs",
    )
    per_token_reward = _per_token_delta(teacher_logprob, student_logprob)
    reverse_kl_estimator = None
    if per_token_reward:
        reverse_kl_estimator = -sum(per_token_reward) / max(len(per_token_reward), 1)

    teacher_topk_ids = _tensorish_to_list(getattr(sample, "teacher_topk_ids", None))
    teacher_topk_log_probs = _tensorish_to_list(getattr(sample, "teacher_topk_log_probs", None))
    student_topk_ids = _first_attr_list(sample, "student_topk_ids", "topk_ids", "rollout_topk_ids")
    student_topk_log_probs = _first_attr_list(
        sample, "student_topk_log_probs", "topk_log_probs", "rollout_topk_log_probs"
    )
    topk_overlap, overlap_mass = _topk_overlap_and_mass(
        teacher_topk_ids,
        teacher_topk_log_probs,
        student_topk_ids,
        student_topk_log_probs,
    )

    response = getattr(sample, "response", None)
    meta_info = teacher_response.get("meta_info", {}) if isinstance(teacher_response, dict) else {}
    return {
        "schema": "many_faces_training_sample_v1",
        "time_unix": time.time(),
        "experiment_name": config.experiment_name,
        "prompt_id": _prompt_id(sample),
        "pi_type": config.pi_type,
        "pi_train_available": config.pi_train_available,
        "pi_test_available": config.pi_test_available,
        "topk_stop_gradient": config.topk_stop_gradient,
        "zero_rl_reward": config.zero_rl_reward,
        "teacher_adaptation_stage": config.teacher_adaptation_stage,
        "teacher_prompt_mode": teacher_request.get("teacher_prompt_mode"),
        "pi_prefix_tokens": teacher_request.get("pi_prefix_tokens", 0),
        "student_response": response,
        "teacher_response": teacher_response.get("text", "") if isinstance(teacher_response, dict) else "",
        "response_length": getattr(sample, "response_length", None),
        "finish_reason": _finish_reason(sample, teacher_response),
        "student_logprob": student_logprob,
        "teacher_logprob": teacher_logprob,
        "student_entropy": _first_attr_value(sample, "student_entropy", "entropy", "response_entropy"),
        "teacher_entropy": _teacher_entropy_from_topk(teacher_topk_log_probs),
        "topk_overlap": topk_overlap,
        "overlap_mass": overlap_mass,
        "per_token_reward": per_token_reward,
        "sequence_return": sum(per_token_reward) if per_token_reward else None,
        "reverse_kl_estimator": reverse_kl_estimator,
        "forward_kl": _first_attr_value(sample, "forward_kl", "opd_forward_kl"),
        "loss": _first_attr_value(sample, "loss", "opd_loss"),
        "grad_norm": _first_attr_value(sample, "grad_norm"),
        "loss_scale": _first_attr_value(sample, "loss_scale"),
        "clip_ratio": _first_attr_value(sample, "clip_ratio"),
        "mask_ratio": _first_attr_value(sample, "mask_ratio"),
        "nan_or_inf_count": _first_attr_value(sample, "nan_or_inf_count"),
        "task_reward": float(reward),
        "rl_reward": float(rl_reward) if rl_reward is not None else float(reward),
        "verifier_correct": float(reward) > 0.0,
        "pass_at_k": None,
        "avg_at_k": None,
        "correct_return_margin": _first_attr_value(sample, "correct_return_margin"),
        "teacher_calls": 1,
        "cache_hit_rate": 0.0,
        "gpu_hours": None,
        "wall_clock_seconds": None,
        "peak_memory_gb": None,
        "tokens_per_second": _first_attr_value(sample, "tokens_per_second", "tokens_per_sec"),
        "teacher_meta_finish_reason": meta_info.get("finish_reason") if isinstance(meta_info, dict) else None,
    }


def _value(args: Any | None, name: str, default: Any) -> Any:
    if args is not None and hasattr(args, name):
        value = getattr(args, name)
        if value is not None:
            return value
    return default


def _sample_label(sample: Any) -> Any:
    label = getattr(sample, "label", None)
    if label is not None:
        return label
    for extra in (getattr(sample, "metadata", None), getattr(sample, "extra_info", None)):
        if isinstance(extra, dict):
            value = extra.get("label") or extra.get("answer")
            if value is not None:
                return value
    return None


def _sample_reference_response(sample: Any) -> str:
    for name in ("reference_response", "full_response", "solution", "target", "answer_text"):
        value = getattr(sample, name, None)
        if value:
            return str(value)
    for extra in (getattr(sample, "metadata", None), getattr(sample, "extra_info", None)):
        if isinstance(extra, dict):
            for name in ("reference_response", "full_response", "solution", "target", "answer_text"):
                value = extra.get(name)
                if value:
                    return str(value)
    return ""


def _prompt_id(sample: Any) -> Any:
    for name in ("prompt_id", "index", "idx", "uid", "sample_id"):
        value = getattr(sample, name, None)
        if value is not None:
            return _jsonable(value)
    for extra in (getattr(sample, "metadata", None), getattr(sample, "extra_info", None)):
        if isinstance(extra, dict):
            for name in ("prompt_id", "index", "idx", "uid", "sample_id"):
                if name in extra:
                    return _jsonable(extra[name])
    return None


def _finish_reason(sample: Any, teacher_response: dict[str, Any]) -> Any:
    for name in ("finish_reason", "stop_reason", "truncated"):
        value = getattr(sample, name, None)
        if value is not None:
            return _jsonable(value)
    if isinstance(teacher_response, dict):
        meta = teacher_response.get("meta_info", {})
        if isinstance(meta, dict):
            return meta.get("finish_reason")
    return None


def _encode_prefix(prefix: str, tokenizer_path: str) -> list[int]:
    tokenizer = _get_tokenizer(tokenizer_path)
    return list(tokenizer.encode(prefix, add_special_tokens=False))


def _get_tokenizer(tokenizer_path: str):
    global _TOKENIZER, _TOKENIZER_PATH
    if _TOKENIZER is None or _TOKENIZER_PATH != tokenizer_path:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        _TOKENIZER_PATH = tokenizer_path
    return _TOKENIZER


def _as_int_list(tokens: Any) -> list[int]:
    if isinstance(tokens, Mapping):
        # transformers >= 5 returns a BatchEncoding from apply_chat_template(tokenize=True).
        tokens = tokens["input_ids"]
    if hasattr(tokens, "detach"):
        tokens = tokens.detach().cpu().tolist()
    elif hasattr(tokens, "tolist"):
        tokens = tokens.tolist()
    return [int(x) for x in tokens]


def _tensorish_to_list(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    elif hasattr(value, "tolist"):
        value = value.tolist()
    return _jsonable(value)


def _first_attr_list(sample: Any, *names: str) -> Any:
    for name in names:
        if hasattr(sample, name):
            value = getattr(sample, name)
            if value is not None:
                return _tensorish_to_list(value)
    return None


def _first_attr_value(sample: Any, *names: str) -> Any:
    for name in names:
        if hasattr(sample, name):
            value = getattr(sample, name)
            if value is not None:
                return _jsonable(value)
    return None


def _per_token_delta(teacher: Any, student: Any) -> list[float] | None:
    if not isinstance(teacher, list) or not isinstance(student, list):
        return None
    if len(teacher) != len(student):
        return None
    try:
        return [float(t) - float(s) for t, s in zip(teacher, student, strict=False)]
    except (TypeError, ValueError):
        return None


def _row_overlap_mass(token_ids: list[Any], log_prob_rows: Any, pos: int, inter: set[int]) -> float | None:
    if not isinstance(log_prob_rows, list) or pos >= len(log_prob_rows):
        return None
    row = log_prob_rows[pos]
    if not isinstance(row, list):
        return None
    mass = 0.0
    for token_id, logp in zip(token_ids, row, strict=False):
        if int(token_id) in inter:
            try:
                mass += math.exp(float(logp))
            except (TypeError, ValueError):
                pass
    return mass


def _topk_overlap_and_mass(
    teacher_ids: Any,
    teacher_log_probs: Any,
    student_ids: Any,
    student_log_probs: Any,
) -> tuple[float | None, float | None]:
    if not isinstance(teacher_ids, list) or not isinstance(student_ids, list):
        return None, None
    overlaps: list[float] = []
    masses: list[float] = []
    for pos, (t_ids, s_ids) in enumerate(zip(teacher_ids, student_ids, strict=False)):
        if not isinstance(t_ids, list) or not isinstance(s_ids, list) or not t_ids:
            continue
        t_set = {int(x) for x in t_ids}
        inter = t_set & {int(x) for x in s_ids}
        overlaps.append(len(inter) / max(len(t_set), 1))
        mass = _row_overlap_mass(t_ids, teacher_log_probs, pos, inter)
        if mass is None:
            mass = _row_overlap_mass(s_ids, student_log_probs, pos, inter)
        if mass is not None:
            masses.append(mass)
    overlap = sum(overlaps) / len(overlaps) if overlaps else None
    return overlap, (sum(masses) / len(masses) if masses else None)


def _teacher_entropy_from_topk(teacher_log_probs: Any) -> float | None:
    if not isinstance(teacher_log_probs, list):
        return None
    entropies: list[float] = []
    for row in teacher_log_probs:
        if not isinstance(row, list):
            continue
        probs = []
        for logp in row:
            try:
                probs.append(math.exp(float(logp)))
            except (TypeError, ValueError):
                pass
        total = sum(probs)
        if total <= 0:
            continue
        norm = [p / total for p in probs if p > 0]
        entropies.append(-sum(p * _log(p) for p in norm))
    return sum(entropies) / len(entropies) if entropies else None


def _log(value: float) -> float:
    import math

    return math.log(value)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    elif hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        try:
            return [_jsonable(v) for v in value]
        except TypeError:
            pass
    return str(value)
