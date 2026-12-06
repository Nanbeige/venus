"""Thin runtime hooks bridging Slime training/rollout loops to ``venus.opd`` strategies."""

from __future__ import annotations

from typing import Any

TEACHER_KD_LOSS_PATH = "venus.opd.recipes.teacher_kd.forward_kl_loss"


def has_custom_opd_strategy(args: Any) -> bool:
    """True when a Venus OPD objective or custom strategy factory is configured."""
    if not getattr(args, "use_opd", False):
        return False
    objective = str(getattr(args, "opd_objective", "vanilla") or "vanilla")
    return objective != "vanilla" or bool(getattr(args, "opd_strategy_path", None))


def opd_extra_batch_keys(args: Any) -> list[str]:
    keys: list[str] = []
    if has_custom_opd_strategy(args):
        from venus.opd.strategy import opd_batch_keys

        keys.extend(opd_batch_keys(args))
    if getattr(args, "custom_loss_function_path", None) == TEACHER_KD_LOSS_PATH:
        from venus.opd.recipes.teacher_kd import batch_keys as teacher_kd_batch_keys

        for key in teacher_kd_batch_keys(args):
            if key not in keys:
                keys.append(key)
    return keys


def _slice_response_aligned_list(
    values: list[Any],
    total_lengths: list[int],
    response_lengths: list[int],
    dtype: Any,
    device: Any,
    slice_log_prob_with_cp: Any,
) -> list[Any]:
    import torch

    out = []
    for value, total_length, response_length in zip(values, total_lengths, response_lengths, strict=True):
        tensor = torch.as_tensor(value, dtype=dtype)
        if tensor.ndim == 0:
            tensor = tensor.reshape(1)
        out.append(slice_log_prob_with_cp(tensor, total_length, response_length).to(device=device, non_blocking=True))
    return out


def prepare_actor_opd_aux(args: Any, rollout_data: dict[str, Any], device: Any, slice_log_prob_with_cp: Any) -> None:
    if not has_custom_opd_strategy(args):
        return
    import torch

    from venus.opd.strategy import get_opd_requirements, opd_aux_batch_key

    requirements = get_opd_requirements(args)
    if requirements.teacher_topk:
        for key, dtype in (("teacher_topk_ids", torch.int64), ("teacher_topk_log_probs", torch.float32)):
            if key in rollout_data:
                rollout_data[key] = _slice_response_aligned_list(
                    rollout_data[key],
                    rollout_data["total_lengths"],
                    rollout_data["response_lengths"],
                    dtype,
                    device,
                    slice_log_prob_with_cp,
                )

    for name, spec in requirements.aux_fields.items():
        key = opd_aux_batch_key(name)
        if key not in rollout_data:
            continue
        if spec.response_aligned:
            rollout_data[key] = _slice_response_aligned_list(
                rollout_data[key],
                rollout_data["total_lengths"],
                rollout_data["response_lengths"],
                spec.dtype,
                device,
                slice_log_prob_with_cp,
            )
        else:
            rollout_data[key] = [
                torch.as_tensor(value, dtype=spec.dtype).reshape(1).to(device=device) for value in rollout_data[key]
            ]


def _get_cp_context() -> tuple[int, Any]:
    try:
        from megatron.core import mpu

        if mpu.model_parallel_is_initialized():
            cp_size = mpu.get_context_parallel_world_size()
            if cp_size > 1:
                return cp_size, mpu.get_context_parallel_group()
    except Exception:
        pass
    return 1, None


def _get_dp_gather_group() -> Any:
    try:
        from megatron.core import mpu

        if mpu.model_parallel_is_initialized():
            return mpu.get_data_parallel_group_gloo(with_context_parallel=True)
    except Exception:
        pass
    return None


def _gather_dp_objects(values: list[Any]) -> list[Any]:
    import torch.distributed as dist

    local_values = list(values)
    if not (dist.is_available() and dist.is_initialized()):
        return local_values
    group = _get_dp_gather_group()
    world_size = dist.get_world_size(group=group)
    if world_size <= 1:
        return local_values
    gathered: list[list[Any] | None] = [None] * world_size
    dist.all_gather_object(gathered, local_values, group=group)
    flattened: list[Any] = []
    for chunk in gathered:
        if chunk:
            flattened.extend(chunk)
    return flattened


def _aligned_loss_mask(rollout_data: dict[str, Any], index: int, values: Any, cp_size: int) -> Any:
    import torch

    mask = torch.as_tensor(rollout_data["loss_masks"][index], device=values.device, dtype=torch.float32)
    if mask.shape == values.shape:
        return mask
    if cp_size > 1 and "total_lengths" in rollout_data and "response_lengths" in rollout_data:
        from slime.backends.megatron_utils.cp_utils import slice_log_prob_with_cp

        return slice_log_prob_with_cp(
            mask,
            rollout_data["total_lengths"][index],
            rollout_data["response_lengths"][index],
        ).to(device=values.device, dtype=torch.float32)
    return mask


def apply_venus_opd_token_rewards(
    args: Any,
    rollout_data: dict[str, Any],
    advantages: list[Any],
    student_log_probs: list[Any] | None,
) -> bool:
    """Apply Venus OPD strategy token rewards when configured. Returns True if handled."""
    if not has_custom_opd_strategy(args):
        return False
    import torch
    import torch.distributed as dist

    from venus.opd.strategy import (
        TokenRewardContext,
        get_opd_requirements,
        get_opd_strategy,
        opd_metrics_as_sample_fields,
    )

    requirements = get_opd_requirements(args)
    if not requirements.token_reward:
        return True
    if student_log_probs is None:
        raise ValueError("active OPD strategy requires sampled student log-probs")
    strategy = get_opd_strategy(args)
    teacher_log_probs = rollout_data.get("teacher_log_probs")
    cp_size, cp_group = _get_cp_context()

    def sequence_mean(values: torch.Tensor, index: int) -> torch.Tensor:
        mask = _aligned_loss_mask(rollout_data, index, values, cp_size)
        num = (values.float() * mask).sum()
        denom = mask.sum()
        if cp_size > 1 and cp_group is not None and dist.is_available() and dist.is_initialized():
            stats = torch.stack([num, denom])
            dist.all_reduce(stats, group=cp_group)
            num, denom = stats[0], stats[1]
        return num / denom.clamp_min(1)

    result = strategy.compute_token_rewards(
        TokenRewardContext(
            args=args,
            objective=str(getattr(args, "opd_objective", "vanilla") or "vanilla"),
            config=getattr(strategy, "config", getattr(args, "opd_strategy_config", {})),
            rollout_data=rollout_data,
            student_log_probs=student_log_probs,
            teacher_log_probs=teacher_log_probs,
            device=student_log_probs[0].device,
            sequence_mean=sequence_mean,
            gather_objects=_gather_dp_objects,
        )
    )
    if result is None:
        raise ValueError("active OPD strategy returned no token rewards")
    clip = getattr(args, "opd_reward_clip", None)
    for index, reward in enumerate(result.token_rewards):
        reward = reward.to(device=advantages[index].device, dtype=advantages[index].dtype)
        if clip is not None:
            reward = reward.clamp(min=-float(clip), max=float(clip))
        advantages[index] = advantages[index] + args.opd_kl_coef * reward
    rollout_data.update(
        opd_metrics_as_sample_fields(result.metrics, len(result.token_rewards), student_log_probs[0].device)
    )
    rollout_data.update(result.derived_batch)
    return True


def _tp_rank_and_size(tp_group: Any) -> tuple[int, int]:
    import torch.distributed as dist

    if tp_group is None or not (dist.is_available() and dist.is_initialized()):
        return 0, 1
    return dist.get_rank(group=tp_group), dist.get_world_size(group=tp_group)


def _student_topk_for_rows(
    rows: Any,
    k: int,
    temperature: float,
    tp_group: Any,
    score_log_probs_at_ids: Any,
) -> tuple[Any, Any]:
    import torch
    import torch.distributed as dist

    tp_rank, tp_size = _tp_rank_and_size(tp_group)
    vocab_local = rows.size(-1)
    k_eff = min(k, vocab_local * tp_size)
    if rows.size(0) == 0:
        empty_ids = torch.empty((0, k_eff), dtype=torch.long, device=rows.device)
        empty_lps = torch.empty((0, k_eff), dtype=torch.float32, device=rows.device)
        return empty_ids, empty_lps

    with torch.no_grad():
        scaled = rows.detach().float()
        if temperature != 1.0:
            scaled = scaled / temperature
        local_k = min(k_eff, vocab_local)
        local_vals, local_idx = torch.topk(scaled, k=local_k, dim=-1)
        local_global_ids = local_idx + tp_rank * vocab_local
        if tp_size > 1:
            gathered_vals = [torch.empty_like(local_vals) for _ in range(tp_size)]
            gathered_ids = [torch.empty_like(local_global_ids) for _ in range(tp_size)]
            dist.all_gather(gathered_vals, local_vals, group=tp_group)
            dist.all_gather(gathered_ids, local_global_ids, group=tp_group)
            all_vals = torch.cat(gathered_vals, dim=-1)
            all_ids = torch.cat(gathered_ids, dim=-1)
            _, top_pos = torch.topk(all_vals, k=k_eff, dim=-1)
            student_ids = all_ids.gather(-1, top_pos)
        else:
            student_ids = local_global_ids

    student_lps = score_log_probs_at_ids(rows, student_ids)
    return student_ids, student_lps


def _fallback_response_logits(batch: dict[str, Any], logits: Any) -> list[Any]:
    flat = logits.squeeze(0) if logits.ndim == 3 else logits
    chunks = []
    offset = 0
    for total_length, response_length in zip(batch["total_lengths"], batch["response_lengths"], strict=True):
        end = offset + total_length
        start = end - response_length
        chunks.append(flat[start - 1 : end - 1])
        offset = end
    return chunks


def _default_score_fn(args: Any, tp_group: Any):
    import torch
    import torch.nn.functional as F

    temperature = float(getattr(args, "rollout_temperature", 1.0) or 1.0)
    chunk_size = int(getattr(args, "log_probs_chunk_size", -1) or -1)
    _, tp_size = _tp_rank_and_size(tp_group)
    if tp_size > 1:
        from slime.utils.ppo_utils import calculate_topk_log_probs

        def _tp_score(rows: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
            return calculate_topk_log_probs(
                rows,
                token_ids.to(device=rows.device, dtype=torch.long),
                tp_group,
                chunk_size=chunk_size,
                temperature=temperature,
            )

        return _tp_score

    def _local_score(rows: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        work = rows.float()
        if temperature != 1.0:
            work = work / temperature
        return F.log_softmax(work, dim=-1).gather(-1, token_ids.to(device=rows.device, dtype=torch.long))

    return _local_score


def apply_venus_opd_policy_loss(
    args: Any,
    batch: dict[str, Any],
    logits: Any,
    sampled_log_probs: list[Any],
    sum_of_sample_mean: Any,
    *,
    get_response_logits: Any | None = None,
    score_log_probs_at_ids: Any | None = None,
    tp_group: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Invoke active OPD strategy ``compute_policy_loss`` when declared in its requirements."""
    if not has_custom_opd_strategy(args):
        return None, {}

    from venus.opd.strategy import PolicyLossContext, get_opd_requirements, get_opd_strategy

    requirements = get_opd_requirements(args)
    if not requirements.policy_loss:
        return None, {}

    strategy = get_opd_strategy(args)
    score_fn = score_log_probs_at_ids if score_log_probs_at_ids is not None else _default_score_fn(args, tp_group)
    response_logits = None
    if requirements.response_logits or requirements.student_topk:
        response_logits = (
            get_response_logits() if get_response_logits is not None else _fallback_response_logits(batch, logits)
        )

    student_topk_ids = None
    student_topk_log_probs = None
    if requirements.student_topk:
        assert response_logits is not None
        k = int(getattr(args, "opd_monitor_topk", 0) or 0)
        if k <= 0:
            raise ValueError("OPD strategy requires student top-k distributions; set --opd-monitor-topk > 0.")
        temperature = float(getattr(args, "rollout_temperature", 1.0) or 1.0)
        student_topk_ids = []
        student_topk_log_probs = []
        for rows in response_logits:
            ids, lps = _student_topk_for_rows(rows, k, temperature, tp_group, score_fn)
            student_topk_ids.append(ids)
            student_topk_log_probs.append(lps)

    result = strategy.compute_policy_loss(
        PolicyLossContext(
            args=args,
            objective=str(getattr(args, "opd_objective", "vanilla") or "vanilla"),
            config=getattr(strategy, "config", getattr(args, "opd_strategy_config", {})),
            batch=batch,
            logits=logits,
            sampled_log_probs=sampled_log_probs,
            response_logits=response_logits,
            student_topk_ids=student_topk_ids,
            student_topk_log_probs=student_topk_log_probs,
            teacher_topk_ids=batch.get("teacher_topk_ids") if requirements.teacher_topk else None,
            teacher_topk_log_probs=batch.get("teacher_topk_log_probs") if requirements.teacher_topk else None,
            reduce=sum_of_sample_mean,
            score_log_probs_at_ids=score_fn,
        )
    )
    if result is None:
        return None, {}
    return result.loss_delta, dict(result.metrics)


__all__ = [
    "apply_venus_opd_policy_loss",
    "apply_venus_opd_token_rewards",
    "has_custom_opd_strategy",
    "opd_extra_batch_keys",
    "prepare_actor_opd_aux",
]
