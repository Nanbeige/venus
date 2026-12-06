"""Offline teacher-trajectory distillation for actual dense QAT.
Top-k plus complement KL is a coarsened forward KL, NOT full-vocabulary KL.
Only TP1/CP1 is supported initially. The full student softmax remains exact.
"""

import copy
import json
import math
from numbers import Integral

import torch

KD_LOSS = "venus.opd.recipes.teacher_kd.forward_kl_loss"


def batch_keys(args):
    return (
        ["teacher_topk_ids", "teacher_topk_log_probs"]
        if getattr(args, "custom_loss_function_path", None) == KD_LOSS
        else []
    )


def coarsened_forward_kl(logits, teacher_ids, teacher_log_probs):
    if logits.ndim != 2 or logits.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected [tokens,vocab] float32/64 student logits")
    ids = torch.as_tensor(teacher_ids, device=logits.device, dtype=torch.long)
    tlp = torch.as_tensor(teacher_log_probs, device=logits.device, dtype=logits.dtype).detach()
    if ids.shape != tlp.shape or ids.ndim != 2 or ids.shape[0] != logits.shape[0] or ids.shape[1] == 0:
        raise ValueError("Teacher head shape/alignment mismatch")
    if ids.numel() and (ids.min() < 0 or ids.max() >= logits.shape[1]):
        raise ValueError("Teacher token ID outside vocabulary")
    if ids.shape[1] > 1 and (ids.sort(-1).values.diff(dim=-1) == 0).any():
        raise ValueError("Duplicate teacher top-k token IDs")
    if not torch.isfinite(logits).all() or not torch.isfinite(tlp).all() or (tlp > 1e-7).any():
        raise ValueError("Nonfinite/invalid probability input")
    prob = tlp.exp()
    head_mass = prob.sum(-1)
    if (head_mass > 1 + 2e-6).any():
        raise ValueError("Teacher head mass exceeds one; require raw full-vocabulary logsoftmax")
    teacher_tail = (1 - head_mass).clamp_min(0)
    normalizer = logits.logsumexp(-1)
    student_head = logits.gather(-1, ids) - normalizer[:, None]
    loss = (prob * (tlp - student_head)).sum(-1)
    if ids.shape[1] < logits.shape[1]:
        remainder = logits.scatter(-1, ids, float("-inf"))
        student_tail = remainder.logsumexp(-1) - normalizer
        loss = loss + torch.xlogy(teacher_tail, teacher_tail) - teacher_tail * student_tail
    elif not torch.allclose(head_mass, torch.ones_like(head_mass), atol=2e-6, rtol=0):
        raise ValueError("Full-vocab head must sum to one")
    return loss, teacher_tail


def forward_kl_loss(args, batch, logits, sum_of_sample_mean):
    from megatron.core import parallel_state as mpu

    from slime.backends.megatron_utils.loss import get_responses

    if mpu.get_tensor_model_parallel_world_size() != 1 or mpu.get_context_parallel_world_size() != 1:
        raise ValueError("Offline teacher KD currently supports TP1/CP1 only")
    if getattr(args, "rollout_temperature", 1.0) != 1.0:
        raise ValueError("Teacher raw-logit KL requires loss temperature1")
    values = []
    tails = []
    nll = []
    heads = batch.get("teacher_topk_ids")
    lps = batch.get("teacher_topk_log_probs")
    if heads is None or lps is None:
        raise ValueError("Missing transported teacher distribution")
    response = list(
        get_responses(
            logits,
            args=args,
            unconcat_tokens=batch["unconcat_tokens"],
            total_lengths=batch["total_lengths"],
            response_lengths=batch["response_lengths"],
            apply_temperature=False,
        )
    )
    if len(response) != len(heads) or len(heads) != len(lps):
        raise ValueError("Teacher/sample batch misalignment")
    for (rows, tokens), ids, teacher_lp in zip(response, heads, lps, strict=True):
        ids = torch.as_tensor(ids, device=rows.device, dtype=torch.long)
        teacher_lp = torch.as_tensor(teacher_lp, device=rows.device, dtype=torch.float32)
        if len(ids) != len(rows):
            raise ValueError("Teacher response length mismatch")
        # Bound transient complement-mask allocation; full student normalizer is retained.
        for start in range(0, len(rows), 32):
            chunk = rows[start : start + 32]
            v, t = coarsened_forward_kl(chunk, ids[start : start + 32], teacher_lp[start : start + 32])
            values.append(v)
            tails.append(t)
            nll.append(-chunk.log_softmax(-1).gather(-1, tokens[start : start + 32, None]).squeeze(-1))
    if not values:
        raise ValueError("Empty teacher KD batch")
    values = torch.cat(values)
    loss = sum_of_sample_mean(values)
    return loss, {
        "loss": loss.detach(),
        "kd_forward_kl_topk_tail": loss.detach(),
        "kd_teacher_tail_mass": sum_of_sample_mean(torch.cat(tails)).detach(),
        "kd_response_nll": sum_of_sample_mean(torch.cat(nll)).detach(),
    }


def convert_samples(args, samples):
    from slime.data.batch_builder import BatchBuilder

    isolated = copy.copy(args)
    isolated.custom_convert_samples_to_train_data_path = None
    data = BatchBuilder(isolated).convert(samples)
    if batch_keys(args):
        for key in batch_keys(args):
            values = [getattr(sample, key, None) for sample in samples]
            if any(value is None for value in values):
                raise ValueError("Missing offline teacher " + key)
            if any(len(value) != sample.response_length for value, sample in zip(values, samples, strict=True)):
                raise ValueError("Teacher top-k/response mismatch")
            data[key] = values
    return data


def populate_sample(args, sample):
    from slime.rollout.rm_hub.countdown import compute_countdown_reward

    from slime.utils.types import Sample

    m = sample.metadata
    if isinstance(m, str):
        m = json.loads(m)
    if not isinstance(m, dict) or m.get("kd_schema") != "venus-offline-teacher-v1":
        raise ValueError("Expected frozen offline teacher metadata")
    prompt = list(m["prompt_token_ids"])
    response = list(m["response_token_ids"])
    if (
        not prompt
        or not response
        or any(
            not isinstance(x, Integral) or isinstance(x, bool) or x < 0 or x >= args.vocab_size
            for x in prompt + response
        )
    ):
        raise ValueError("Invalid teacher token sequence")
    if len(prompt) + len(response) > args.rollout_max_context_len:
        raise ValueError("Teacher context exceeds model context; never silently truncate")
    if m.get("teacher_logprob_semantics") != "raw_full_vocab_logsoftmax_temperature1":
        raise ValueError("Teacher logits semantics must be raw, before sampling warpers")
    text = m["response_text"]
    reward = compute_countdown_reward(text, sample.label)
    if reward != 1 or float(m["reward"]) != reward:
        raise ValueError("KD positive-data contract requires genuine verified correct teacher response")
    sample.metadata = m
    sample.tokens = [int(x) for x in prompt + response]
    sample.response_length = len(response)
    sample.loss_mask = [1] * len(response)
    sample.response = text
    sample.reward = reward
    sample.status = Sample.Status.COMPLETED
    sample.teacher_log_probs = list(m["teacher_chosen_log_probs"])
    if len(sample.teacher_log_probs) != len(response) or not all(math.isfinite(x) for x in sample.teacher_log_probs):
        raise ValueError("Chosen teacher LP response alignment invalid")
    if batch_keys(args):
        sample.teacher_topk_ids = m["teacher_topk_ids"]
        sample.teacher_topk_log_probs = m["teacher_topk_log_probs"]
        if len(sample.teacher_topk_ids) != len(response) or len(sample.teacher_topk_log_probs) != len(response):
            raise ValueError("Top-k teacher position mismatch")
    # These are offline teacher samples, not current-policy SGLang generations.
    sample.weight_versions = []
    sample.rollout_log_probs = None
    sample.train_metadata = {
        "teacher_artifact_sha256": m["teacher_artifact_sha256"],
        "teacher_record_id": m["teacher_record_id"],
        "offline_teacher": True,
    }
    return sample


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    if evaluation:
        raise ValueError("Teacher cache rollout is training-only")
    if args.n_samples_per_prompt != 1:
        raise ValueError("Teacher replay requires n_samples_per_prompt=1")
    groups = data_buffer.get_samples(args.rollout_batch_size)
    result = []
    for group in groups:
        if len(group) != 1:
            raise ValueError("Unexpected teacher replay group size")
        result.append(populate_sample(args, group[0]))
    from venus._insight import emit_runtime_event

    emit_runtime_event(
        "infra",
        "offline_teacher_kd_batch",
        "instant",
        outcome="replayed",
        detail=json.dumps(
            {
                "rollout_id": rollout_id,
                "samples": len(result),
                "response_tokens": sum(s.response_length for s in result),
                "mode": "coarsened_forward_kl" if batch_keys(args) else "sequence_nll",
                "teacher_source": "frozen_train_only_cache",
            },
            separators=(",", ":"),
        ),
    )
    return result
