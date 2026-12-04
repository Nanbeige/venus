"""Offline quantization-aware distillation (QAD) from BF16-teacher-generated data.

Each dataset row is a prompt (at ``--input-key``, rendered with the chat template) whose
metadata carries the teacher's sampled ``response_token_ids`` and optionally
``prompt_ids_sha256`` of the prompt the teacher saw. Training replays those tokens and
minimizes KL(teacher || QDQ student) over a KD window: the first ``--qad-kd-head-tokens``
and last ``--qad-kd-tail-tokens`` prompt tokens plus the whole response.
"""

import hashlib
import json

import torch

REGIONS = ("head_prompt", "tail_prompt", "response")

_tokenizer = None


def ids_sha256(ids):
    return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()


def kd_targets(prompt_length, total_length, head, tail):
    """Sorted indices of the supervised tokens. Token 0 has no predictor."""
    if prompt_length < 2 or total_length <= prompt_length:
        raise ValueError(f"QAD needs a prompt of at least 2 tokens and a response, got {prompt_length}/{total_length}")
    targets = set(range(1, min(head, prompt_length)))
    targets.update(range(max(1, prompt_length - tail), total_length))
    return sorted(targets)


def kd_regions(prompt_length, targets, head):
    """Index into REGIONS for every target token."""
    return [2 if target >= prompt_length else 0 if target < head else 1 for target in targets]


def kd_loss_mask(prompt_length, total_length, head, tail):
    """Loss mask over tokens 1..total_length-1, i.e. a "response" of everything after token 0."""
    targets = set(kd_targets(prompt_length, total_length, head, tail))
    return [int(index in targets) for index in range(1, total_length)]


def region_kl_metrics(args, batch, kl_values):
    """Per-region KL sums and token counts of a micro-batch.

    The trainer sums both over micro-batches and ranks before dividing them
    (train_metric_utils.RATIO_METRICS), so every micro-batch reports all regions.
    """
    sums = kl_values[0].new_zeros(len(REGIONS))
    counts = torch.zeros_like(sums)
    for values, mask, metadata in zip(kl_values, batch["loss_masks"], batch["metadata"], strict=True):
        # Response position j holds the loss of token j + 1.
        positions = mask.nonzero().squeeze(-1)
        regions = kd_regions(metadata["qad_prompt_length"], (positions + 1).tolist(), args.qad_kd_head_tokens)
        regions = torch.tensor(regions, device=sums.device, dtype=torch.long)
        sums.index_add_(0, regions, values.detach()[positions].to(sums.dtype))
        counts.index_add_(0, regions, torch.ones_like(regions, dtype=sums.dtype))
    metrics = {}
    for index, name in enumerate(REGIONS):
        metrics[f"qad_kl_{name}_numerator"] = sums[index]
        metrics[f"qad_kl_{name}_count"] = counts[index]
    return metrics


def replay_teacher_tokens(sample, prompt_ids, head, tail):
    metadata = sample.metadata
    expected_sha = metadata.get("prompt_ids_sha256")
    if expected_sha is not None and ids_sha256(prompt_ids) != expected_sha:
        raise ValueError(f"Prompt of sample {sample.index} tokenizes differently than for the teacher")
    sample.tokens = list(prompt_ids) + [int(token) for token in metadata["response_token_ids"]]
    sample.response_length = len(sample.tokens) - 1
    sample.loss_mask = kd_loss_mask(len(prompt_ids), len(sample.tokens), head, tail)
    sample.reward = 0
    sample.train_metadata = {"qad_prompt_length": len(prompt_ids)}
    return sample


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    """Training rollout that replays the teacher's tokens instead of generating."""
    assert not evaluation
    global _tokenizer
    if _tokenizer is None:
        from slime.utils.processing_utils import load_tokenizer

        _tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
    groups = data_buffer.get_samples(args.rollout_batch_size)
    for (sample,) in groups:
        prompt_ids = _tokenizer(sample.prompt, add_special_tokens=False)["input_ids"]
        replay_teacher_tokens(sample, prompt_ids, args.qad_kd_head_tokens, args.qad_kd_tail_tokens)
    return groups
