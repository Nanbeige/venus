"""SFT/distillation loss for QAT: cross-entropy plus forward KL to the original BF16 model."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


from .config import QAD_ROLLOUT
from .qad import region_kl_metrics

_TEACHERS = {}


def load_teacher(args, device):
    """The frozen HF BF16 teacher, loaded once per process and device."""
    key = (args.qat_teacher_model, str(device))
    if key not in _TEACHERS:
        import transformers

        config = transformers.AutoConfig.from_pretrained(args.qat_teacher_model, trust_remote_code=True)
        model_class = getattr(transformers, config.architectures[0])
        # Loading initializes modules before reading the weights; keep that off the training RNG.
        with torch.random.fork_rng(devices=[device]):
            teacher = model_class.from_pretrained(
                args.qat_teacher_model, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
        check_vocabulary(args, teacher)
        _TEACHERS[key] = teacher.to(device).eval().requires_grad_(False)
    return _TEACHERS[key]


def check_vocabulary(args, teacher):
    """The KL compares distributions token by token: the token ids must mean the same, and the
    student's vocabulary may differ from the teacher's only by Megatron's padding."""
    from transformers import AutoTokenizer

    student_tokens = AutoTokenizer.from_pretrained(args.hf_checkpoint, trust_remote_code=True).get_vocab()
    teacher_tokens = AutoTokenizer.from_pretrained(args.qat_teacher_model, trust_remote_code=True).get_vocab()
    if student_tokens != teacher_tokens:
        raise ValueError(f"{args.qat_teacher_model} and {args.hf_checkpoint} use different token ids")
    rows = teacher.get_output_embeddings().weight.size(0)
    if rows > args.padded_vocab_size:
        raise ValueError(f"The teacher LM head has {rows} rows, more than the student's {args.padded_vocab_size}")


def teacher_hidden_states(teacher, tokens, positions):
    """Teacher final hidden states at ``positions`` of one unpadded sequence, and its LM head.

    The vocabulary projection is left to the caller so it can run chunk by chunk.
    """
    with torch.no_grad():
        hidden = teacher.base_model(input_ids=tokens[None], use_cache=False).last_hidden_state[0, positions]
    head = teacher.get_output_embeddings()
    return hidden.to(head.weight.dtype), head


def forward_kl(student_logits, teacher_logits, temperature):
    """Per-row KL(teacher || student) over the teacher's vocabulary.

    Megatron pads the student vocabulary; the padded logits are dropped.
    """
    student_logits = student_logits[..., : teacher_logits.size(-1)]
    student = F.log_softmax(student_logits.float() / temperature, dim=-1)
    target = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
    return F.kl_div(student, target, log_target=True, reduction="none").sum(-1) * temperature**2


def _chunk_losses(student_logits, targets, teacher_hidden, head_weight, head_bias, temperature, with_ce):
    ce = kl = student_logits.new_zeros(student_logits.size(0), dtype=torch.float32)
    if with_ce:
        log_probs = F.log_softmax(student_logits.float(), dim=-1)
        ce = -log_probs.gather(-1, targets[:, None]).squeeze(-1)
    if teacher_hidden is not None:
        with torch.no_grad():
            teacher_logits = F.linear(teacher_hidden, head_weight, head_bias)
        kl = forward_kl(student_logits, teacher_logits, temperature)
    return ce, kl


def supervised_rows(args, batch, logits):
    """Yield ``(student_rows, selected)`` per sample, where ``selected`` indexes the
    loss-masked response positions and ``student_rows`` are their logits."""
    masks = [mask.to(device=logits.device, dtype=torch.bool) for mask in batch["loss_masks"]]
    selected = [mask.nonzero().squeeze(-1) for mask in masks]
    counts = [len(indices) for indices in selected]
    if batch.get("response_only_logits"):
        # The model forward kept exactly the loss-masked rows.
        yield from zip(logits[0].split(counts), selected, strict=True)
        return
    from slime.backends.megatron_utils.loss import get_responses

    responses = get_responses(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        apply_temperature=False,
    )
    for (rows, _), indices in zip(responses, selected, strict=True):
        yield rows[indices], indices


def per_token_losses(args, batch, logits, with_ce, with_kl):
    """Per-sample CE and KL values over each full response; unsupervised positions are zero."""
    teacher = load_teacher(args, logits.device) if with_kl else None
    ce_values, kl_values = [], []
    rows_and_positions = supervised_rows(args, batch, logits)
    for (rows, selected), tokens, response_length in zip(
        rows_and_positions, batch["unconcat_tokens"], batch["response_lengths"], strict=True
    ):
        tokens = tokens.to(device=logits.device, dtype=torch.long)
        prompt_length = tokens.numel() - response_length
        targets = tokens[prompt_length + selected]
        hidden = head = None
        if teacher is not None and selected.numel():
            hidden, head = teacher_hidden_states(teacher, tokens, prompt_length - 1 + selected)
        ce = rows.new_zeros(response_length, dtype=torch.float32)
        kl = rows.new_zeros(response_length, dtype=torch.float32)
        chunk_ce, chunk_kl = [], []
        for start in range(0, selected.numel(), args.qat_loss_chunk_size):
            end = start + args.qat_loss_chunk_size
            values = checkpoint(
                _chunk_losses,
                rows[start:end],
                targets[start:end],
                None if hidden is None else hidden[start:end],
                None if head is None else head.weight,
                None if head is None else head.bias,
                args.qat_kl_temperature,
                with_ce,
                use_reentrant=False,
            )
            chunk_ce.append(values[0])
            chunk_kl.append(values[1])
        if chunk_ce:
            ce = ce.scatter(0, selected, torch.cat(chunk_ce))
            kl = kl.scatter(0, selected, torch.cat(chunk_kl))
        ce_values.append(ce)
        kl_values.append(kl)
    return ce_values, kl_values


def distill_loss(args, batch, logits, sum_of_sample_mean):
    """``qat_ce_coef`` * CE + ``qat_kl_coef`` * KL(BF16 teacher || QDQ student) on loss-masked tokens."""
    with_ce, with_kl = args.qat_ce_coef > 0, args.qat_kl_coef > 0
    ce_values, kl_values = per_token_losses(args, batch, logits, with_ce, with_kl)
    ce = sum_of_sample_mean(torch.cat(ce_values))
    kl = sum_of_sample_mean(torch.cat(kl_values))
    loss = args.qat_ce_coef * ce + args.qat_kl_coef * kl
    # Keep the graph connected when a micro-batch has no supervised token.
    loss = loss + 0 * logits.sum()
    metrics = {"loss": loss.detach(), "ce": ce.detach(), "kl": kl.detach()}
    if with_kl and args.rollout_function_path == QAD_ROLLOUT:
        metrics.update(region_kl_metrics(args, batch, kl_values))
    return loss, metrics
