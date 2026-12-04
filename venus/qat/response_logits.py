"""Compute output-layer logits only at the positions a loss reads.

Policy log-probs, entropy, KL and TIS read only the positions that predict response
tokens, but the LM head normally runs over the whole packed sequence. With long
prompts and large vocabularies the unused logits and their gradients dominate
activation memory. A forward pre-hook on ``output_layer`` keeps only the selected
hidden rows, so the logits become ``[1, len(positions), V]`` in sample order.
"""

from contextlib import contextmanager

import torch


def predictor_positions(total_lengths, response_lengths, device, masks=None):
    """Packed positions whose logits predict each response token, in sample order.

    With ``masks`` (one per sample, over its response), only the positions of
    loss-masked tokens are kept.
    """
    parts = []
    offset = 0
    for index, (total_length, response_length) in enumerate(zip(total_lengths, response_lengths, strict=True)):
        start = offset + total_length - response_length - 1
        if masks is None:
            parts.append(torch.arange(start, start + response_length, device=device))
        else:
            parts.append(start + masks[index].to(device).nonzero().squeeze(-1))
        offset += total_length
    if not parts:
        return torch.empty((0,), dtype=torch.long, device=device)
    return torch.cat(parts)


def install(model_chunks):
    for chunk in model_chunks:
        chunk.response_logit_heads = [
            module for name, module in chunk.named_modules() if name.rsplit(".", 1)[-1] == "output_layer"
        ]
        for head in chunk.response_logit_heads:
            head.selected_positions = None
            head.register_forward_pre_hook(_select_rows)


@contextmanager
def only_positions(model_chunk, positions):
    """Restrict the output layer of ``model_chunk`` to ``positions`` inside the block."""
    for head in model_chunk.response_logit_heads:
        head.selected_positions = positions
    try:
        yield
    finally:
        for head in model_chunk.response_logit_heads:
            head.selected_positions = None


def _select_rows(module, args):
    if module.selected_positions is None:
        return None
    hidden = args[0]
    if module.selected_positions.numel() == 0:
        return (hidden[:0], *args[1:])
    return (hidden.index_select(0, module.selected_positions.to(hidden.device)), *args[1:])
