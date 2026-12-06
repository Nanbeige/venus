"""Venus modular On-Policy Distillation (OPD) package (lazy exports to keep CLI/hooks torch-free)."""

from __future__ import annotations

from typing import Any

from venus.opd.arguments import add_venus_opd_arguments
from venus.opd.hooks import (
    apply_venus_opd_policy_loss,
    apply_venus_opd_token_rewards,
    has_custom_opd_strategy,
    opd_extra_batch_keys,
    prepare_actor_opd_aux,
)


def __getattr__(name: str) -> Any:
    import venus.opd.vanilla as _vanilla

    if hasattr(_vanilla, name):
        return getattr(_vanilla, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "add_venus_opd_arguments",
    "apply_venus_opd_policy_loss",
    "apply_venus_opd_token_rewards",
    "has_custom_opd_strategy",
    "opd_extra_batch_keys",
    "prepare_actor_opd_aux",
]
