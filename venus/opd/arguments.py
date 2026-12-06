"""CLI arguments for Venus modular On-Policy Distillation (OPD)."""

from __future__ import annotations

import argparse
import json
from typing import Any


def _parse_json_object(raw: str) -> dict[str, Any]:
    if not raw:
        return {}
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return value


def add_venus_opd_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach Venus OPD recipe/strategy/signal flags to Slime's argument parser."""
    parser.add_argument(
        "--opd-objective",
        default="vanilla",
        help="Registered Venus OPD objective (vanilla, gopd, exopd, uni, power, tropd, many_faces).",
    )
    parser.add_argument(
        "--opd-signal-source",
        choices=["online_teacher", "offline_cache", "rubric", "self_pi", "outcome"],
        default="online_teacher",
        help="Source of supervision consumed by Venus OPD rollout/reward hooks.",
    )
    parser.add_argument(
        "--opd-strategy-path",
        default=None,
        help="Dotted factory path for a custom Venus OPD numerical strategy.",
    )
    parser.add_argument(
        "--opd-strategy-config",
        type=_parse_json_object,
        default={},
        help="JSON object passed to the selected OPD strategy factory.",
    )
    parser.add_argument(
        "--opd-signal-config",
        type=_parse_json_object,
        default={},
        help="JSON object passed to rollout-side OPD signal hooks.",
    )
    parser.add_argument("--opd-power-alpha", type=float, default=0.0)
    parser.add_argument("--opd-monitor-topk", type=int, default=0)
    parser.add_argument("--opd-reward-clip", type=float, default=None)
    parser.add_argument("--opd-cache-dir", default=None)
    return parser


KNOWN_OPD_OBJECTIVES = frozenset({"gopd", "many_faces", "power", "tropd", "uni", "vanilla"})
OPD_OBJECTIVE_ALIASES: dict[str, str] = {"exopd": "gopd"}


def _validate_builtin_objective_no_torch(args: Any, monitor_topk: int) -> None:
    objective = str(getattr(args, "opd_objective", "vanilla") or "vanilla")
    raw = objective.strip().lower().replace("-", "_")
    canonical = OPD_OBJECTIVE_ALIASES.get(raw, raw)
    if canonical not in KNOWN_OPD_OBJECTIVES:
        supported = ", ".join(sorted(KNOWN_OPD_OBJECTIVES))
        raise ValueError(f"unknown Venus OPD objective {objective!r}; supported objectives: {supported}")
    if canonical == "many_faces" and monitor_topk <= 0:
        raise ValueError("OPD strategy requires top-k distributions; set --opd-monitor-topk > 0.")


def validate_venus_opd_args(args: Any) -> None:
    """Validate Venus OPD CLI flags early before distributed actors launch."""
    if not getattr(args, "use_opd", False):
        return
    raw_topk = getattr(args, "opd_monitor_topk", 0)
    monitor_topk = 0 if raw_topk is None else int(raw_topk)
    if monitor_topk < 0:
        raise ValueError(f"--opd-monitor-topk must be non-negative, got {monitor_topk}.")
    if not getattr(args, "opd_strategy_path", None):
        _validate_builtin_objective_no_torch(args, monitor_topk)
    try:
        from venus.opd.strategy import validate_opd_strategy
    except ImportError as exc:
        root = (getattr(exc, "name", None) or "").split(".")[0]
        if root in {"torch", "slime"} or any(dep in str(exc) for dep in ("torch", "slime")):
            return
        raise
    validate_opd_strategy(args)


__all__ = ["KNOWN_OPD_OBJECTIVES", "OPD_OBJECTIVE_ALIASES", "add_venus_opd_arguments", "validate_venus_opd_args"]
