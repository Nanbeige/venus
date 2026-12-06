"""Canonical OPD stage vocabulary shared by tracing and timers.

``venus.opd.observability`` imports this module; it was referenced since
3d1543e8e9 but never committed, so every OPD rollout failed at import time.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OpdStage:
    name: str
    service_role: str
    timer: str | None = None


OPD_STAGES: tuple[OpdStage, ...] = (
    OpdStage("opd.actor_rollout", "actor", "opd_actor_rollout"),
    OpdStage("opd.signal_collect", "orchestrator", "opd_signal_collect"),
    OpdStage("opd.teacher_inference", "teacher", "opd_teacher_inference"),
    OpdStage("opd.reference_inference", "reference", "opd_reference_inference"),
    OpdStage("opd.task_reward", "reward", "opd_task_reward"),
    OpdStage("opd.signal_postprocess", "orchestrator", "opd_signal_postprocess"),
)

OPD_STAGE_BY_NAME: dict[str, OpdStage] = {stage.name: stage for stage in OPD_STAGES}
OPD_TIMER_STAGES: dict[str, OpdStage] = {stage.timer: stage for stage in OPD_STAGES if stage.timer}


def is_opd_stage(name: str) -> bool:
    return name in OPD_STAGE_BY_NAME


def opd_stage_for_timer(timer_name: str) -> OpdStage | None:
    return OPD_TIMER_STAGES.get(timer_name)


__all__ = [
    "OPD_STAGES",
    "OPD_STAGE_BY_NAME",
    "OPD_TIMER_STAGES",
    "OpdStage",
    "is_opd_stage",
    "opd_stage_for_timer",
]
