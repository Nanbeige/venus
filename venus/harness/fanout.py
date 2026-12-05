"""Deterministic-seed fanout planner and replayable checkpoint."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

from venus.harness.task import HarnessTarget, Task, encode_task

FANOUT_SCHEMA_VERSION = "venus.harness.fanout.v1"


@dataclass(frozen=True)
class FanoutPlan:
    session_id: str
    task: Task
    harness: HarnessTarget
    ordinal: int
    seed: int


@dataclass(frozen=True)
class FanoutState:
    fingerprint: str
    completed_session_ids: frozenset[str] = frozenset()
    schema_version: str = FANOUT_SCHEMA_VERSION

    def complete(self, session_id: str) -> FanoutState:
        return FanoutState(self.fingerprint, self.completed_session_ids | {session_id})


def build_fanout_plan(
    tasks: tuple[Task, ...],
    default_harnesses: tuple[HarnessTarget, ...],
    *,
    seed: int,
    attempts_per_harness: int = 1,
    state: FanoutState | None = None,
) -> tuple[tuple[FanoutPlan, ...], FanoutState]:
    if attempts_per_harness <= 0:
        raise ValueError("attempts_per_harness must be a positive integer")
    if not default_harnesses and any(not task.harnesses for task in tasks):
        raise ValueError("No harness selected for task and no default harness configured")
    fingerprint = _fingerprint(tasks, default_harnesses, seed, attempts_per_harness)
    current = state or FanoutState(fingerprint)
    if current.schema_version != FANOUT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema_version: {current.schema_version!r}")
    if current.fingerprint != fingerprint:
        raise ValueError("Task, harness, seed, or fanout count changed on resume")
    plans: list[FanoutPlan] = []
    for task in tasks:
        for harness in task.harnesses or default_harnesses:
            for ordinal in range(attempts_per_harness):
                identity = f"{task.task_id}|{harness.name}|{ordinal}|{seed}"
                digest = hashlib.sha256(identity.encode()).hexdigest()
                session_id = f"{_safe(task.task_id)}-{_safe(harness.name)}-{ordinal}-{digest[:12]}"
                if session_id in current.completed_session_ids:
                    continue
                plans.append(FanoutPlan(session_id, task, harness, ordinal, int(digest[:16], 16)))
    return tuple(plans), current


def save_state(state: FanoutState, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp-{uuid.uuid4().hex}")
    payload = (
        json.dumps(
            {
                "schema_version": state.schema_version,
                "fingerprint": state.fingerprint,
                "completed_session_ids": sorted(state.completed_session_ids),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n"
    )
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def load_state(path: str | Path) -> FanoutState:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != FANOUT_SCHEMA_VERSION:
        raise ValueError("Invalid fanout checkpoint format or version")
    completed = raw.get("completed_session_ids")
    if not isinstance(completed, list) or not all(isinstance(item, str) for item in completed):
        raise ValueError("fanout checkpoint.completed_session_ids must be a list of strings")
    fingerprint = raw.get("fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("Invalid fanout checkpoint.fingerprint")
    return FanoutState(fingerprint, frozenset(completed))


def _fingerprint(tasks: tuple[Task, ...], targets: tuple[HarnessTarget, ...], seed: int, attempts: int) -> str:
    payload = {
        "tasks": [encode_task(task) for task in tasks],
        "default_harnesses": [{"name": target.name, "kwargs": dict(target.kwargs)} for target in targets],
        "seed": seed,
        "attempts_per_harness": attempts,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _safe(value: str) -> str:
    normalized = "".join(character if character.isalnum() or character in "-_" else "-" for character in value)
    return normalized.strip("-")[:48] or "session"


__all__ = ["FANOUT_SCHEMA_VERSION", "FanoutPlan", "FanoutState", "build_fanout_plan", "load_state", "save_state"]
