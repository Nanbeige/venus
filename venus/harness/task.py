"""Versioned Harness Task JSONL contract."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

TASK_SCHEMA_VERSION = "venus.harness.task.v1"


@dataclass(frozen=True)
class HarnessTarget:
    name: str
    kwargs: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class Task:
    task_id: str
    instruction: str
    harnesses: tuple[HarnessTarget, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    schema_version: str = TASK_SCHEMA_VERSION


def decode_task(value: Any, *, location: str = "task") -> Task:
    """Validate and freeze a Task once at the JSON boundary."""

    row = _mapping(value, location)
    allowed = {"schema_version", "task_id", "instruction", "harnesses", "metadata"}
    unknown = sorted(set(row).difference(allowed))
    if unknown:
        raise ValueError(f"{location} contains unknown fields: {', '.join(unknown)}")
    version = row.get("schema_version", TASK_SCHEMA_VERSION)
    if version != TASK_SCHEMA_VERSION:
        raise ValueError(f"Unsupported {location}.schema_version: {version!r}")
    task_id = _required_text(row.get("task_id"), f"{location}.task_id")
    instruction = _required_text(row.get("instruction"), f"{location}.instruction")
    raw_harnesses = row.get("harnesses", [])
    if not isinstance(raw_harnesses, list):
        raise ValueError(f"{location}.harnesses must be a list")
    harnesses: list[HarnessTarget] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_harnesses):
        target = _decode_harness(raw, f"{location}.harnesses[{index}]")
        if target.name in seen:
            raise ValueError(f"{location}.harnesses contains duplicate harness: {target.name}")
        seen.add(target.name)
        harnesses.append(target)
    metadata = _mapping(row.get("metadata", {}), f"{location}.metadata")
    return Task(
        task_id=task_id,
        instruction=instruction,
        harnesses=tuple(harnesses),
        metadata=MappingProxyType(_json_copy(metadata)),
    )


def load_tasks(path: str | Path) -> tuple[Task, ...]:
    source = Path(path)
    tasks: list[Task] = []
    seen: set[str] = set()
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL parse error at {source}:{line_number}: {exc.msg}") from exc
            task = decode_task(raw, location=f"{source}:{line_number}")
            if task.task_id in seen:
                raise ValueError(f"Duplicate task_id at {source}:{line_number}: {task.task_id}")
            seen.add(task.task_id)
            tasks.append(task)
    if not tasks:
        raise ValueError(f"Task JSONL is empty: {source}")
    return tuple(tasks)


def encode_task(task: Task) -> dict[str, Any]:
    return {
        "schema_version": task.schema_version,
        "task_id": task.task_id,
        "instruction": task.instruction,
        "harnesses": [{"name": target.name, "kwargs": _json_copy(target.kwargs)} for target in task.harnesses],
        "metadata": _json_copy(task.metadata),
    }


def _decode_harness(value: Any, location: str) -> HarnessTarget:
    row = _mapping(value, location)
    unknown = sorted(set(row).difference({"name", "kwargs"}))
    if unknown:
        raise ValueError(f"{location} contains unknown fields: {', '.join(unknown)}")
    name = _required_text(row.get("name"), f"{location}.name").lower().replace("_", "-")
    kwargs = _mapping(row.get("kwargs", {}), f"{location}.kwargs")
    return HarnessTarget(name=name, kwargs=MappingProxyType(_json_copy(kwargs)))


def _mapping(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{location} must be a JSON object")
    return dict(value)


def _required_text(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location} must be a non-empty string")
    return value.strip()


def _json_copy(value: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return json.loads(json.dumps(dict(value), ensure_ascii=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("Task fields must be JSON-serializable") from exc


__all__ = ["HarnessTarget", "TASK_SCHEMA_VERSION", "Task", "decode_task", "encode_task", "load_tasks"]
