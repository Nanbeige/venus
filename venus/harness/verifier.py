"""Venus-V1 compatible isolated business and rollout-integrity verification."""

from __future__ import annotations

import importlib
import json
import math
import os
import re
import secrets
import shlex
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from .task_codec import BusinessTask

_REWARD_READ_ATTEMPTS = 3
_VALID_REWARD_KINDS = frozenset({"json", "text", "missing"})
_NON_SCORE_METADATA_KEYS = frozenset(
    {
        "attempt",
        "attempts",
        "duration",
        "duration_s",
        "duration_sec",
        "elapsed",
        "elapsed_s",
        "exit_code",
        "pid",
        "return_code",
        "returncode",
        "status",
        "step",
        "steps",
        "timestamp",
        "tokens",
        "turns",
    }
)


@dataclass(frozen=True)
class BusinessVerification:
    reward: float
    status: str
    passed: bool | None
    metrics: dict[str, float] = field(default_factory=dict)
    artifact_uris: dict[str, str] = field(default_factory=dict)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "reward": self.reward,
            "score": self.reward,
            "status": self.status,
            "passed": self.passed,
            "metrics": self.metrics,
            "artifact_uris": self.artifact_uris,
        }


@dataclass(frozen=True)
class IntegrityEvidence:
    harness_exit_code: int
    model_backed: bool
    provider_call_count: int | None = None
    successful_provider_call_count: int | None = None
    last_response_terminal: bool | None = None
    last_response_text_bytes: int = 0
    adapter_trajectory_count: int = 0


class BusinessVerifier:
    """Run configured verification in the active Harness sandbox when provided."""

    def __init__(self, sandbox_factory: Callable[..., Any]) -> None:
        self._sandbox_factory = sandbox_factory

    async def verify(
        self,
        sandbox: Any,
        *,
        workdir: str = "/workspace",
        messages: list[dict[str, Any]] | None = None,
        kwargs: Mapping[str, Any] | None = None,
        task: BusinessTask | None = None,
        session_artifact_root: Path | None = None,
    ) -> BusinessVerification:
        """Adapter method bridging ``run_lifecycle`` onto ``evaluate_business``."""
        del messages
        raw_kwargs = dict(kwargs or {})
        if task is None:
            if not raw_kwargs:
                return BusinessVerification(0.0, "not_run", None)
            if "name" in raw_kwargs:
                verifier_cfg: dict[str, Any] = raw_kwargs
            else:
                verifier_cfg = {"name": "command", "kwargs": raw_kwargs}
            task = BusinessTask(
                task_id="verify",
                instruction="",
                harness="",
                session={"workdir": workdir, "verifier": verifier_cfg},
            )
        if session_artifact_root is not None:
            return await self.evaluate_business(task, session_artifact_root, live_sandbox=sandbox)
        with tempfile.TemporaryDirectory(prefix="venus-verify-") as tmp:
            return await self.evaluate_business(task, Path(tmp), live_sandbox=sandbox)

    async def _evaluate_gdpval_rubric(
        self, task: BusinessTask, session_artifact_root: Path, config: Mapping[str, Any], kwargs: Mapping[str, Any]
    ) -> BusinessVerification:
        verifier_path = str(config.get("callable") or os.environ.get("VENUS_GDPVAL_VERIFIER_PATH") or "").strip()
        if not verifier_path:
            raise ImportError(
                "gdpval_rubric verifier requires configuring verifier.callable or VENUS_GDPVAL_VERIFIER_PATH"
            )
        mod_name, sep, attr_name = verifier_path.partition(":")
        if not sep:
            mod_name, _, attr_name = verifier_path.rpartition(".")
        evaluate = getattr(importlib.import_module(mod_name), attr_name)
        result = await evaluate(task, session_artifact_root, kwargs)
        decisions = session_artifact_root / "verifier" / "judge_decisions.json"
        return BusinessVerification(
            result.reward,
            result.status,
            result.passed,
            metrics=result.metrics,
            artifact_uris={"judge_decisions": decisions.as_uri()} if decisions.is_file() else {},
        )

    async def _run_command_verifier(
        self,
        sandbox: Any,
        session_artifact_root: Path,
        verifier_logs: Path,
        kwargs: Mapping[str, Any],
        *,
        upload_workspace: bool,
        workdir: str = "/workspace",
    ) -> tuple[int, str, str, float, dict[str, Any]]:
        if upload_workspace:
            await sandbox.upload_dir(session_artifact_root / "workspace", workdir)
        # Hidden files belong to the verifier's own contract (tests, graders, scripts),
        # not to the workspace, so they are staged after the agent finishes -- including
        # in a live sandbox -- and never leak into agent turns.
        for hidden in _hidden_files(kwargs):
            source = Path(hidden["source"]).expanduser().resolve()
            remote = f"/tests/{hidden['destination']}"
            await sandbox.exec(
                f"mkdir -p -- {shlex.quote(str(PurePosixPath(remote).parent))}",
                check=True,
                timeout=30,
                idempotent=True,
            )
            await (sandbox.upload_dir(source, remote) if source.is_dir() else sandbox.write_file(remote, source))
        await sandbox.exec("mkdir -p /logs/verifier", check=True, timeout=30, idempotent=True)
        code, stdout, stderr = await sandbox.exec(
            f"cd {shlex.quote(workdir)} && {_command(kwargs)}",
            env={str(key): str(value) for key, value in dict(kwargs.get("env") or {}).items()},
            timeout=int(kwargs.get("timeout_sec") or 1200),
            idempotent=False,
        )
        reward, signals = await _read_reward(sandbox, fallback=1.0 if code == 0 else 0.0)
        try:
            await sandbox.download_dir("/logs/verifier", verifier_logs)
        except (OSError, RuntimeError):
            verifier_logs.mkdir(parents=True, exist_ok=True)
        return code, stdout, stderr, reward, signals

    async def evaluate_business(
        self, task: BusinessTask, session_artifact_root: Path, live_sandbox: Any | None = None
    ) -> BusinessVerification:
        config = task.session.get("verifier", task.metadata.get("verifier"))
        if not isinstance(config, Mapping) or str(config.get("name") or "none") == "none":
            return BusinessVerification(0.0, "not_run", None)
        name = str(config.get("name") or "command")
        kwargs = config.get("kwargs") or {}
        if not isinstance(kwargs, Mapping):
            raise ValueError("verifier.kwargs must be a mapping")
        if name == "gdpval_rubric":
            return await self._evaluate_gdpval_rubric(task, session_artifact_root, config, kwargs)
        if name not in {"command", "terminal"}:
            raise ValueError(f"unknown business verifier: {name}")

        workdir = str(task.session.get("workdir") or "/workspace")
        verifier_logs = session_artifact_root / "verifier"
        verifier_logs.mkdir(parents=True, exist_ok=True)
        if live_sandbox is None:
            async with _open_sandbox(self._sandbox_factory, session_artifact_root / "command.log") as sandbox:
                code, stdout, stderr, reward, signals = await self._run_command_verifier(
                    sandbox, session_artifact_root, verifier_logs, kwargs, upload_workspace=True, workdir=workdir
                )
        else:
            code, stdout, stderr, reward, signals = await self._run_command_verifier(
                live_sandbox, session_artifact_root, verifier_logs, kwargs, upload_workspace=False, workdir=workdir
            )
        if stdout:
            (verifier_logs / "stdout.txt").write_text(stdout[-10000:], encoding="utf-8")
        if stderr:
            (verifier_logs / "stderr.txt").write_text(stderr[-10000:], encoding="utf-8")
        if "passed" in signals:
            passed = bool(signals["passed"])
        elif signals.get("reward_source") != "exit_code":
            passed = reward > 0.0
        else:
            passed = code == 0
        numeric_signals = {
            str(k): float(v)
            for k, v in signals.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
        }
        return BusinessVerification(
            reward,
            "passed" if passed else "failed",
            passed,
            metrics={"score": reward, "exit_code": float(code), **numeric_signals},
            artifact_uris={"verifier_logs": verifier_logs.as_uri()},
        )

    def finalize(
        self,
        session_artifact_root: Path,
        business: BusinessVerification,
        evidence: IntegrityEvidence,
    ) -> dict[str, Any]:
        checks = _integrity_checks(session_artifact_root, evidence)
        integrity_passed = all(check["passed"] is True for check in checks.values())
        return {
            **business.to_mapping(),
            "integrity": {"passed": integrity_passed, "checks": checks},
        }


def _open_sandbox(factory: Callable[..., Any], command_log_path: Path) -> Any:
    try:
        return factory(command_log_path=command_log_path)
    except TypeError as exc:
        if "command_log_path" not in str(exc):
            raise
        return factory()


def _hidden_files(config: Mapping[str, Any]) -> list[dict[str, str]]:
    raw = config.get("hidden_files") or []
    if not isinstance(raw, list):
        raise ValueError("verifier.hidden_files must be a list")
    result = []
    for item in raw:
        if not isinstance(item, Mapping) or not item.get("source") or not item.get("destination"):
            raise ValueError("each verifier hidden file requires source and destination")
        dest = str(item["destination"])
        if "\x00" in dest or "\\" in dest:
            raise ValueError(f"unsafe verifier hidden_files destination: {dest!r}")
        dest_path = PurePosixPath(dest)
        if dest_path.is_absolute() or ".." in dest_path.parts or not dest_path.parts:
            raise ValueError(f"unsafe verifier hidden_files destination: {dest!r}")
        result.append({"source": str(item["source"]), "destination": dest_path.as_posix()})
    return result


def _command(kwargs: Mapping[str, Any]) -> str:
    argv = kwargs.get("argv")
    if isinstance(argv, list) and argv and all(isinstance(item, str) for item in argv):
        return " ".join(shlex.quote(item) for item in argv)
    if kwargs.get("script") is not None:
        return f"bash -lc {shlex.quote(str(kwargs['script']))}"
    raise ValueError("business verifier requires kwargs.argv or kwargs.script")


def _parse_framed_reward(stdout: str, nonce: str) -> tuple[str, str] | None:
    pattern = re.compile(
        rf"__VENUS_REWARD_BEGIN_{re.escape(nonce)}:([a-z]+)__\r?\n(.*?)__VENUS_REWARD_END_{re.escape(nonce)}__",
        re.DOTALL,
    )
    match = pattern.search(stdout)
    if match is None:
        return None
    kind, body = match.group(1), match.group(2)
    if kind not in _VALID_REWARD_KINDS:
        return None
    if kind in ("json", "text") and not body.strip():
        return None
    return kind, body


def _parse_explicit_score(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    raise RuntimeError(f"reward.json {field_name!r} must be a finite number or boolean, got {value!r}")


def _score_json_reward(payload: dict[str, Any], fallback: float) -> float:
    for explicit in ("reward", "score"):
        if explicit in payload:
            return _parse_explicit_score(payload[explicit], explicit)
    scores: dict[str, float] = {}
    for key, value in payload.items():
        if str(key).lower() in _NON_SCORE_METADATA_KEYS:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        num = float(value)
        if not math.isfinite(num):
            raise RuntimeError(f"reward.json {key!r} must be finite, got {value!r}")
        scores[str(key)] = num
    if scores:
        return sum(scores.values()) / len(scores)
    if isinstance(payload.get("passed"), bool):
        return 1.0 if payload["passed"] else 0.0
    return fallback


async def _read_reward(sandbox: Any, *, fallback: float) -> tuple[float, dict[str, Any]]:
    # Nonce-framed reads detect truncated stdout, exec failures, and banner/MOTD pollution.
    # Only a complete, valid `missing` frame may fall back to exit-code scoring.
    parsed: tuple[str, str] | None = None
    for _ in range(_REWARD_READ_ATTEMPTS):
        nonce = secrets.token_hex(12)
        cmd = (
            "if [ -s /logs/verifier/reward.json ]; then "
            f"printf '\\n__VENUS_REWARD_BEGIN_{nonce}:json__\\n'; cat /logs/verifier/reward.json; "
            f"printf '\\n__VENUS_REWARD_END_{nonce}__\\n'; "
            "elif [ -s /logs/verifier/reward.txt ]; then "
            f"printf '\\n__VENUS_REWARD_BEGIN_{nonce}:text__\\n'; cat /logs/verifier/reward.txt; "
            f"printf '\\n__VENUS_REWARD_END_{nonce}__\\n'; "
            "else "
            f"printf '\\n__VENUS_REWARD_BEGIN_{nonce}:missing__\\n__VENUS_REWARD_END_{nonce}__\\n'; "
            "fi"
        )
        code, stdout, _ = await sandbox.exec(cmd, timeout=30, idempotent=True)
        if code != 0:
            continue
        parsed = _parse_framed_reward(stdout, nonce)
        if parsed is not None:
            break
    if parsed is None:
        raise RuntimeError(
            f"verifier reward content was lost in {_REWARD_READ_ATTEMPTS} reads "
            "(exec failure, missing frame markers, or empty reward body)"
        )
    kind, body = parsed
    if kind == "text":
        value = float(body.strip())
        if not math.isfinite(value):
            raise RuntimeError(f"reward.txt must contain a finite number, got {body.strip()!r}")
        return value, {"reward_source": "reward.txt"}
    if kind == "json":
        payload = json.loads(body)
        if not isinstance(payload, dict):
            raise RuntimeError("reward.json must contain an object")
        reward = _score_json_reward(payload, fallback)
        return reward, {**payload, "reward_source": "reward.json"}
    return fallback, {"reward_source": "exit_code"}


def _integrity_checks(root: Path, evidence: IntegrityEvidence) -> dict[str, dict[str, Any]]:
    checks: dict[str, dict[str, Any]] = {
        "harness_exit": {
            "passed": evidence.harness_exit_code == 0,
            "exit_code": evidence.harness_exit_code,
        },
        "workspace": {"passed": (root / "workspace").is_dir()},
        "command_log": {"passed": (root / "command.log").is_file()},
        "terminal_completion": {
            "passed": (
                evidence.adapter_trajectory_count > 0 if evidence.model_backed else evidence.harness_exit_code == 0
            )
            or evidence.last_response_terminal is True,
            "adapter_trajectory_count": evidence.adapter_trajectory_count,
        },
    }
    if evidence.model_backed:
        checks["provider_requests"] = {
            "passed": (evidence.provider_call_count or 0) > 0,
            "count": evidence.provider_call_count or 0,
        }
        checks["successful_provider_requests"] = {
            "passed": (evidence.successful_provider_call_count or 0) > 0,
            "count": evidence.successful_provider_call_count or 0,
        }
    return checks


__all__ = ["BusinessVerification", "BusinessVerifier", "IntegrityEvidence"]
