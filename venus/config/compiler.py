"""Deterministic compiler and launcher for six-dimension Venus Config (validate / launch)."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from venus.config.schema import VenusConfig, thaw
from venus.config.validate import ConfigError, validate_config
from venus.sandbox.network_policy import compile_tcloud_network_policy

_SANDBOX_SCALAR_ENV = (
    ("backend", "SLIME_SANDBOX_BACKEND", lambda v: str(v).lower()),
    ("image", "SLIME_SANDBOX_IMAGE", str),
    ("timeout_sec", "SLIME_SANDBOX_TIMEOUT_SEC", str),
    ("ready_timeout_sec", "SLIME_SANDBOX_READY_TIMEOUT_SEC", str),
    ("endpoint", "TCLOUD_SANDBOX_BASE_URL", str),
)
_SANDBOX_JSON_ENV = (
    ("labels", "TCLOUD_SANDBOX_LABELS_JSON"),
    ("resources", "TCLOUD_SANDBOX_RESOURCES_JSON"),
    ("environment", "TCLOUD_SANDBOX_ENV_JSON"),
)
_FULLY_ASYNC_ROLLOUT_PATH = "slime.rollout.fully_async_rollout.generate_rollout_fully_async"
_HARNESS_GENERATE_PATH = "venus.harness.tcloud.generate"
_OPD_STRATEGY_PATH = "venus.opd.registry.create_strategy"
_OPD_DISPATCH_RM_PATH = "venus.opd.recipes.dispatch.reward_func"
_OPD_DISPATCH_POST_PATH = "venus.opd.recipes.dispatch.post_process_rewards"
_OPD_DISPATCH_LOG_PATH = "venus.opd.recipes.dispatch.log_rollout_data"
_OPD_DISPATCH_ROLLOUT_PATH = "venus.opd.recipes.dispatch.generate_rollout"
_OPD_DISPATCH_GENERATE_PATH = "venus.opd.recipes.dispatch.generate"
_OPD_OBJECTIVE_ALIASES = {"exopd": "gopd"}


@dataclass(frozen=True)
class CompiledConfig:
    entrypoint: str
    argv: tuple[str, ...]
    env: dict[str, str]
    working_dir: str
    normalized_config: dict[str, Any]

    def command(self, python_executable: str = "python3") -> list[str]:
        return [python_executable, self.entrypoint, *self.argv]


def _normalize_flag(name: str) -> str:
    return name.lstrip("-").replace("_", "-")


def _append_flag(argv: list[str], name: str, value: Any) -> None:
    flag = name if name.startswith("--") else f"--{name.replace('_', '-')}"
    if value is None or value is False:
        return
    if value is True:
        argv.append(flag)
    elif isinstance(value, (list, tuple)):
        if value:
            argv.append(flag)
            argv.extend(str(v) for v in value)
    else:
        argv.extend([flag, str(value)])


def _append_optional_flags(argv: list[str], pairs: tuple[tuple[str, Any], ...]) -> None:
    for flag, value in pairs:
        if value is not None and value != "":
            _append_flag(argv, flag, value)


def _append_default_flag(argv: list[str], explicit_flags: set[str], flag: str, value: Any) -> None:
    norm = _normalize_flag(flag)
    if norm not in explicit_flags:
        _append_flag(argv, norm, value)
        explicit_flags.add(norm)


def _merged_passthrough(config: VenusConfig) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for name, section in (
        ("algorithm.arguments", config.algorithm.arguments),
        ("deployment.slime", config.deployment.slime),
    ):
        if not isinstance(section, Mapping):
            raise TypeError(f"{name} must be a mapping, got {type(section).__name__}")
        for key, value in section.items():
            merged[_normalize_flag(str(key))] = thaw(value)
    return merged


def load_config(source: str | Path) -> VenusConfig:
    """Load and strictly validate a six-dimension YAML configuration file."""
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise ConfigError("config", f"file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError("config", f"invalid YAML: {exc}") from exc
    return validate_config(raw)


def _append_model_and_task_flags(argv: list[str], explicit_flags: set[str], config: VenusConfig) -> None:
    custom_rm = config.task.reward.get("custom_path")
    if custom_rm:
        explicit_flags.add("custom-rm-path")
    _append_optional_flags(
        argv,
        (
            ("hf-checkpoint", config.models.actor.get("checkpoint")),
            ("tokenizer-model", config.models.actor.get("tokenizer")),
            ("ref-load", config.models.reference.get("checkpoint") if config.models.reference else None),
            (
                (
                    "qat-teacher-model"
                    if ("qat-format" in config.algorithm.arguments or "qat_format" in config.algorithm.arguments)
                    else "opd-teacher-load"
                ),
                config.models.teacher.get("checkpoint") if config.models.teacher else None,
            ),
            ("prompt-data", config.task.dataset.get("path")),
            ("input-key", config.task.dataset.get("input_key")),
            ("label-key", config.task.dataset.get("label_key")),
            ("rollout-max-response-len", config.task.sampling.get("max_response_len")),
            ("rollout-temperature", config.task.sampling.get("temperature")),
            ("rm-type", config.task.reward.get("type")),
            ("custom-rm-path", custom_rm),
        ),
    )


def _append_opd_hooks(argv: list[str], explicit_flags: set[str], passthrough: Mapping[str, Any]) -> None:
    if not (passthrough.get("use-opd") or passthrough.get("opd-objective") or passthrough.get("opd-signal-source")):
        return
    raw_obj = str(passthrough.get("opd-objective") or "vanilla").strip().lower().replace("-", "_")
    objective = _OPD_OBJECTIVE_ALIASES.get(raw_obj, raw_obj)
    signal_source = str(passthrough.get("opd-signal-source") or "online_teacher").strip().lower()
    opd_type = str(passthrough.get("opd-type") or "").strip().lower()
    if objective != "vanilla":
        _append_default_flag(argv, explicit_flags, "opd-strategy-path", _OPD_STRATEGY_PATH)
    if signal_source == "offline_cache":
        _append_default_flag(argv, explicit_flags, "rollout-function-path", _OPD_DISPATCH_ROLLOUT_PATH)
    if objective == "tropd":
        _append_default_flag(argv, explicit_flags, "custom-generate-function-path", _OPD_DISPATCH_GENERATE_PATH)
    needs_dispatch_rm = signal_source != "online_teacher" or opd_type == "sglang"
    if needs_dispatch_rm:
        _append_default_flag(argv, explicit_flags, "custom-rm-path", _OPD_DISPATCH_RM_PATH)
        _append_default_flag(argv, explicit_flags, "custom-reward-post-process-path", _OPD_DISPATCH_POST_PATH)
    if needs_dispatch_rm or objective != "vanilla":
        _append_default_flag(argv, explicit_flags, "custom-rollout-log-function-path", _OPD_DISPATCH_LOG_PATH)


def _append_mode_and_harness_hooks(argv: list[str], explicit_flags: set[str], config: VenusConfig) -> None:
    mode = config.algorithm.mode
    if mode in {"async", "pipeline_rl"}:
        _append_default_flag(argv, explicit_flags, "rollout-function-path", _FULLY_ASYNC_ROLLOUT_PATH)
    if mode == "pipeline_rl":
        _append_default_flag(argv, explicit_flags, "flush-cache-interval", 0)
    if config.harness.name:
        _append_default_flag(argv, explicit_flags, "custom-generate-function-path", _HARNESS_GENERATE_PATH)


def _append_algorithm_and_deployment_flags(argv: list[str], env: dict[str, str], config: VenusConfig) -> None:
    alg = config.algorithm
    dep = config.deployment
    out_dir = Path(dep.output_dir)
    _append_optional_flags(
        argv,
        (
            ("rollout-batch-size", alg.rollout["batch_size"]),
            ("n-samples-per-prompt", alg.rollout["n_samples_per_prompt"]),
            ("global-batch-size", alg.update["global_batch_size"]),
            ("num-rollout", alg.rollout.get("num_rollout")),
            ("lr", alg.optimizer.get("lr")),
            ("advantage-estimator", alg.advantage.get("estimator")),
            ("tensor-model-parallel-size", alg.train_backend["tp"]),
            ("pipeline-model-parallel-size", alg.train_backend["pp"]),
            ("context-parallel-size", alg.train_backend["cp"]),
            ("actor-num-nodes", dep.resources["num_nodes"]),
            ("actor-num-gpus-per-node", dep.resources["gpus_per_node"]),
            ("save", str(dep.checkpoint.get("save_dir") or (out_dir / "checkpoints"))),
            ("save-interval", dep.checkpoint.get("save_interval")),
        ),
    )
    if alg.mode in {"async", "pipeline_rl", "decoupled"}:
        env.setdefault("SLIME_TRAINING_MODE", alg.mode)

    insight_cfg = dep.insight
    if insight_cfg.get("enabled", False):
        _append_optional_flags(
            argv,
            (
                ("use-insight", True),
                ("insight-dir", str(insight_cfg.get("dir") or (out_dir / "insight"))),
                ("insight-run-name", insight_cfg.get("run_name") or insight_cfg.get("run_id")),
                (
                    "insight-live-interval",
                    (
                        insight_cfg.get("live_interval")
                        if insight_cfg.get("live_interval") is not None
                        else insight_cfg.get("sample_interval_s")
                    ),
                ),
            ),
        )


def _apply_harness_and_sandbox_env(env: dict[str, str], config: VenusConfig) -> None:
    if config.harness.name:
        env["SLIME_HARNESS"] = config.harness.name
    if config.harness.workdir:
        env["SLIME_HARNESS_WORKDIR"] = config.harness.workdir
    effective_sb: dict[str, Any] = dict(thaw(config.runtime.sandbox))
    for key, val in thaw(config.harness.sandbox).items():
        if (
            key in {"labels", "resources", "environment"}
            and isinstance(effective_sb.get(key), dict)
            and isinstance(val, dict)
        ):
            effective_sb[key] = {**effective_sb[key], **val}
        else:
            effective_sb[key] = val
    if not effective_sb:
        return
    for key, env_name, transform in _SANDBOX_SCALAR_ENV:
        val = effective_sb.get(key)
        if val is not None and val != "":
            env[env_name] = transform(val)
    for key, env_name in _SANDBOX_JSON_ENV:
        if effective_sb.get(key):
            env[env_name] = json.dumps(effective_sb[key], sort_keys=True, separators=(",", ":"))
    if effective_sb.get("network_policy"):
        compiled_policy = compile_tcloud_network_policy(effective_sb["network_policy"])
        if compiled_policy is not None:
            env["TCLOUD_NETWORK_POLICY_JSON"] = json.dumps(compiled_policy, sort_keys=True, separators=(",", ":"))


def compile_config(config: VenusConfig) -> CompiledConfig:
    """Compile validated six-dimension VenusConfig into deterministic Slime CLI argv and env."""
    argv: list[str] = []
    env: dict[str, str] = {str(k): str(v) for k, v in config.runtime.environment.items()}
    passthrough = _merged_passthrough(config)
    explicit_flags = set(passthrough.keys())

    _append_model_and_task_flags(argv, explicit_flags, config)
    _append_algorithm_and_deployment_flags(argv, env, config)
    _append_opd_hooks(argv, explicit_flags, passthrough)
    _append_mode_and_harness_hooks(argv, explicit_flags, config)
    _apply_harness_and_sandbox_env(env, config)

    for section in (config.algorithm.arguments, config.deployment.slime):
        for key in sorted(section.keys()):
            _append_flag(argv, key, thaw(section[key]))

    return CompiledConfig(
        entrypoint="train.py",
        argv=tuple(argv),
        env=dict(sorted(env.items())),
        working_dir=config.runtime.working_dir,
        normalized_config=config.to_dict(),
    )


def format_command(compiled: CompiledConfig, *, python_executable: str = "python3") -> str:
    """Format compiled env + slime launch command as a copy-pasteable shell string."""
    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in compiled.env.items())
    cmd_str = " ".join(shlex.quote(tok) for tok in compiled.command(python_executable))
    return f"{env_prefix} {cmd_str}" if env_prefix else cmd_str


def validate(source: str | Path) -> CompiledConfig:
    """Validate YAML config against all parameter gates and return the compiled Slime command."""
    return compile_config(load_config(source))


def launch(source: str | Path, *, python_executable: str | None = None) -> int:
    """Validate, compile, and directly launch Slime."""
    compiled = validate(source)
    env = os.environ.copy()
    env.update(compiled.env)
    proc = subprocess.run(
        compiled.command(python_executable or sys.executable), cwd=compiled.working_dir, env=env, check=False
    )
    return int(proc.returncode)
