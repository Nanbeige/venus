"""Strict parsing and semantic parameter gate for six-dimension Venus Config."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from venus.config.schema import (
    AlgorithmConfig,
    DeploymentConfig,
    FrozenMapping,
    HarnessConfig,
    ModelsConfig,
    RuntimeConfig,
    TaskConfig,
    VenusConfig,
    freeze,
)
from venus.sandbox.network_policy import validate_network_policy

_TOP_LEVEL_KEYS = frozenset({"task", "harness", "models", "runtime", "algorithm", "deployment"})
_VALID_MODES = frozenset({"sync", "async", "pipeline_rl", "decoupled"})
_VALID_HARNESSES = frozenset(
    {
        "aider",
        "claude-code",
        "claude-code-install-from-binary",
        "cline-cli",
        "codex",
        "custom",
        "gdpval-stirrup",
        "gemini-cli",
        "goose",
        "hermes",
        "kimi-cli",
        "llm-in-sandbox",
        "mimo",
        "mini-swe-agent",
        "miroflow",
        "openclaw",
        "opencode",
        "openhands",
        "pi",
        "qwen-coder",
        "stirrup",
        "swe-agent",
        "terminal-loop",
        "trae-agent",
        "vibe",
    }
)
_VALID_SANDBOX_BACKENDS = frozenset({"tcloud", "e2b", "local"})
_VALID_ADVANTAGE = frozenset({"grpo", "ppo", "reinforce_plus_plus", "rloo", "opd"})
_ENV_NAME_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Raw passthrough flags forbidden because they bypass validated six-dimension semantics
_FORBIDDEN_PASSTHROUGH_FLAGS = frozenset(
    {
        "hf-checkpoint",
        "prompt-data",
        "rollout-batch-size",
        "n-samples-per-prompt",
        "global-batch-size",
        "tensor-model-parallel-size",
        "pipeline-model-parallel-size",
        "context-parallel-size",
        "use-insight",
    }
)


class ConfigError(ValueError):
    """Structured parameter-gate error carrying the exact dotted config path."""

    def __init__(self, path: str, message: str) -> None:
        self.path = path
        self.detail = message
        super().__init__(f"{path}: {message}")


def _expect_mapping(raw: Any, path: str, *, allow_none: bool = False) -> Mapping[str, Any]:
    if raw is None and allow_none:
        return {}
    if not isinstance(raw, Mapping):
        raise ConfigError(path, f"expected mapping, got {type(raw).__name__}")
    return raw


def _reject_unknown_keys(data: Mapping[str, Any], allowed: frozenset[str], path: str) -> None:
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        raise ConfigError(path, f"unknown key(s): {', '.join(unknown)}")


def _expect_non_empty_str(val: Any, path: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ConfigError(path, "must be a non-empty string")
    if _CONTROL_CHAR_RE.search(val):
        raise ConfigError(path, "must not contain control characters")
    return val.strip()


def _expect_pos_int(val: Any, path: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ConfigError(path, f"must be a positive integer, got {val!r}")
    return val


def _expect_pos_float(val: Any, path: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0:
        raise ConfigError(path, f"must be a finite positive number, got {val!r}")
    return float(val)


def _freeze_mapping(data: Mapping[str, Any], path: str) -> FrozenMapping:
    try:
        return FrozenMapping(data)
    except ValueError as exc:
        raise ConfigError(path, str(exc)) from exc


def _freeze_value(value: Any, path: str) -> Any:
    try:
        return freeze(value)
    except ValueError as exc:
        raise ConfigError(path, str(exc)) from exc


def _validate_network_policy(policy: Mapping[str, Any], path: str) -> None:
    validate_network_policy(policy, path, error_factory=ConfigError)


def _validate_sandbox_mappings(sb: Mapping[str, Any], path: str) -> None:
    if sb.get("labels") is not None:
        for k, v in _expect_mapping(sb["labels"], f"{path}.labels").items():
            _expect_non_empty_str(k, f"{path}.labels")
            _expect_non_empty_str(v, f"{path}.labels.{k}")
    if sb.get("resources") is not None:
        for k, v in _expect_mapping(sb["resources"], f"{path}.resources").items():
            _expect_non_empty_str(k, f"{path}.resources")
            _expect_pos_float(v, f"{path}.resources.{k}")
    if "environment" in sb:
        for k, v in _expect_mapping(sb["environment"], f"{path}.environment").items():
            if not isinstance(k, str) or not _ENV_NAME_RE.fullmatch(k):
                raise ConfigError(f"{path}.environment.{k}", "invalid environment variable name")
            if not isinstance(v, (str, int, float, bool)):
                raise ConfigError(f"{path}.environment.{k}", "must be a scalar")


def _validate_sandbox_block(sb: Mapping[str, Any], path: str) -> None:
    if not sb:
        return
    _reject_unknown_keys(
        sb,
        frozenset(
            {
                "backend",
                "image",
                "timeout_sec",
                "ready_timeout_sec",
                "resources",
                "labels",
                "environment",
                "network_policy",
                "endpoint",
            }
        ),
        path,
    )
    backend: str | None = None
    if "backend" in sb:
        backend = _expect_non_empty_str(sb["backend"], f"{path}.backend").lower()
        if backend not in _VALID_SANDBOX_BACKENDS:
            raise ConfigError(f"{path}.backend", f"must be one of {sorted(_VALID_SANDBOX_BACKENDS)}, got {backend!r}")
    if "image" in sb:
        _expect_non_empty_str(sb["image"], f"{path}.image")
    if "timeout_sec" in sb:
        _expect_pos_int(sb["timeout_sec"], f"{path}.timeout_sec")
    if "ready_timeout_sec" in sb:
        _expect_pos_int(sb["ready_timeout_sec"], f"{path}.ready_timeout_sec")
    _validate_sandbox_mappings(sb, path)
    if "network_policy" in sb and sb["network_policy"] is not None:
        if backend == "local":
            raise ConfigError(f"{path}.network_policy", "network_policy is not supported when backend='local'")
        _validate_network_policy(
            _expect_mapping(sb["network_policy"], f"{path}.network_policy"), f"{path}.network_policy"
        )


def _validate_passthrough_value(value: Any, path: str) -> None:
    if isinstance(value, str):
        if "\n" in value or "\r" in value or _CONTROL_CHAR_RE.search(value):
            raise ConfigError(path, "raw argument value must not contain newlines or control characters")
        return
    if isinstance(value, float) and not math.isfinite(value):
        raise ConfigError(path, f"raw argument value must be finite, got {value!r}")
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _validate_passthrough_value(item, f"{path}[{idx}]")
        return
    if isinstance(value, Mapping):
        for sub_k, sub_v in value.items():
            if not isinstance(sub_k, str):
                raise ConfigError(path, f"raw argument nested key must be a string, got {type(sub_k).__name__}")
            _validate_passthrough_value(sub_v, f"{path}.{sub_k}")


def _validate_passthrough_args(args_map: Mapping[str, Any], path: str) -> None:
    for k, v in args_map.items():
        if not isinstance(k, str) or not k.strip() or any(ch.isspace() for ch in k) or _CONTROL_CHAR_RE.search(k):
            raise ConfigError(
                f"{path}.{k}",
                "raw argument flag name must be a non-empty string without whitespace or control characters",
            )
        norm = k.lstrip("-").replace("_", "-").lower()
        if not norm:
            raise ConfigError(f"{path}.{k}", "raw argument flag name must not be empty")
        if norm in _FORBIDDEN_PASSTHROUGH_FLAGS:
            raise ConfigError(
                f"{path}.{k}",
                f"flag '--{norm}' is managed by the structured schema and cannot be overridden in raw arguments",
            )
        _validate_passthrough_value(v, f"{path}.{k}")


def _validate_task(raw: Any) -> TaskConfig:
    task_raw = _expect_mapping(raw, "task")
    _reject_unknown_keys(task_raw, frozenset({"dataset", "sampling", "reward", "evaluation"}), "task")
    dataset_raw = _expect_mapping(task_raw.get("dataset"), "task.dataset")
    _expect_non_empty_str(dataset_raw.get("path"), "task.dataset.path")
    sampling_raw = _expect_mapping(task_raw.get("sampling"), "task.sampling", allow_none=True)
    if "max_response_len" in sampling_raw:
        _expect_pos_int(sampling_raw["max_response_len"], "task.sampling.max_response_len")
    if "temperature" in sampling_raw:
        _expect_pos_float(sampling_raw["temperature"], "task.sampling.temperature")
    reward_raw = _expect_mapping(task_raw.get("reward"), "task.reward", allow_none=True)
    eval_raw = task_raw.get("evaluation") or []
    if not isinstance(eval_raw, list):
        raise ConfigError("task.evaluation", "must be a list")
    return TaskConfig(
        dataset=_freeze_mapping(dataset_raw, "task.dataset"),
        sampling=_freeze_mapping(sampling_raw, "task.sampling"),
        reward=_freeze_mapping(reward_raw, "task.reward"),
        evaluation=tuple(_freeze_value(x, f"task.evaluation[{i}]") for i, x in enumerate(eval_raw)),
    )


def _validate_harness(raw: Any) -> HarnessConfig:
    harness_raw = _expect_mapping(raw, "harness", allow_none=True)
    _reject_unknown_keys(
        harness_raw, frozenset({"name", "workdir", "seed", "sandbox", "kwargs", "verifier"}), "harness"
    )
    h_name = harness_raw.get("name")
    if h_name is not None:
        h_name = _expect_non_empty_str(h_name, "harness.name").lower()
        canonical = h_name.replace("_", "-")
        if canonical not in _VALID_HARNESSES:
            raise ConfigError("harness.name", f"must be one of {sorted(_VALID_HARNESSES)}, got {h_name!r}")
    h_seed = harness_raw.get("seed", 42)
    if isinstance(h_seed, bool) or not isinstance(h_seed, int):
        raise ConfigError("harness.seed", "must be an integer")
    h_sb = _expect_mapping(harness_raw.get("sandbox"), "harness.sandbox", allow_none=True)
    _validate_sandbox_block(h_sb, "harness.sandbox")
    return HarnessConfig(
        name=h_name,
        workdir=(
            _expect_non_empty_str(harness_raw["workdir"], "harness.workdir")
            if harness_raw.get("workdir") is not None
            else None
        ),
        seed=h_seed,
        sandbox=_freeze_mapping(h_sb, "harness.sandbox"),
        kwargs=_freeze_mapping(
            _expect_mapping(harness_raw.get("kwargs"), "harness.kwargs", allow_none=True), "harness.kwargs"
        ),
        verifier=_freeze_mapping(
            _expect_mapping(harness_raw.get("verifier"), "harness.verifier", allow_none=True), "harness.verifier"
        ),
    )


def _validate_models(raw: Any) -> ModelsConfig:
    models_raw = _expect_mapping(raw, "models")
    _reject_unknown_keys(models_raw, frozenset({"actor", "teacher", "reference"}), "models")
    actor_raw = _expect_mapping(models_raw.get("actor"), "models.actor")
    _expect_non_empty_str(actor_raw.get("checkpoint"), "models.actor.checkpoint")
    optional: dict[str, FrozenMapping | None] = {}
    for role in ("teacher", "reference"):
        block = _expect_mapping(models_raw.get(role), f"models.{role}") if models_raw.get(role) is not None else None
        if block is not None:
            _expect_non_empty_str(block.get("checkpoint"), f"models.{role}.checkpoint")
        optional[role] = _freeze_mapping(block, f"models.{role}") if block is not None else None
    return ModelsConfig(
        actor=_freeze_mapping(actor_raw, "models.actor"), teacher=optional["teacher"], reference=optional["reference"]
    )


def _validate_runtime(raw: Any) -> RuntimeConfig:
    rt_raw = _expect_mapping(raw, "runtime", allow_none=True)
    _reject_unknown_keys(
        rt_raw, frozenset({"working_dir", "environment", "timeout_seconds", "sandbox", "observability"}), "runtime"
    )
    env_raw = _expect_mapping(rt_raw.get("environment"), "runtime.environment", allow_none=True)
    for k, v in env_raw.items():
        if not isinstance(k, str) or not _ENV_NAME_RE.fullmatch(k):
            raise ConfigError(f"runtime.environment.{k}", "invalid environment variable name")
        if not isinstance(v, (str, int, float, bool)):
            raise ConfigError(f"runtime.environment.{k}", "environment values must be scalar")
    rt_timeout = (
        _expect_pos_int(rt_raw["timeout_seconds"], "runtime.timeout_seconds")
        if rt_raw.get("timeout_seconds") is not None
        else None
    )
    rt_sb = _expect_mapping(rt_raw.get("sandbox"), "runtime.sandbox", allow_none=True)
    _validate_sandbox_block(rt_sb, "runtime.sandbox")
    return RuntimeConfig(
        working_dir=_expect_non_empty_str(rt_raw.get("working_dir", "."), "runtime.working_dir"),
        environment=_freeze_mapping(env_raw, "runtime.environment"),
        timeout_seconds=rt_timeout,
        sandbox=_freeze_mapping(rt_sb, "runtime.sandbox"),
        observability=_freeze_mapping(
            _expect_mapping(rt_raw.get("observability"), "runtime.observability", allow_none=True),
            "runtime.observability",
        ),
    )


def _validate_algorithm(raw: Any) -> AlgorithmConfig:
    alg_raw = _expect_mapping(raw, "algorithm")
    _reject_unknown_keys(
        alg_raw,
        frozenset({"mode", "rollout", "update", "optimizer", "advantage", "train_backend", "arguments"}),
        "algorithm",
    )
    mode = _expect_non_empty_str(alg_raw.get("mode", "sync"), "algorithm.mode").lower()
    if mode not in _VALID_MODES:
        raise ConfigError("algorithm.mode", f"must be one of {sorted(_VALID_MODES)}, got {mode!r}")

    roll_raw = _expect_mapping(alg_raw.get("rollout"), "algorithm.rollout", allow_none=True)
    upd_raw = _expect_mapping(alg_raw.get("update"), "algorithm.update", allow_none=True)
    opt_raw = _expect_mapping(alg_raw.get("optimizer"), "algorithm.optimizer", allow_none=True)
    adv_raw = _expect_mapping(alg_raw.get("advantage"), "algorithm.advantage", allow_none=True)
    tb_raw = _expect_mapping(alg_raw.get("train_backend"), "algorithm.train_backend", allow_none=True)
    extra_args = _expect_mapping(alg_raw.get("arguments"), "algorithm.arguments", allow_none=True)
    _validate_passthrough_args(extra_args, "algorithm.arguments")

    rbs = _expect_pos_int(roll_raw.get("batch_size", 32), "algorithm.rollout.batch_size")
    n_samples = _expect_pos_int(roll_raw.get("n_samples_per_prompt", 8), "algorithm.rollout.n_samples_per_prompt")
    gbs = _expect_pos_int(upd_raw.get("global_batch_size", rbs * n_samples), "algorithm.update.global_batch_size")
    if (rbs * n_samples) % gbs != 0:
        raise ConfigError(
            "algorithm.update.global_batch_size",
            f"rollout.batch_size * n_samples_per_prompt ({rbs} * {n_samples} = {rbs * n_samples}) must be divisible by global_batch_size ({gbs})",
        )
    if "lr" in opt_raw:
        _expect_pos_float(opt_raw["lr"], "algorithm.optimizer.lr")
    if "estimator" in adv_raw:
        est = _expect_non_empty_str(adv_raw["estimator"], "algorithm.advantage.estimator").lower()
        if est not in _VALID_ADVANTAGE:
            raise ConfigError(
                "algorithm.advantage.estimator", f"must be one of {sorted(_VALID_ADVANTAGE)}, got {est!r}"
            )

    tp = _expect_pos_int(tb_raw.get("tp", 1), "algorithm.train_backend.tp")
    pp = _expect_pos_int(tb_raw.get("pp", 1), "algorithm.train_backend.pp")
    cp = _expect_pos_int(tb_raw.get("cp", 1), "algorithm.train_backend.cp")
    return AlgorithmConfig(
        mode=mode,
        rollout=_freeze_mapping(
            {**roll_raw, "batch_size": rbs, "n_samples_per_prompt": n_samples}, "algorithm.rollout"
        ),
        update=_freeze_mapping({**upd_raw, "global_batch_size": gbs}, "algorithm.update"),
        optimizer=_freeze_mapping(opt_raw, "algorithm.optimizer"),
        advantage=_freeze_mapping(adv_raw, "algorithm.advantage"),
        train_backend=_freeze_mapping({**tb_raw, "tp": tp, "pp": pp, "cp": cp}, "algorithm.train_backend"),
        arguments=_freeze_mapping(extra_args, "algorithm.arguments"),
    )


def _validate_deployment(raw: Any, algorithm: AlgorithmConfig) -> DeploymentConfig:
    dep_raw = _expect_mapping(raw, "deployment")
    _reject_unknown_keys(
        dep_raw, frozenset({"output_dir", "resources", "insight", "checkpoint", "slime"}), "deployment"
    )
    output_dir = _expect_non_empty_str(dep_raw.get("output_dir"), "deployment.output_dir")
    res_raw = _expect_mapping(dep_raw.get("resources"), "deployment.resources", allow_none=True)
    insight_raw = _expect_mapping(dep_raw.get("insight"), "deployment.insight", allow_none=True)
    ckpt_raw = _expect_mapping(dep_raw.get("checkpoint"), "deployment.checkpoint", allow_none=True)
    slime_raw = _expect_mapping(dep_raw.get("slime"), "deployment.slime", allow_none=True)
    _validate_passthrough_args(slime_raw, "deployment.slime")

    num_nodes = _expect_pos_int(res_raw.get("num_nodes", 1), "deployment.resources.num_nodes")
    gpus_per_node = _expect_pos_int(res_raw.get("gpus_per_node", 8), "deployment.resources.gpus_per_node")
    tp, pp, cp = algorithm.train_backend["tp"], algorithm.train_backend["pp"], algorithm.train_backend["cp"]
    total_gpus = num_nodes * gpus_per_node
    model_parallel = tp * pp * cp
    if total_gpus % model_parallel != 0:
        raise ConfigError(
            "deployment.resources",
            f"total GPUs ({num_nodes} * {gpus_per_node} = {total_gpus}) must be divisible by tp*pp*cp ({tp}*{pp}*{cp} = {model_parallel})",
        )
    return DeploymentConfig(
        output_dir=output_dir,
        resources=_freeze_mapping(
            {**res_raw, "num_nodes": num_nodes, "gpus_per_node": gpus_per_node}, "deployment.resources"
        ),
        insight=_freeze_mapping(insight_raw, "deployment.insight"),
        checkpoint=_freeze_mapping(ckpt_raw, "deployment.checkpoint"),
        slime=_freeze_mapping(slime_raw, "deployment.slime"),
    )


def validate_config(raw: Any) -> VenusConfig:
    """Parse and strictly validate a six-dimension Venus Config mapping."""
    root = _expect_mapping(raw, "config")
    _reject_unknown_keys(root, _TOP_LEVEL_KEYS, "config")
    algorithm = _validate_algorithm(root.get("algorithm"))
    harness = _validate_harness(root.get("harness"))
    runtime = _validate_runtime(root.get("runtime"))
    effective_backend = str(harness.sandbox.get("backend") or runtime.sandbox.get("backend") or "").lower()
    effective_policy = (
        harness.sandbox["network_policy"]
        if "network_policy" in harness.sandbox
        else runtime.sandbox.get("network_policy")
    )
    if effective_backend == "local" and effective_policy is not None:
        raise ConfigError("harness.sandbox.network_policy", "network_policy is not supported when backend='local'")
    return VenusConfig(
        task=_validate_task(root.get("task")),
        harness=harness,
        models=_validate_models(root.get("models")),
        runtime=runtime,
        algorithm=algorithm,
        deployment=_validate_deployment(root.get("deployment"), algorithm),
    )


CLIENT_FIELDS = MappingProxyType(
    {
        "provider": {"read_by": "create_rollout_provider"},
        "endpoint": {"read_by": "create_rollout_provider"},
        "model_id": {"read_by": "create_rollout_provider"},
        "api_key_env": {"read_by": "create_rollout_provider"},
        "headers": {"read_by": "create_rollout_provider"},
        "request_timeout_sec": {"read_by": "create_rollout_provider", "session": True},
        "transient_retries": {"read_by": "create_rollout_provider"},
        "max_turns_per_sid": {"read_by": "ModelEndpointService"},
        "stream_first_byte_timeout_sec": {"read_by": "ModelEndpointService.get", "session": True},
        "stream_heartbeat_interval_sec": {"read_by": "ModelEndpointService.get", "session": True},
        "client_cleanup_margin_sec": {"read_by": "validate_config", "session": True},
        "request_defaults": {"read_by": "_ProviderBackend.__init__", "session": True},
        "request_overrides": {"read_by": "_ProviderBackend.__init__", "session": True},
        "prompt_cache_key_template": {"read_by": "_ProviderBackend.__init__"},
        "capabilities": {"read_by": "create_rollout_provider"},
        "weight_sync_endpoint": {"read_by": "create_rollout_provider", "service": False},
        "tokenizer_fingerprint": {"read_by": "create_rollout_provider", "service": False},
    }
)
