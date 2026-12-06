"""Tests for Venus six-dimension YAML compiler, parameter gate, validate & launch CLI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from venus.config import ConfigError, compile_config, format_command, launch, validate, validate_config
from venus.config.cli import main as cli_main


def _sample_config(tmp_path) -> dict:
    return {
        "task": {
            "dataset": {"path": "/data/gsm8k.jsonl", "input_key": "prompt", "label_key": "answer"},
            "sampling": {"max_response_len": 4096, "temperature": 0.7},
            "reward": {"type": "math"},
        },
        "harness": {
            "name": "codex",
            "workdir": "/workspace",
            "seed": 7,
            "sandbox": {
                "backend": "tcloud",
                "image": "registry/agent-sandbox:v1",
                "timeout_sec": 900,
                "network_policy": {
                    "default_action": "deny",
                    "egress": [{"host": "api.internal", "ports": [443], "action": "allow"}],
                },
            },
        },
        "models": {
            "actor": {"checkpoint": "/models/Qwen3-8B"},
            "reference": {"checkpoint": "/models/Qwen3-8B"},
        },
        "runtime": {
            "working_dir": str(tmp_path),
            "environment": {"NCCL_DEBUG": "WARN"},
            "timeout_seconds": 3600,
        },
        "algorithm": {
            "mode": "sync",
            "rollout": {"batch_size": 32, "n_samples_per_prompt": 8, "num_rollout": 100},
            "update": {"global_batch_size": 64},
            "optimizer": {"lr": 1e-6},
            "advantage": {"estimator": "grpo"},
            "train_backend": {"tp": 2, "pp": 2, "cp": 1},
            "arguments": {"kl-loss-coef": 0.01},
        },
        "deployment": {
            "output_dir": str(tmp_path / "out"),
            "resources": {"num_nodes": 2, "gpus_per_node": 8},
            "insight": {"enabled": True, "run_id": "grpo-qwen3-8b"},
            "checkpoint": {"save_interval": 25},
        },
    }


def test_validate_prints_slime_command_and_launch_executes(tmp_path, capsys, monkeypatch):
    cfg_file = tmp_path / "run.yaml"
    cfg_file.write_text(yaml.safe_dump(_sample_config(tmp_path)), encoding="utf-8")

    compiled = validate(cfg_file)
    assert compiled.entrypoint == "train.py"
    assert "--hf-checkpoint" in compiled.argv and "/models/Qwen3-8B" in compiled.argv
    assert "--use-insight" in compiled.argv
    assert "--insight-run-name" in compiled.argv and "grpo-qwen3-8b" in compiled.argv
    assert compiled.env["SLIME_HARNESS"] == "codex"
    assert compiled.env["SLIME_SANDBOX_BACKEND"] == "tcloud"
    assert "TCLOUD_NETWORK_POLICY_JSON" in compiled.env

    # CLI validate prints copy-pasteable slime launch command
    assert cli_main(["validate", str(cfg_file)]) == 0
    out = capsys.readouterr().out.strip()
    assert out == format_command(compiled)
    assert "python3 train.py" in out and "--use-insight" in out and "SLIME_HARNESS=codex" in out

    # CLI validate --json outputs structured command
    assert cli_main(["validate", "--json", str(cfg_file)]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["entrypoint"] == "train.py"
    assert parsed["env"]["SLIME_SANDBOX_BACKEND"] == "tcloud"

    # launch directly spawns subprocess with compiled command, env, and cwd
    captured: dict = {}

    def fake_run(cmd, *, cwd, env, check):
        captured["cmd"] = cmd
        captured["cwd"] = cwd
        captured["env"] = env
        captured["check"] = check
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("venus.config.compiler.subprocess.run", fake_run)
    assert launch(cfg_file) == 0
    assert captured["cmd"][1:] == ["train.py", *compiled.argv]
    assert captured["cwd"] == str(tmp_path)
    assert captured["env"]["SLIME_HARNESS"] == "codex"
    assert cli_main(["launch", str(cfg_file)]) == 0
    assert cli_main(["run", str(cfg_file)]) == 0


@pytest.mark.parametrize(
    "mutator,expected_path",
    [
        (lambda c: c.__setitem__("unknown_dim", {}), "config"),
        (
            lambda c: c["algorithm"]["update"].__setitem__("global_batch_size", 50),
            "algorithm.update.global_batch_size",
        ),
        (lambda c: c["algorithm"]["train_backend"].__setitem__("tp", 3), "deployment.resources"),
        (lambda c: c["algorithm"].__setitem__("mode", "invalid_mode"), "algorithm.mode"),
        (lambda c: c["harness"]["sandbox"].__setitem__("backend", "docker_evil"), "harness.sandbox.backend"),
        (
            lambda c: c["harness"]["sandbox"]["network_policy"]["egress"][0].__setitem__("ports", [99999]),
            "harness.sandbox.network_policy.egress[0].ports",
        ),
        (
            lambda c: c["algorithm"]["arguments"].__setitem__("hf-checkpoint", "/override"),
            "algorithm.arguments.hf-checkpoint",
        ),
        (
            lambda c: c["algorithm"]["arguments"].__setitem__("custom-note", "bad\ninjection"),
            "algorithm.arguments.custom-note",
        ),
        (lambda c: c["runtime"]["environment"].__setitem__("1BAD_ENV", "x"), "runtime.environment.1BAD_ENV"),
        (lambda c: c["models"]["actor"].__setitem__("checkpoint", "   "), "models.actor.checkpoint"),
    ],
)
def test_parameter_gates_reject_invalid_configs(tmp_path, mutator, expected_path):
    cfg = _sample_config(tmp_path)
    mutator(cfg)
    with pytest.raises(ConfigError) as exc_info:
        validate_config(cfg)
    assert expected_path in exc_info.value.path


def test_venus_config_compiles_offline_policy_and_cluster_labels(tmp_path):
    cfg = _sample_config(tmp_path)
    cfg["harness"]["sandbox"] = {
        "backend": "tcloud",
        "image": "registry.example.com/venus/python:3.12.9",
        "timeout_sec": 600,
        "ready_timeout_sec": 300,
        "labels": {"cluster": "cluster-a"},
        "resources": {"cpu": 2, "memory": 4, "disk": 10},
        "network_policy": {
            "mode": "offline",
            "allow_cidrs": ["10.0.0.0/8"],
            "allow_hosts": ["api-offline.example.com"],
            "block_code": 503,
            "block_body": "Offline sandbox",
        },
    }
    cfg_file = tmp_path / "offline_hk.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    compiled = validate(cfg_file)
    assert json.loads(compiled.env["TCLOUD_SANDBOX_LABELS_JSON"]) == {"cluster": "cluster-a"}
    assert json.loads(compiled.env["TCLOUD_SANDBOX_RESOURCES_JSON"]) == {"cpu": 2, "memory": 4, "disk": 10}
    assert compiled.env["SLIME_SANDBOX_READY_TIMEOUT_SEC"] == "300"

    np = json.loads(compiled.env["TCLOUD_NETWORK_POLICY_JSON"])
    assert np["defaultAction"] == "block"
    assert np["rules"][0] == {"id": "allow-cidrs", "match": {"cidrs": ["10.0.0.0/8"]}, "action": "pass"}
    assert np["rules"][1] == {
        "id": "allow-host-0",
        "match": {"host": "api-offline.example.com"},
        "action": "pass",
    }
    assert np["rules"][2]["match"] == {"host": "*"}
    assert np["rules"][2]["block"] == {"code": 503, "body": "Offline sandbox"}


def test_venus_config_supports_native_tcloud_network_policy_and_unrestricted(tmp_path):
    cfg = _sample_config(tmp_path)
    cfg["harness"]["sandbox"]["network_policy"] = {
        "defaultAction": "block",
        "rules": [
            {"id": "allow-proxy", "match": {"cidrs": ["198.51.100.0/24"]}, "action": "pass"},
            {
                "id": "block-all",
                "match": {"host": "*"},
                "action": "block",
                "block": {"code": 503, "body": "No egress"},
            },
        ],
    }
    compiled = validate_config(cfg)

    out = compile_config(compiled)
    np = json.loads(out.env["TCLOUD_NETWORK_POLICY_JSON"])
    assert np["defaultAction"] == "block"
    assert len(np["rules"]) == 2

    cfg["harness"]["sandbox"]["network_policy"] = {"mode": "unrestricted"}
    out2 = compile_config(validate_config(cfg))
    assert "TCLOUD_NETWORK_POLICY_JSON" not in out2.env


@pytest.mark.parametrize(
    "bad_policy,expected_path",
    [
        ({"mode": "invalid"}, "harness.sandbox.network_policy.mode"),
        ({"mode": "offline", "allow_cidrs": ["not-a-cidr"]}, "harness.sandbox.network_policy.allow_cidrs[0]"),
        ({"mode": "offline", "block_code": 999}, "harness.sandbox.network_policy.block_code"),
        ({"mode": "unrestricted", "allow_hosts": ["a.com"]}, "harness.sandbox.network_policy"),
        ({"mode": "offline", "defaultAction": "block"}, "harness.sandbox.network_policy"),
        ({"defaultAction": "deny", "rules": []}, "harness.sandbox.network_policy.defaultAction"),
        (
            {"defaultAction": "block", "rules": [{"match": {"host": "*"}, "action": "inject"}]},
            "harness.sandbox.network_policy.rules[0].inject",
        ),
    ],
)
def test_network_policy_parameter_gates(tmp_path, bad_policy, expected_path):
    cfg = _sample_config(tmp_path)
    cfg["harness"]["sandbox"]["network_policy"] = bad_policy
    with pytest.raises(ConfigError) as exc_info:
        validate_config(cfg)
    assert expected_path in exc_info.value.path


def test_compiled_cli_flags_exist_in_slime_and_venus_parsers(tmp_path: Path) -> None:
    """Every --flag emitted by venus.config.compiler must be defined in slime/venus argument definitions."""
    import ast

    repo_root = Path(__file__).resolve().parents[1]
    arg_files = [
        repo_root / "slime/utils/arguments.py",
        repo_root / "venus/opd/arguments.py",
        repo_root / "venus/qat/arguments.py",
    ]
    defined_flags: set[str] = set()
    for path in arg_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                        defined_flags.add(arg.value)

    # Megatron standard flags forwarded directly by slime's Megatron parser
    megatron_flags = {
        "--tensor-model-parallel-size",
        "--pipeline-model-parallel-size",
        "--context-parallel-size",
        "--lr",
        "--global-batch-size",
        "--save",
        "--save-interval",
        "--tokenizer-model",
    }
    known_flags = defined_flags | megatron_flags

    cfg = _sample_config(tmp_path)
    cfg["models"]["teacher"] = {"checkpoint": "/models/Qwen3-32B"}
    cfg["deployment"]["insight"] = {"enabled": True, "run_name": "grpo-qwen3-8b", "live_interval": 2.5}
    cfg_file = tmp_path / "full.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    compiled = validate(cfg_file)

    emitted = [tok for tok in compiled.argv if tok.startswith("--")]
    unknown = sorted(set(emitted) - known_flags)
    assert not unknown, f"Compiler emitted flags not registered in slime/venus parsers: {unknown}"
    assert "--insight-run-name" in compiled.argv
    assert "--insight-live-interval" in compiled.argv
    assert "--opd-teacher-load" in compiled.argv


def test_all_shipped_venus_yaml_examples_validate_cleanly() -> None:
    from venus.config.validate import _VALID_HARNESSES
    from venus.harness.catalog import HARNESS_CATALOG

    assert set(HARNESS_CATALOG) <= _VALID_HARNESSES
    repo_root = Path(__file__).resolve().parents[1]
    examples = sorted((repo_root / "examples").glob("venus_*.yaml"))
    assert len(examples) >= 5
    for example in examples:
        compiled = validate(example)
        assert compiled.entrypoint == "train.py"
        assert compiled.argv


def test_config_validate_and_compiler_hardening(tmp_path: Path) -> None:
    # Mixed-separator forbidden passthrough flag rejected
    cfg = _sample_config(tmp_path)
    cfg["algorithm"]["arguments"]["rollout_batch-size"] = 8
    with pytest.raises(ConfigError, match="rollout-batch-size"):
        validate_config(cfg)

    # List newline injection rejected
    cfg = _sample_config(tmp_path)
    cfg["algorithm"]["arguments"]["extra-tags"] = ["ok", "bad\nline"]
    with pytest.raises(ConfigError, match="newlines"):
        validate_config(cfg)

    # Trailing newline in env key rejected ($ vs \Z)
    cfg = _sample_config(tmp_path)
    cfg["runtime"]["environment"]["GOOD_KEY\n"] = "1"
    with pytest.raises(ConfigError, match="invalid environment variable name"):
        validate_config(cfg)

    # NaN float rejected
    cfg = _sample_config(tmp_path)
    cfg["task"]["sampling"]["temperature"] = float("nan")
    with pytest.raises(ConfigError, match="finite"):
        validate_config(cfg)

    # Unsupported value wrapped as ConfigError (not raw ValueError)
    cfg = _sample_config(tmp_path)
    cfg["harness"]["kwargs"] = {"bad_obj": object()}
    with pytest.raises(ConfigError):
        validate_config(cfg)

    # network_policy rejected on backend=local (both same-block and cross-block)
    cfg = _sample_config(tmp_path)
    cfg["harness"]["sandbox"] = {"backend": "local", "network_policy": {"mode": "offline"}}
    with pytest.raises(ConfigError, match="backend='local'"):
        validate_config(cfg)

    cfg = _sample_config(tmp_path)
    cfg["runtime"]["sandbox"] = {"network_policy": {"mode": "offline"}}
    cfg["harness"]["sandbox"] = {"backend": "local"}
    with pytest.raises(ConfigError, match="backend='local'"):
        validate_config(cfg)

    # algorithm.mode='decoupled' sets SLIME_TRAINING_MODE, and sandbox dicts deep-merge
    cfg = _sample_config(tmp_path)
    cfg["algorithm"]["mode"] = "decoupled"
    cfg["runtime"]["sandbox"] = {
        "labels": {"cluster": "c1", "team": "core"},
        "resources": {"cpu": 2, "memory": 4},
        "environment": {"A": "1", "B": "2"},
    }
    cfg["harness"]["sandbox"] = {
        "backend": "tcloud",
        "labels": {"env": "prod"},
        "resources": {"disk": 20},
        "environment": {"B": "override"},
    }
    compiled = compile_config(validate_config(cfg))
    assert compiled.env["SLIME_TRAINING_MODE"] == "decoupled"
    assert json.loads(compiled.env["TCLOUD_SANDBOX_LABELS_JSON"]) == {"cluster": "c1", "team": "core", "env": "prod"}
    assert json.loads(compiled.env["TCLOUD_SANDBOX_RESOURCES_JSON"]) == {"cpu": 2, "memory": 4, "disk": 20}
    assert json.loads(compiled.env["TCLOUD_SANDBOX_ENV_JSON"]) == {"A": "1", "B": "override"}


def test_harness_session_kwargs_collection_and_tool_config_hardening() -> None:
    from venus.config.collection import collection_policy
    from venus.config.harness_kwargs import validate_harness_kwargs
    from venus.config.harness_session import resolve_session_config, target_session_config
    from venus.config.tool_config import parse_tool_config

    # storage allowed when provider is inherited from runtime.sandbox
    merged = target_session_config(
        {
            "runtime": {"sandbox": {"provider": "tcloud"}},
            "harness": {
                "targets": [
                    {
                        "name": "codex",
                        "sandbox": {"storage": {"name": "vol", "mounts": [{"source": "s", "target": "/data"}]}},
                    }
                ]
            },
        },
        "codex",
    )
    assert merged["sandbox"]["provider"] == "tcloud" and merged["sandbox"]["storage"]["name"] == "vol"

    # Post-merge revalidation catches local + inherited image/storage/network_policy
    with pytest.raises(ValueError, match="local provider does not support"):
        resolve_session_config(
            {"harness": {"sandbox": {"provider": "tcloud", "image": "img:v1"}}},
            "codex",
            {"sandbox": {"provider": "local"}},
        )

    # Replacing network_policy format across layers does NOT mix keys
    replaced = resolve_session_config(
        {"harness": {"sandbox": {"provider": "tcloud", "network_policy": {"mode": "offline"}}}},
        "codex",
        {"sandbox": {"network_policy": {"defaultAction": "block", "rules": []}}},
    )
    assert replaced["sandbox"]["network_policy"] == {"defaultAction": "block", "rules": []}

    # Empty provider and float rpc_retries rejected
    with pytest.raises(ValueError, match="provider"):
        target_session_config({"harness": {"sandbox": {"provider": ""}}}, "codex")
    with pytest.raises(ValueError, match="positive integer"):
        target_session_config({"harness": {"sandbox": {"provider": "tcloud", "rpc_retries": 1.5}}}, "codex")

    # Protected env keys and invalid env key names rejected
    for key in ("CODEX_HOME", "CLAUDE_CONFIG_DIR", "AIDER_API_KEY", "HERMES_HOME", "VIBE_HOME"):
        with pytest.raises(ValueError, match="cannot override"):
            validate_harness_kwargs({"env": {key: "/tmp"}}, "harness.kwargs")
    with pytest.raises(ValueError, match="valid environment variable"):
        validate_harness_kwargs({"env": {"BAD;KEY": "1"}}, "harness.kwargs")

    # collection.py rejects ./. and deduplicates normalized paths
    with pytest.raises(ValueError):
        collection_policy({"workspace": "files", "files": ["./."]})
    with pytest.raises(ValueError, match="unique"):
        collection_policy({"workspace": "files", "files": ["a/b.txt", "./a/b.txt"]})

    # McpServerSpec rejects ../, __, and bool timeout_sec
    with pytest.raises(ValueError, match="invalid MCP server name"):
        parse_tool_config({"mcp": {"servers": {"../bad": {"transport": "sse", "url": "https://x"}}}})
    with pytest.raises(ValueError, match="invalid MCP server name"):
        parse_tool_config({"mcp": {"servers": {"a__b": {"transport": "sse", "url": "https://x"}}}})
    with pytest.raises(ValueError, match="timeout_sec"):
        parse_tool_config({"mcp": {"servers": {"ok": {"transport": "sse", "url": "https://x", "timeout_sec": True}}}})


def test_compiler_wires_harness_async_modes_and_opd_dispatch(tmp_path) -> None:
    cfg = _sample_config(tmp_path)
    cfg["algorithm"]["mode"] = "async"
    compiled = compile_config(validate_config(cfg))
    argv = list(compiled.argv)
    assert argv[argv.index("--custom-generate-function-path") + 1] == "venus.harness.tcloud.generate"
    assert (
        argv[argv.index("--rollout-function-path") + 1]
        == "slime.rollout.fully_async_rollout.generate_rollout_fully_async"
    )

    cfg["algorithm"]["mode"] = "pipeline_rl"
    compiled_pipe = compile_config(validate_config(cfg))
    pipe_argv = list(compiled_pipe.argv)
    assert (
        pipe_argv[pipe_argv.index("--rollout-function-path") + 1]
        == "slime.rollout.fully_async_rollout.generate_rollout_fully_async"
    )
    assert pipe_argv[pipe_argv.index("--flush-cache-interval") + 1] == "0"

    cfg["algorithm"]["arguments"]["custom-generate-function-path"] = "my.custom.generate"
    compiled_override = compile_config(validate_config(cfg))
    assert compiled_override.argv.count("--custom-generate-function-path") == 1
    assert (
        compiled_override.argv[compiled_override.argv.index("--custom-generate-function-path") + 1]
        == "my.custom.generate"
    )

    opd_cfg = _sample_config(tmp_path)
    opd_cfg["harness"] = {}
    opd_cfg["algorithm"]["arguments"] = {
        "use-opd": True,
        "opd-type": "megatron",
        "opd-objective": "gopd",
        "opd-signal-source": "online_teacher",
    }
    opd_meg = compile_config(validate_config(opd_cfg))
    assert opd_meg.argv[opd_meg.argv.index("--opd-strategy-path") + 1] == "venus.opd.registry.create_strategy"
    assert (
        opd_meg.argv[opd_meg.argv.index("--custom-rollout-log-function-path") + 1]
        == "venus.opd.recipes.dispatch.log_rollout_data"
    )
    assert "--custom-rm-path" not in opd_meg.argv
    assert "--custom-generate-function-path" not in opd_meg.argv

    opd_cfg["algorithm"]["arguments"]["opd-type"] = "sglang"
    opd_sg = compile_config(validate_config(opd_cfg))
    assert opd_sg.argv[opd_sg.argv.index("--custom-rm-path") + 1] == "venus.opd.recipes.dispatch.reward_func"
    assert (
        opd_sg.argv[opd_sg.argv.index("--custom-reward-post-process-path") + 1]
        == "venus.opd.recipes.dispatch.post_process_rewards"
    )

    opd_cfg["algorithm"]["arguments"] = {
        "use-opd": True,
        "opd-objective": "tropd",
        "opd-signal-source": "offline_cache",
    }
    opd_off = compile_config(validate_config(opd_cfg))
    assert (
        opd_off.argv[opd_off.argv.index("--rollout-function-path") + 1]
        == "venus.opd.recipes.dispatch.generate_rollout"
    )
    assert (
        opd_off.argv[opd_off.argv.index("--custom-generate-function-path") + 1]
        == "venus.opd.recipes.dispatch.generate"
    )
