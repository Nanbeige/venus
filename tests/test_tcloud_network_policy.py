"""Torch-free unit & MockTransport tests for TCloudSandbox and network_policy compilation."""

from __future__ import annotations

import json

import httpx
import pytest

from venus.config import compile_config, validate_config
from venus.sandbox.network_policy import compile_tcloud_network_policy, validate_network_policy
from venus.sandbox.tcloud import TCloudSandbox


def test_compile_offline_allowlist_unrestricted_native_and_legacy():
    offline = compile_tcloud_network_policy(
        {
            "mode": "offline",
            "allow_cidrs": ["10.0.0.0/8", "192.0.2.10"],
            "allow_hosts": ["api-offline.example.com"],
            "block_code": 503,
            "block_body": "Offline",
        }
    )
    assert offline == {
        "defaultAction": "block",
        "rules": [
            {"id": "allow-cidrs", "match": {"cidrs": ["10.0.0.0/8", "192.0.2.10"]}, "action": "pass"},
            {"id": "allow-host-0", "match": {"host": "api-offline.example.com"}, "action": "pass"},
            {
                "id": "block-all-hosts",
                "match": {"host": "*"},
                "action": "block",
                "block": {"code": 503, "body": "Offline"},
            },
            {
                "id": "block-all-cidrs",
                "match": {"cidrs": ["0.0.0.0/0", "::/0"]},
                "action": "block",
                "block": {"code": 503, "body": "Offline"},
            },
        ],
    }

    assert compile_tcloud_network_policy({"mode": "unrestricted"}) is None
    assert compile_tcloud_network_policy({}) is None
    assert compile_tcloud_network_policy(None) is None

    native = compile_tcloud_network_policy(
        {
            "defaultAction": "block",
            "rules": [
                {"id": "allow-internal", "match": {"cidrs": ["198.51.100.0/24"]}, "action": "pass"},
            ],
        }
    )
    assert native == {
        "defaultAction": "block",
        "rules": [{"id": "allow-internal", "match": {"cidrs": ["198.51.100.0/24"]}, "action": "pass"}],
    }

    legacy = compile_tcloud_network_policy(
        {"default_action": "deny", "egress": [{"host": "api.internal", "ports": [80, 443], "action": "allow"}]}
    )
    assert legacy is not None
    assert legacy["defaultAction"] == "block"
    assert legacy["rules"][0] == {
        "id": "egress-0-p80",
        "match": {"host": "api.internal", "port": 80},
        "action": "pass",
    }
    assert legacy["rules"][1] == {
        "id": "egress-0-p443",
        "match": {"host": "api.internal", "port": 443},
        "action": "pass",
    }
    assert any(r["match"].get("host") == "*" and r["action"] == "block" for r in legacy["rules"])


def test_validate_network_policy_rejects_bad_inputs():
    with pytest.raises(ValueError, match="cannot mix"):
        validate_network_policy({"mode": "offline", "defaultAction": "block"})
    with pytest.raises(ValueError, match="invalid IP/CIDR"):
        validate_network_policy({"mode": "offline", "allow_cidrs": ["999.999.1.1/24"]})
    with pytest.raises(ValueError, match="unrestricted"):
        validate_network_policy({"mode": "unrestricted", "allow_cidrs": ["10.0.0.0/8"]})


@pytest.mark.asyncio
async def test_tcloud_sandbox_end_to_end_from_venus_config_env(tmp_path, monkeypatch):
    cfg = {
        "task": {"dataset": {"path": "/data/tasks.jsonl"}},
        "harness": {
            "name": "codex",
            "workdir": "/workspace",
            "sandbox": {
                "backend": "tcloud",
                "image": "registry.example.com/venus/python:3.12.9",
                "timeout_sec": 600,
                "ready_timeout_sec": 120,
                "labels": {"cluster": "cluster-a"},
                "resources": {"cpu": 2, "memory": 4, "disk": 10},
                "network_policy": {
                    "mode": "offline",
                    "allow_cidrs": ["10.0.0.0/8"],
                    "block_code": 503,
                    "block_body": "offline",
                },
            },
        },
        "models": {"actor": {"checkpoint": "/models/Qwen3-8B"}},
        "runtime": {"working_dir": str(tmp_path)},
        "algorithm": {"rollout": {"batch_size": 8, "n_samples_per_prompt": 4}, "update": {"global_batch_size": 32}},
        "deployment": {"output_dir": str(tmp_path / "out"), "resources": {"num_nodes": 1, "gpus_per_node": 1}},
    }
    compiled = compile_config(validate_config(cfg))
    for k, v in compiled.env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("TCLOUD_SANDBOX_BASE_URL", "https://tcloud.internal")
    monkeypatch.setenv("TCLOUD_SANDBOX_API_TOKEN", "tok-live")
    monkeypatch.setenv("TCLOUD_SANDBOX_OWNER_LIST", "owner@example.com")

    seen_create: dict = {}
    probe_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal probe_calls
        p = req.url.path
        if p.endswith("/create/"):
            seen_create.update(json.loads(req.content))
            return httpx.Response(200, json={"code": 0, "message": "", "result": ""})
        if p.endswith("/get/"):
            return httpx.Response(200, json={"code": 0, "result": {"status": "running"}})
        if p.endswith("/exec/sync/"):
            body = json.loads(req.content)
            if body["input"] == "true":
                probe_calls += 1
                if probe_calls == 1:
                    return httpx.Response(200, json={"code": 3003, "message": "upstream reset", "result": ""})
                return httpx.Response(200, json={"code": 0, "result": {"exitCode": 0, "stdout": "", "stderr": ""}})
            return httpx.Response(200, json={"code": 0, "result": {"exitCode": 0, "stdout": "ok\n", "stderr": ""}})
        if p.endswith("/destroy/"):
            return httpx.Response(200, json={"code": 0, "result": ""})
        return httpx.Response(404)

    async def _no_sleep(_: float) -> None:
        return None

    sb = TCloudSandbox.from_env(transport=httpx.MockTransport(handler))
    sb._sleep = _no_sleep

    async with sb:
        code, out, err = await sb.exec("echo ok")
        assert code == 0 and out == "ok\n" and err == ""

    assert probe_calls == 2
    assert seen_create["label"] == {"cluster": "cluster-a"}
    assert seen_create["quota"] == {"cpu": 2, "memory": 4, "disk": 10}
    np = seen_create["additional"]["networkPolicy"]
    assert np["defaultAction"] == "block"
    assert np["rules"][0] == {"id": "allow-cidrs", "match": {"cidrs": ["10.0.0.0/8"]}, "action": "pass"}
    assert np["rules"][1] == {
        "id": "block-all-hosts",
        "match": {"host": "*"},
        "action": "block",
        "block": {"code": 503, "body": "offline"},
    }


def test_legacy_ingress_and_cluster_are_rejected_explicitly() -> None:
    with pytest.raises(ValueError, match="ingress"):
        validate_network_policy({"default_action": "deny", "ingress": [{"cidr": "192.0.2.0/24", "action": "allow"}]})
    with pytest.raises(ValueError, match="cluster"):
        validate_network_policy({"default_action": "deny", "cluster": "cluster-a"})


def test_catch_all_blocks_ipv6_and_legacy_egress_defaults_fail_closed() -> None:
    offline = compile_tcloud_network_policy({"mode": "offline"})
    assert offline is not None
    cidr_rule = next(r for r in offline["rules"] if r["id"] == "block-all-cidrs")
    assert cidr_rule["match"]["cidrs"] == ["0.0.0.0/0", "::/0"]

    legacy_allowlist = compile_tcloud_network_policy(
        {"egress": [{"host": "api.internal", "ports": [443], "action": "allow"}]}
    )
    assert legacy_allowlist is not None
    assert legacy_allowlist["defaultAction"] == "block"
    assert any(r["id"] == "block-all-cidrs" and "::/0" in r["match"]["cidrs"] for r in legacy_allowlist["rules"])
