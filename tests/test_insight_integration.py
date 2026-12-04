"""Verify minimal upstream Slime hooks delegate cleanly to standalone `venus-insight`."""

from __future__ import annotations

import asyncio
import sys
import time
from types import SimpleNamespace

import pytest


def test_disabled_has_zero_import_and_zero_overhead(monkeypatch):
    """With --use-insight=False, logging_utils never imports venus_insight."""
    for mod in list(sys.modules):
        if mod == "venus_insight" or mod.startswith("venus_insight."):
            del sys.modules[mod]
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(log=lambda *a, **k: None, finish=lambda *a, **k: None))
    monkeypatch.setitem(
        sys.modules,
        "slime.observability.wandb_utils",
        SimpleNamespace(init_wandb_primary=lambda *a, **k: None, init_wandb_secondary=lambda *a, **k: None),
    )
    monkeypatch.setitem(
        sys.modules, "slime.observability.tensorboard_utils", SimpleNamespace(_TensorboardAdapter=object)
    )

    from slime.observability import logging_utils

    args = SimpleNamespace(use_wandb=False, use_tensorboard=False, use_insight=False)
    logging_utils.init_tracking(args, primary=True)
    logging_utils.log(args, {"train/step": 0, "train/loss": 1.0}, step_key="train/step")
    logging_utils.finish_tracking(args)

    assert "venus_insight" not in sys.modules
    assert "venus_insight.integrations.slime.runtime" not in sys.modules


def test_enabled_roundtrip_to_parquet(tmp_path):
    """Verify full Parquet persistence via venus_insight.integrations.slime."""
    pytest.importorskip("venus_insight")
    from venus_insight.integrations import slime as insight
    from venus_insight.query.metrics import metric_catalog
    from venus_insight.query.rollouts import query_rollouts
    from venus_insight.storage.catalog import RunRegistry

    args = SimpleNamespace(
        use_insight=True,
        insight_dir=str(tmp_path),
        insight_run_name="slime-unit-run",
        insight_live_interval=0.0,
        insight_enable_samplers=False,
        hf_checkpoint="Qwen/Qwen2.5-0.5B",
        actor_num_nodes=1,
        actor_num_gpus_per_node=1,
    )
    adapter = insight.init_insight(args, primary=True, background=False)
    assert adapter is not None
    insight.log_metrics(args, {"train/step": 0, "train/ppo_kl": 0.015, "train/grad_norm": 0.9}, step_key="train/step")
    insight.log_phase("actor_train", 100.0, 105.0, rank=0, step=0)
    insight.log_rollout_samples(
        args,
        [{"index": 0, "group_index": 0, "prompt": "1+1=?", "response": "2", "reward": 1.0, "status": "completed"}],
        rollout_id=0,
        trainer_step=0,
    )
    insight.log_advantages(
        args,
        step=0,
        rollout_data={"sample_indices": [0], "advantages": [[0.5, 0.25]]},
        dp_rank=0,
        cp_rank=0,
        cp_size=1,
    )
    insight.log_engine_event("engine_fault", resource_id="http://127.0.0.1:15000", detail="test fault")
    insight.finish_insight(args)

    cat = RunRegistry(runs_dir=tmp_path).resolve("slime-unit-run")
    names = {m["name"] for m in metric_catalog(cat)["metrics"]}
    assert "train/ppo_kl" in names
    ro = query_rollouts(cat, limit=10)
    assert ro["total"] == 1
    assert ro["items"][0]["reward"] == 1.0


def test_traced_post_topology_and_weight_sync(tmp_path):
    """Verify on_rollout_manager_ready, traced_post attribution, weight_sync, and mpu advantages."""
    pytest.importorskip("venus_insight")
    from venus_insight.integrations import slime as insight
    from venus_insight.query.fleet import query_fleet
    from venus_insight.query.timeline import timeline_for
    from venus_insight.storage.catalog import RunRegistry

    args = SimpleNamespace(
        use_insight=True,
        insight_dir=str(tmp_path),
        insight_run_name="slim-hook-e2e",
        insight_live_interval=0.0,
        insight_enable_samplers=False,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
    )
    insight.init_insight(args, primary=True, background=False)

    grp = SimpleNamespace(
        _insight_addr_and_ports={0: {"host": "127.0.0.1", "port": 15000}, 1: {"host": "127.0.0.1", "port": 15002}},
        num_gpus_per_engine=1,
        worker_type="regular",
        router_ip="127.0.0.1",
    )
    server = SimpleNamespace(server_groups=[grp], router_ip="127.0.0.1", router_port=30000)
    insight.on_rollout_manager_ready(args, server)

    async def fake_post(url, payload, headers=None, return_headers=False):
        out = {
            "meta_info": {
                "id": "req-1",
                "weight_version": "2",
                "time_to_first_token": 0.04,
                "e2e_latency": 0.5,
                "prompt_tokens": 32,
                "completion_tokens": 64,
                "cached_tokens": 8,
            }
        }
        return (out, {"X-SMG-Worker-URL": "http://127.0.0.1:15000"}) if return_headers else out

    sample = SimpleNamespace(index=7, group_index=1)
    res = asyncio.run(insight.traced_post(args, sample, "http://127.0.0.1:30000/generate", {}, None, 32, fake_post))
    assert res["meta_info"]["id"] == "req-1"

    t0 = time.time() - 1.0
    insight.log_phase("update_weights", t0, t0 + 0.8, rank=0)
    mpu = SimpleNamespace(
        get_data_parallel_rank=lambda: 0,
        get_context_parallel_rank=lambda: 0,
        get_context_parallel_world_size=lambda: 1,
    )
    insight.log_advantages(args, step=0, rollout_data={"advantages": [[0.5, -0.5]], "sample_indices": [7]}, mpu=mpu)
    insight.finish_insight(args)

    reg = RunRegistry(runs_dir=tmp_path)
    cat = reg.resolve("slim-hook-e2e")
    m = timeline_for(cat).manifest()
    assert m["attribution"]["requests"] == 1
    assert m["attribution"]["attributed"] == 1
    ev_types = [e["event_type"] for e in query_fleet(cat)["events"]]
    assert ev_types.count("engine_started") == 2
    assert "weight_sync" in ev_types
