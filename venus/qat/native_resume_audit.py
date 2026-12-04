"""Observe the actual native loader, without replacing its restoration semantics."""

import hashlib
import json
import os
import pickle
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


def digest(value):
    if isinstance(value, torch.Tensor):
        assert value.is_contiguous(), "Chunk audit requires contiguous tensor; no full copy fallback"
        flat = value.detach().view(-1)
        h = hashlib.sha256()
        n = max(1, 8388608 // value.element_size())
        for start in range(0, flat.numel(), n):
            cpu = flat[start : start + n].to("cpu")
            h.update(memoryview(cpu.view(torch.uint8).numpy()))
        return h.hexdigest()
    return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()


def persist(name, data):
    out = Path(os.environ["VENUS_RESUME_AUDIT_DIR"]) / (
        "rank_" + str(torch.distributed.get_rank() if torch.distributed.is_initialized() else 0)
    )
    out.mkdir(parents=True, exist_ok=True)
    p = out / (name + ".json")
    p.write_text(json.dumps(data, indent=2))
    from venus._insight import emit_runtime_event

    emit_runtime_event(
        "infra",
        "native_resume_" + name,
        "instant",
        outcome="verified",
        detail=json.dumps(
            {"file": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "iteration": data.get("iteration")},
            separators=(",", ":"),
        ),
    )


@contextmanager
def audit_loader(optimizer, *, mode="full_optimizer"):
    if mode not in ("full_optimizer", "weights_only_eval", "weights_only_initialization"):
        raise ValueError("Unknown native audit mode: " + str(mode))
    if mode == "full_optimizer" and optimizer is None:
        raise RuntimeError(
            "Full optimizer resume requires a real optimizer; weights-only evaluation must be explicitly declared"
        )
    if mode in ("weights_only_eval", "weights_only_initialization"):
        yield {
            "mode": mode,
            "started": time.time(),
            "optimizer_status": "not_applicable" if mode == "weights_only_eval" else "fresh_not_restored",
            "rng_status": "not_applicable" if mode == "weights_only_eval" else "fresh_seed_not_restored",
            "rng_setter_calls": [],
            "optimizer_load_calls": [],
        }
        return
    report = {"mode": mode, "started": time.time(), "rng_setter_calls": [], "optimizer_load_calls": []}
    patches = []

    def patch(obj, name, setter, getter, label):
        def wrapped(value, *args, **kwargs):
            result = setter(value, *args, **kwargs)
            actual = getter(*args, **kwargs) if label == "cuda" else getter()
            a = digest(value)
            b = digest(actual)
            assert a == b, (label, "RNG setter mismatch")
            report["rng_setter_calls"].append({"kind": label, "requested_sha256": a, "actual_sha256": b})
            return result

        patches.append((obj, name, setter))
        setattr(obj, name, wrapped)

    patch(random, "setstate", random.setstate, random.getstate, "python")
    patch(np.random, "set_state", np.random.set_state, np.random.get_state, "numpy")
    patch(torch, "set_rng_state", torch.set_rng_state, torch.get_rng_state, "torch_cpu")
    patch(torch.cuda, "set_rng_state", torch.cuda.set_rng_state, torch.cuda.get_rng_state, "cuda")
    original = optimizer.load_state_dict

    def load_state(state, *args, **kwargs):
        result = original(state, *args, **kwargs)
        report["optimizer_load_calls"].append({"top_keys": list(state), "completed": True})
        return result

    optimizer.load_state_dict = load_state
    try:
        yield report
    finally:
        optimizer.load_state_dict = original
        for obj, name, fn in reversed(patches):
            setattr(obj, name, fn)


def finish_audit(report, optimizer, iteration, model=None, scheduler=None, expect_rng=True):
    if report.get("mode") in ("weights_only_eval", "weights_only_initialization"):
        assert not report["optimizer_load_calls"]
        report.update(
            iteration=iteration,
            ended=time.time(),
            masters=[],
            master_elements=0,
            boundary="Explicit weights-only "
            + report["mode"]
            + ": no optimizer/RNG restored; not full training resume acceptance.",
        )
        persist("loader", report)
        return
    if optimizer is None:
        raise RuntimeError("Full optimizer resume audit cannot finish without an optimizer")
    opts = getattr(optimizer, "chained_optimizers", [optimizer])
    masters = []
    for i, opt in enumerate(opts):
        groups = getattr(opt, "shard_fp32_from_float16_groups", getattr(opt, "fp32_from_float16_groups", []))
        found = 0
        for j, group in enumerate(groups):
            for k, t in enumerate(group):
                if t is None:
                    continue
                assert t.dtype == torch.float32
                # Full SHA of each loaded FP32 master, not only a random sample.
                masters.append(
                    {
                        "optimizer": i,
                        "group": j,
                        "param": k,
                        "shape": list(t.shape),
                        "numel": t.numel(),
                        "dtype": str(t.dtype),
                        "sha256": digest(t),
                    }
                )
                found += 1
        if found:
            continue
        # TE FusedAdam master_weights: fp32 master = bf16 param bits (high) + int16 remainder (low), as in the checkpoint path.
        inner = getattr(opt, "optimizer", opt)
        for j, g in enumerate(inner.param_groups):
            for k, param in enumerate(g["params"]):
                r = inner.state.get(param, {}).get("master_param")
                if r is None:
                    continue
                t = (
                    ((param.detach().view(torch.int16).to(torch.int32) << 16) + r.to(torch.int32)).view(torch.float32)
                    if r.dtype == torch.int16
                    else r
                )
                assert t.dtype == torch.float32
                masters.append(
                    {
                        "optimizer": i,
                        "group": j,
                        "param": k,
                        "shape": list(t.shape),
                        "numel": t.numel(),
                        "dtype": str(t.dtype),
                        "source": "te_param_remainder" if r.dtype == torch.int16 else "te_master_param",
                        "sha256": digest(t.contiguous()),
                    }
                )
                del t
    if not masters:
        raise RuntimeError("No FP32 masters found in actual optimizer")
    if not report["optimizer_load_calls"]:
        raise RuntimeError("Native optimizer load not called")
    rng_kinds = {x["kind"] for x in report["rng_setter_calls"]}
    if expect_rng and rng_kinds != {"python", "numpy", "torch_cpu", "cuda"}:
        raise RuntimeError("Native RNG restore incomplete: " + str(sorted(rng_kinds)))
    report.update(
        full_optimizer_state=full_optimizer_state(optimizer),
        iteration=iteration,
        masters=masters,
        master_elements=sum(x["numel"] for x in masters),
        ended=time.time(),
        boundary="Actual loader callbacks and restored RNG getter equality, full live FP32-master hashes. This is not paired uninterrupted-run equivalence or SGLang sampler RNG restore.",
    )
    report.update(
        model_state=full_model_state(model),
        scheduler_state=scheduler.state_dict() if scheduler is not None else None,
        rng_state=full_rng_state(),
    )
    persist("loader", report)


def audit_dataset(source, path, iteration):
    # Read the actual serialized state and compare all ordinary cursor fields after real load.
    saved = torch.load(path, weights_only=False)
    state = source.state_dict()
    keys = ("sample_offset", "epoch_id", "sample_group_index", "sample_index")
    checks = {}
    for k in keys:
        if k in saved:
            assert state[k] == saved[k]
            checks[k] = {"saved": saved[k], "restored": state[k]}
    if not checks:
        # The production state uses versioned datasource payload nested under source.
        for key in saved:
            if isinstance(saved[key], dict):
                for k in keys:
                    if k in saved[key]:
                        assert state[key][k] == saved[key][k]
                        checks[key + "." + k] = {"saved": saved[key][k], "restored": state[key][k]}
    assert checks, "No real dataset cursor found"
    persist(
        "dataset",
        {
            "iteration": iteration,
            "path": str(path),
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "cursor_checks": checks,
            "top_keys": list(saved),
        },
    )


def full_optimizer_state(optimizer):
    started = time.time()
    items = []
    groups = []
    for oi, opt in enumerate(getattr(optimizer, "chained_optimizers", [optimizer])):
        inner = getattr(opt, "optimizer", opt)
        for gi, g in enumerate(inner.param_groups):
            values = {}
            for key, value in sorted(g.items()):
                if key == "params":
                    continue
                if isinstance(value, torch.Tensor):
                    values[key] = {
                        "tensor_sha256": digest(value),
                        "dtype": str(value.dtype),
                        "shape": list(value.shape),
                    }
                elif value is None or isinstance(value, (bool, int, float, str, list, tuple)):
                    values[key] = value
                else:
                    raise TypeError("Unreviewed optimizer group state: " + key + " " + str(type(value)))
            encoded = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
            groups.append(
                {
                    "optimizer": oi,
                    "group": gi,
                    "values": values,
                    "canonical_sha256": hashlib.sha256(encoded).hexdigest(),
                }
            )
            for pi, param in enumerate(g["params"]):
                items.append(
                    {
                        "key": f"{oi}/{gi}/{pi}/master",
                        "shape": list(param.shape),
                        "dtype": str(param.dtype),
                        "sha256": digest(param),
                        "bytes": param.numel() * param.element_size(),
                    }
                )
                for key, value in sorted(inner.state.get(param, {}).items()):
                    row = {"key": f"{oi}/{gi}/{pi}/{key}"}
                    if isinstance(value, torch.Tensor):
                        row.update(
                            shape=list(value.shape),
                            dtype=str(value.dtype),
                            sha256=digest(value),
                            bytes=value.numel() * value.element_size(),
                        )
                    else:
                        row.update(value=value, sha256=digest(value), bytes=0)
                    items.append(row)
    assert any(x["key"].endswith("/exp_avg") for x in items), "No real Adam exp_avg"
    assert any(x["key"].endswith("/exp_avg_sq") for x in items), "No real Adam exp_avg_sq"
    return {
        "items": items,
        "optimizer_groups": groups,
        "audit_seconds": time.time() - started,
        "hash_chunk_bytes": 8388608,
        "bytes_hashed": sum(x["bytes"] for x in items),
        "scope": "live optimizer masters and all Adam tensor/scalar states; audit cost separate from normal performance",
    }


def audit_writer(optimizer, iteration, model=None, scheduler=None):
    persist(
        "writer_" + str(iteration),
        {
            "iteration": iteration,
            "full_optimizer_state": full_optimizer_state(optimizer),
            "model_state": full_model_state(model),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "rng_state": full_rng_state(),
            "phase": "before synchronous DCP save; frozen optimizer no updates until save returns",
        },
    )


def full_model_state(model):
    if model is None:
        raise RuntimeError("Full native model audit requires actual model")
    items = []
    for chunk, module in enumerate(model if isinstance(model, (list, tuple)) else [model]):
        excluded_buffers = {
            ((prefix + ".") if prefix else "") + name
            for prefix, child in module.named_modules(remove_duplicate=False)
            for name in child._non_persistent_buffers_set
        }
        for kind, iterator in [
            ("parameter", module.named_parameters(remove_duplicate=False)),
            ("buffer", module.named_buffers(remove_duplicate=False)),
        ]:
            for name, value in iterator:
                if kind == "buffer" and name in excluded_buffers:
                    continue
                if not value.is_contiguous():
                    raise RuntimeError("Model audit refuses full contiguous-copy fallback: " + name)
                items.append(
                    {
                        "key": str(chunk) + "/" + kind + "/" + name,
                        "shape": list(value.shape),
                        "dtype": str(value.dtype),
                        "sha256": digest(value),
                        "bytes": value.numel() * value.element_size(),
                    }
                )
    if not items:
        raise RuntimeError("No actual model state in native audit")
    return {"items": items, "bytes_hashed": sum(x["bytes"] for x in items), "hash_chunk_bytes": 8388608}


def full_rng_state():
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    tracker = get_cuda_rng_tracker().get_states()
    if not tracker:
        raise RuntimeError("No actual CUDA RNG tracker state")
    return {
        "python": digest(random.getstate()),
        "numpy": digest(np.random.get_state()),
        "torch_cpu": digest(torch.get_rng_state()),
        "cuda": digest(torch.cuda.get_rng_state()),
        "cuda_tracker": {str(k): digest(v) for k, v in tracker.items()},
    }
