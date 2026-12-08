#!/usr/bin/env python3
"""GPU smoke suite (G0-G4) and live TCloud smoke (L1) for Venus."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import math
import numbers
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path(__file__).resolve().parent / "venus_ci_manifest.json"
CASES = (
    "env-packaging-smoke",
    "core-rl-smoke",
    "rl-lifecycle-smoke",
    "opd-gpu-smoke",
    "qat-qad-gpu-smoke",
    "tcloud-live-smoke",
)


def load_defaults() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("defaults", {})


def cfg_path(env_key: str, default_key: str) -> Path:
    defaults = load_defaults()
    return Path(os.environ.get(env_key, defaults[default_key]))


def clear_stale_recovery(path: Path) -> None:
    for name in (".slime-recovery", "training-recovery"):
        for journal in path.rglob(name):
            shutil.rmtree(journal, ignore_errors=True)


def finite_nonzero_scalar(value: object) -> bool:
    return isinstance(value, numbers.Real) and math.isfinite(float(value)) and float(value) != 0.0


def assert_grad_artifact(out: Path, *, require_checkpoint: bool = True) -> dict[str, Any]:
    import torch

    files = sorted(out.glob("grad_norm*.pt")) + sorted(out.glob("**/grad_norm*.pt"))
    if not files:
        raise AssertionError(f"missing grad_norm*.pt under {out}")
    values = torch.load(files[0], map_location="cpu", weights_only=False)
    tensors = list(values.values()) if isinstance(values, dict) else [values]
    ok = any(
        finite_nonzero_scalar(v)
        or (torch.is_tensor(v) and bool(torch.isfinite(v).all()) and float(v.abs().max()) > 0.0)
        for v in tensors
    )
    if not ok:
        raise AssertionError(f"grad artifact {files[0]} has no finite nonzero values")
    ckpt_files = [p for p in (out / "checkpoint").rglob("*") if p.is_file()] if (out / "checkpoint").exists() else []
    if require_checkpoint and not ckpt_files:
        raise AssertionError(f"expected checkpoint files under {out / 'checkpoint'}")
    return {"grad_artifact": str(files[0]), "checkpoint_files": len(ckpt_files)}


def _clear_proxies() -> None:
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        os.environ.pop(k, None)


def _kill_pg(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        proc.wait(timeout=10)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


def _ray_cleanup() -> None:
    subprocess.run(["ray", "stop", "--force"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _default_attention_backend() -> str:
    return os.environ.get("VENUS_ATTENTION_BACKEND", "").strip() or "flash"


def _assert_thd_attention_supported() -> None:
    try:
        import importlib.util

        import torch

        if not torch.cuda.is_available():
            return
        major, minor = torch.cuda.get_device_capability(0)
        if major < 9 and importlib.util.find_spec("flash_attn_2_cuda") is None:
            raise RuntimeError(
                f"GPU compute capability sm_{major}{minor} requires flash-attn 2.x (flash_attn_2_cuda) "
                "for packed-sequence (qkv_format='thd') Megatron training; this CUDA 13 container ships "
                "FA3/FA4 for Hopper/Blackwell (sm_90+) only. Run on sm_90+ (e.g., H100/H800/B200) or use "
                "an image with flash-attn 2.x installed."
            )
    except RuntimeError:
        raise
    except Exception:
        pass


def _base_grpo_args(
    model: Path,
    data: Path,
    out: Path,
    *,
    ref_load: Path | None = None,
    checkpoint: Path | None = None,
    attention_backend: str | None = None,
) -> list[str]:
    attn = attention_backend or _default_attention_backend()
    args = [
        f"--hf-checkpoint {model}",
        f"--ref-load {ref_load or model}",
        f"--prompt-data {data}",
        "--input-key question",
        "--label-key label",
        "--rm-type math",
        "--num-rollout 1",
        "--rollout-batch-size 2",
        "--n-samples-per-prompt 2",
        "--rollout-max-response-len 128",
        "--global-batch-size 4",
        "--advantage-estimator grpo",
        "--entropy-coef 0.01",
        "--optimizer adam",
        "--lr 1e-6",
        "--lr-decay-style constant",
        "--attention-dropout 0.0",
        "--hidden-dropout 0.0",
        "--accumulate-allreduce-grads-in-fp32",
        "--attention-softmax-in-fp32",
        f"--attention-backend {attn}",
        "--tensor-model-parallel-size 1",
        "--pipeline-model-parallel-size 1",
        "--context-parallel-size 1",
        "--expert-model-parallel-size 1",
        "--expert-tensor-parallel-size 1",
        "--use-dynamic-batch-size",
        "--max-tokens-per-gpu 4096",
        "--rollout-num-gpus-per-engine 1",
        "--sglang-mem-fraction-static 0.35",
        "--actor-num-nodes 1",
        "--actor-num-gpus-per-node 1",
        "--colocate",
        "--ci-test",
        "--ci-train-rollout-logprob-abs-diff-threshold 0.08",
        f"--ci-save-grad-norm {out / 'grad_norm.pt'}",
    ]
    if checkpoint is not None:
        args.extend([f"--save {checkpoint}", "--save-interval 1"])
    return args


def _git_info(repo_dir: Path) -> tuple[str, bool | None]:
    r_sha = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    )
    sha = r_sha.stdout.strip() if r_sha.returncode == 0 else "unknown"
    r_st = subprocess.run(["git", "-C", str(repo_dir), "status", "--porcelain"], capture_output=True, text=True)
    dirty = bool(r_st.stdout.strip()) if r_st.returncode == 0 else None
    return sha, dirty


def _venus_insight_git_info() -> tuple[str | None, bool | None]:
    try:
        import venus_insight
    except Exception:
        return None, None
    mod_file = getattr(venus_insight, "__file__", None)
    if not mod_file:
        return None, None
    pkg_dir = Path(mod_file).resolve().parent
    r_top = subprocess.run(["git", "-C", str(pkg_dir), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if r_top.returncode != 0 or not r_top.stdout.strip():
        return getattr(venus_insight, "__version__", None), None
    return _git_info(Path(r_top.stdout.strip()))


def _run_execute_train(
    train_args: str,
    *,
    num_gpus: int,
    model_type: str,
    before_ray_job_submit: Any = None,
    extra_env_vars: dict[str, str] | None = None,
) -> None:
    _assert_thd_attention_supported()
    import slime.utils.external_utils.command_utils as U

    cur_pp = os.environ.get("PYTHONPATH", "")
    full_pp = f"{REPO_ROOT}:{cur_pp}" if str(REPO_ROOT) not in cur_pp.split(":") else cur_pp
    env_vars = {
        "PYTHONPATH": full_pp,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "POLARS_MAX_THREADS": "4",
        **(extra_env_vars or {}),
    }
    try:
        U.execute_train(
            train_args=train_args,
            num_gpus_per_node=num_gpus,
            megatron_model_type=model_type,
            before_ray_job_submit=before_ray_job_submit,
            extra_env_vars=env_vars,
        )
    finally:
        _ray_cleanup()


def _wait_http(url: str, proc: subprocess.Popen[Any], timeout_s: int = 300) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"server did not become healthy at {url} within {timeout_s}s")


# Case G0: env-packaging-smoke
def run_g0(out: Path, *, dry_run: bool) -> dict[str, Any]:
    plan = {
        "checks": [
            "cuda_available",
            "imports(slime,venus,venus_insight,sglang,megatron,transformer_engine,ray)",
            "venus_sglang_patch_symbols",
            "int4_qat_cuda_kernel",
            "cpu_torch_contracts(C3,C4)",
        ]
    }
    if dry_run:
        return {"dry_run": True, **plan}

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in GPU container")

    versions: dict[str, str] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_count": str(torch.cuda.device_count()),
    }
    required_mods = [
        "slime",
        "venus",
        "venus.config",
        "venus.agent",
        "venus.sandbox",
        "venus.harness",
        "venus.opd",
        "venus.qat",
        "sglang",
        "megatron.core",
        "transformer_engine",
        "ray",
    ]
    for mod_name in required_mods:
        mod = importlib.import_module(mod_name)
        if hasattr(mod, "__version__"):
            versions[mod_name] = str(mod.__version__)

    optional_status: dict[str, bool] = {}
    for opt in ("venus_insight", "duckdb", "pyarrow", "polars", "modelopt", "fake_int4_quant_cuda"):
        try:
            importlib.import_module(opt)
            optional_status[opt] = True
        except Exception:
            optional_status[opt] = False

    # Verify Venus SGLang observability patch presence inside the loaded sglang package
    import megatron.core as megatron_core
    import sglang as sglang_pkg
    import sglang.srt.observability.req_time_stats as req_time_stats

    obs_src = inspect.getsource(req_time_stats)
    patch_checks = {
        "sglang_pkg_file": inspect.getfile(sglang_pkg),
        "megatron_pkg_file": inspect.getfile(megatron_core),
        "req_time_stats_file": inspect.getfile(req_time_stats),
        "has_venus_observability_patch": "get_first_token_latency_if_available" in obs_src,
    }
    if not patch_checks["has_venus_observability_patch"]:
        raise AssertionError(f"loaded sglang missing Venus observability patch: {patch_checks}")

    # Tiny CUDA smoke for dense INT4 fake-quant hook / fallback
    w = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    from venus.qat.dense_int4_qat import dense_fake_quantize

    def _ref_fq(t: torch.Tensor, _group_size: int) -> torch.Tensor:
        scale = t.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 7.0
        q = torch.clamp(torch.round(t / scale), -8, 7) * scale
        return t + (q - t).detach()

    y = dense_fake_quantize(w, 64, _ref_fq)
    y.float().sum().backward()
    assert w.grad is not None and bool(torch.isfinite(w.grad).all())

    # Run all cpu-torch contract suites (C3, C4) inside the real container
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    torch_results: dict[str, Any] = {}
    failures: list[str] = []
    print(
        "G0_DIAG:",
        json.dumps(
            {"versions": versions, "optional_modules": optional_status, "patch_checks": patch_checks},
            ensure_ascii=False,
        ),
    )
    for case in manifest["cases"]:
        if case["tier"] != "cpu-torch":
            continue
        cmd = [sys.executable, *case["command"][1:]]
        t0 = time.monotonic()
        r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=case["timeout_seconds"])
        combined = r.stdout + "\n" + r.stderr
        log_file = out / f"{case['name']}.log"
        log_file.write_text(combined, encoding="utf-8")
        tail = combined.splitlines()[-15:]
        torch_results[case["name"]] = {
            "returncode": r.returncode,
            "duration_sec": round(time.monotonic() - t0, 2),
            "log_file": str(log_file),
            "tail": tail,
        }
        print(f"G0_CONTRACT {case['name']} rc={r.returncode} ({torch_results[case['name']]['duration_sec']}s)")
        if r.returncode != 0:
            failures.append(f"{case['name']} (rc={r.returncode}): " + " | ".join(tail[-6:]))
    out_diag = {
        "versions": versions,
        "optional_modules": optional_status,
        "patch_checks": patch_checks,
        "cpu_torch_contracts": torch_results,
    }
    (out / "g0_diagnostics.json").write_text(
        json.dumps(out_diag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if failures:
        raise RuntimeError("cpu-torch contract failures: " + " ; ".join(failures))
    return out_diag


# Case G1: core-rl-smoke (Qwen3-0.6B + Insight, Qwen3.5-0.8B)
def run_g1(out: Path, *, dry_run: bool) -> dict[str, Any]:
    qwen3 = cfg_path("VENUS_QWEN3_MODEL", "qwen3_model")
    qwen35 = cfg_path("VENUS_QWEN35_MODEL", "qwen35_model")
    data = cfg_path("VENUS_GSM8K_DATA", "gsm8k_train")

    out_q3 = out / "qwen3-insight"
    out_q35 = out / "qwen35"
    insight_dir = out_q3 / "insight-run"

    q3_args = _base_grpo_args(qwen3, data, out_q3, checkpoint=out_q3 / "checkpoint")
    q3_args.extend(["--use-insight", f"--insight-dir {insight_dir}", "--insight-run-name qwen3-smoke"])

    q35_env = {"NVTE_FUSED_ATTN": "0"} if _default_attention_backend() == "flash" else None
    qwen35_td = Path(str(qwen35) + "_torch_dist")
    q35_args = _base_grpo_args(
        qwen35,
        data,
        out_q35,
        ref_load=qwen35_td if qwen35_td.is_dir() else qwen35,
        checkpoint=out_q35 / "checkpoint",
    )
    q35_args.extend(["--loss-mask-type qwen3_5", "--apply-chat-template"])

    if dry_run:
        return {
            "dry_run": True,
            "subcases": {
                "qwen3-insight": {"model": str(qwen3), "args": " ".join(q3_args)},
                "qwen35": {"model": str(qwen35), "args": " ".join(q35_args), "env": q35_env or {}},
            },
        }

    for p in (qwen3 / "config.json", qwen35 / "config.json", data):
        if not p.is_file():
            raise FileNotFoundError(f"missing required asset: {p}")

    out_q3.mkdir(parents=True, exist_ok=True)
    clear_stale_recovery(out_q3)
    _run_execute_train(" ".join(q3_args), num_gpus=1, model_type="qwen3-0.6B")
    ev_q3 = assert_grad_artifact(out_q3, require_checkpoint=True)
    parquet_files = sorted(str(p) for p in insight_dir.rglob("*.parquet")) if insight_dir.exists() else []
    ev_q3["insight_parquet_files"] = len(parquet_files)

    out_q35.mkdir(parents=True, exist_ok=True)
    clear_stale_recovery(out_q35)
    _run_execute_train(
        " ".join(q35_args),
        num_gpus=1,
        model_type="qwen3.5-0.8B",
        extra_env_vars=q35_env,
    )
    ev_q35 = assert_grad_artifact(out_q35, require_checkpoint=True)
    return {"qwen3-insight": ev_q3, "qwen35": ev_q35}


# Case G2: rl-lifecycle-smoke (decoupled, async, checkpoint-resume)
def run_g2(out: Path, *, dry_run: bool) -> dict[str, Any]:
    qwen3 = cfg_path("VENUS_QWEN3_MODEL", "qwen3_model")
    data = cfg_path("VENUS_GSM8K_DATA", "gsm8k_train")

    out_dec = out / "decoupled"
    out_async = out / "async"
    out_res = out / "checkpoint-resume"

    dec_args = _base_grpo_args(qwen3, data, out_dec, checkpoint=None)
    dec_args.remove("--colocate")
    dec_args.extend(["--rollout-num-gpus 1", "--update-weight-mode full"])

    async_args = _base_grpo_args(qwen3, data, out_async, checkpoint=None)
    async_args.remove("--colocate")
    async_args.extend(
        [
            "--rollout-num-gpus 1",
            "--rollout-data-transport straw",
            "--rollout-queue-online-gc",
            "--rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async",
            f"--rollout-data-dir {out_async / 'rollout-data'}",
        ]
    )

    res_save_args = _base_grpo_args(qwen3, data, out_res, checkpoint=out_res / "checkpoint")
    res_load_args = ["--num-rollout 2" if a == "--num-rollout 1" else a for a in res_save_args] + [
        f"--load {out_res / 'checkpoint'}",
        "--override-opt_param-scheduler",
    ]

    if dry_run:
        return {
            "dry_run": True,
            "subcases": {
                "decoupled": " ".join(dec_args),
                "async": " ".join(async_args),
                "checkpoint-resume-save": " ".join(res_save_args),
                "checkpoint-resume-load": " ".join(res_load_args),
            },
        }

    results: dict[str, Any] = {}
    for name, arg_list, gpus, req_ckpt in (
        ("decoupled", dec_args, 2, False),
        ("async", async_args, 2, False),
        ("checkpoint-resume", res_save_args, 1, True),
    ):
        sub_out = out / name
        sub_out.mkdir(parents=True, exist_ok=True)
        clear_stale_recovery(sub_out)
        _run_execute_train(" ".join(arg_list), num_gpus=gpus, model_type="qwen3-0.6B")
        results[name] = assert_grad_artifact(sub_out, require_checkpoint=req_ckpt)

    # Independent reload pass proving saved checkpoint is loadable
    _run_execute_train(" ".join(res_load_args), num_gpus=1, model_type="qwen3-0.6B")
    results["checkpoint-resume"]["reload_verified"] = True
    return results


# Case G3: opd-gpu-smoke (SGLang teacher + Venus OPD student)
def run_g3(out: Path, *, dry_run: bool) -> dict[str, Any]:
    model = cfg_path("VENUS_QWEN25_MODEL", "qwen25_model")
    data = cfg_path("VENUS_GSM8K_DATA", "gsm8k_train")
    port = int(os.environ.get("VENUS_OPD_TEACHER_PORT", "13141"))

    args = _base_grpo_args(model, data, out, checkpoint=None)
    args = [a for a in args if not a.startswith("--num-rollout")]
    args.extend(
        [
            "--num-rollout 2",
            "--use-opd",
            "--opd-type sglang",
            "--opd-objective vanilla",
            "--opd-strategy-path venus.opd.registry.create_strategy",
            "--opd-kl-coef 1.0",
            "--custom-rm-path slime.rollout.on_policy_distillation.reward_func",
            "--custom-reward-post-process-path slime.rollout.on_policy_distillation.post_process_rewards",
            f"--rm-url http://127.0.0.1:{port}/generate",
        ]
    )

    if dry_run:
        return {"dry_run": True, "model": str(model), "teacher_port": port, "args": " ".join(args)}

    out.mkdir(parents=True, exist_ok=True)
    clear_stale_recovery(out)
    visible = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",") if g.strip()]
    if len(visible) < 2:
        raise RuntimeError(f"opd-gpu-smoke requires >=2 GPUs, got CUDA_VISIBLE_DEVICES={visible}")
    train_gpu, teacher_gpu = visible[0], visible[1]

    teacher_proc: subprocess.Popen[Any] | None = None
    teacher_log = out / "teacher_sglang.log"
    orig_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        t_env = os.environ.copy()
        t_env["CUDA_VISIBLE_DEVICES"] = teacher_gpu
        with teacher_log.open("w", encoding="utf-8") as log_f:
            teacher_proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "sglang.launch_server",
                    "--model-path",
                    str(model),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--tp",
                    "1",
                    "--mem-fraction-static",
                    "0.45",
                    "--chunked-prefill-size",
                    "2048",
                ],
                env=t_env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        _wait_http(f"http://127.0.0.1:{port}/health_generate", teacher_proc, timeout_s=300)
        os.environ["CUDA_VISIBLE_DEVICES"] = train_gpu
        _run_execute_train(" ".join(args), num_gpus=1, model_type="qwen2.5-0.5B")
        return assert_grad_artifact(out, require_checkpoint=False)
    finally:
        if orig_cvd is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = orig_cvd
        _kill_pg(teacher_proc)


# Case G4: qat-qad-gpu-smoke (Dense INT4 QAT + optional ModelOpt FP8 QAT)
def run_g4(out: Path, *, dry_run: bool) -> dict[str, Any]:
    qwen3 = cfg_path("VENUS_QWEN3_MODEL", "qwen3_model")
    data = cfg_path("VENUS_GSM8K_DATA", "gsm8k_train")

    out_int4 = out / "dense-int4-qat"
    int4_args = _base_grpo_args(qwen3, data, out_int4, checkpoint=out_int4 / "checkpoint")
    int4_args.append("--no-gradient-accumulation-fusion")

    out_fp8 = out / "modelopt-fp8-qat"
    cal_jsonl = out_fp8 / "calib4.jsonl"
    fp8_args = [
        (
            "--ci-train-rollout-logprob-abs-diff-threshold 0.2"
            if a.startswith("--ci-train-rollout-logprob-abs-diff-threshold")
            else a
        )
        for a in _base_grpo_args(qwen3, data, out_fp8, checkpoint=out_fp8 / "checkpoint")
    ]
    fp8_args.extend(
        [
            "--qat-format fp8",
            f"--qat-calibration-data {cal_jsonl}",
            "--qat-calibration-samples 4",
            "--qat-ce-coef 1.0",
            "--qat-kl-coef 0.0",
            "--sglang-disable-cuda-graph",
            "--update-weight-mode full",
        ]
    )

    if dry_run:
        return {
            "dry_run": True,
            "dense_int4_qat": {"env": {"OPEN_TRAINING_INT4_FAKE_QAT_FLAG": "1"}, "args": " ".join(int4_args)},
            "modelopt_fp8_qat": {"args": " ".join(fp8_args)},
        }

    results: dict[str, Any] = {}
    out_int4.mkdir(parents=True, exist_ok=True)
    clear_stale_recovery(out_int4)
    _run_execute_train(
        " ".join(int4_args),
        num_gpus=1,
        model_type="qwen3-0.6B",
        extra_env_vars={"OPEN_TRAINING_INT4_FAKE_QAT_FLAG": "1"},
    )
    results["dense_int4_qat"] = assert_grad_artifact(out_int4, require_checkpoint=True)

    try:
        import modelopt  # noqa: F401

        has_modelopt = True
    except Exception:
        has_modelopt = False

    if has_modelopt:
        import pyarrow.parquet as pq

        out_fp8.mkdir(parents=True, exist_ok=True)
        clear_stale_recovery(out_fp8)
        tbl = pq.read_table(data).slice(0, 4).to_pylist()
        with cal_jsonl.open("w", encoding="utf-8") as fh:
            for row in tbl:
                q = str(row.get("question", "What is 2 + 2?"))
                a = str(row.get("answer", "4"))
                fh.write(
                    json.dumps({"question": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]})
                    + "\n"
                )
        _run_execute_train(" ".join(fp8_args), num_gpus=1, model_type="qwen3-0.6B")
        ev_fp8 = assert_grad_artifact(out_fp8, require_checkpoint=True)
        recipes = sorted(str(p) for p in (out_fp8 / "checkpoint" / "qat_recipe").glob("*.json"))
        ev_fp8["qat_recipes"] = recipes
        results["modelopt_fp8_qat"] = ev_fp8
    else:
        results["modelopt_fp8_qat"] = {"skipped": True, "reason": "nvidia-modelopt not installed in container"}

    return results


# Case L1: tcloud-live-smoke (live offline networkPolicy check)
def run_l1(out: Path, *, dry_run: bool) -> dict[str, Any]:
    if dry_run:
        return {
            "dry_run": True,
            "cluster": os.environ.get("VENUS_TCLOUD_CLUSTER", "cluster-a"),
            "policy": {"defaultAction": "block"},
        }
    raise RuntimeError("tcloud-live-smoke must be run explicitly with TCLOUD_SANDBOX_API_TOKEN configured")


RUNNERS = {
    "env-packaging-smoke": run_g0,
    "core-rl-smoke": run_g1,
    "rl-lifecycle-smoke": run_g2,
    "opd-gpu-smoke": run_g3,
    "qat-qad-gpu-smoke": run_g4,
    "tcloud-live-smoke": run_l1,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a single Venus critical-path GPU smoke case.")
    parser.add_argument("--case", required=True, choices=CASES)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    _clear_proxies()
    base_out = args.output_dir or Path(os.environ.get("VENUS_CI_OUTPUT", tempfile.gettempdir())) / "venus-ci"
    case_out = base_out / args.case
    case_out.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    status = "passed"
    error_msg: str | None = None
    payload: dict[str, Any] = {}
    try:
        payload = RUNNERS[args.case](case_out, dry_run=args.dry_run)
    except Exception as exc:
        status = "failed"
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        git_sha, git_dirty = _git_info(REPO_ROOT)
        vi_sha, vi_dirty = _venus_insight_git_info()
        receipt = {
            "case": args.case,
            "status": status,
            "dry_run": args.dry_run,
            "duration_sec": round(time.monotonic() - t0, 2),
            "git_sha": git_sha,
            "git_dirty": git_dirty,
            "venus_insight_sha": vi_sha,
            "venus_insight_dirty": vi_dirty,
            "image": os.environ.get("VENUS_CI_IMAGE", ""),
            "error": error_msg,
            "details": payload,
        }
        (case_out / "receipt.json").write_text(
            json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(receipt, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
