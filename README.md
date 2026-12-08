# Venus

[中文版](./README_zh.md)

**Venus** is a post-training and agentic RL framework built on [THUDM/slime](https://github.com/THUDM/slime), providing multimodal agent capture and CLI harness support, deployment-oriented QAT/QAD, modular On-Policy Distillation, declarative YAML workflows, and end-to-end RL observability via [**`venus-insight`**](https://github.com/Nanbeige/venus-insight).

## Highlights

- **Multimodal Agent Recording & Harness Support (`venus.agent`, `venus.harness`, `venus.harnesses`, `venus.sandbox`)**: Captures agent trajectories through a unified protocol proxy without tying training to any single agent framework, enabling multiple external harnesses and multimodal multi-turn tasks to run and record within the same training job. The same pipeline serves online RL rollouts, offline trajectory collection, and SFT data generation, so onboarding new coding, GUI, or multimodal agents only requires a thin adapter and sandbox configuration.
- **Deployment-Oriented QAT & QAD (`venus.qat`)**: Supports online ModelOpt NVFP4/FP8 QAT with SGLang QDQ weight sync, Dense INT4 fake-QAT (`--qat-format int4`), `--response-only-logits` activation memory reduction, zero-copy `quantizers_disabled` reference/teacher evaluation, and offline QAD training.
- **Modular On-Policy Distillation (`venus.opd`)**: Decouples `OPDStrategy` and `SignalSource` to support 6 objectives (`vanilla`, `gopd`/`exopd`, `power`, `uni`, `tropd`, `many_faces`) across `online_teacher`, `offline_cache`, `rubric` (ROPD), `self_pi`, and `outcome` signals, making it easy to combine distillation objectives and supervision sources for different tasks and datasets.
- **RL Training Observability ([`venus-insight`](https://github.com/Nanbeige/venus-insight))**: Plugs in natively via `--use-insight` with a lightweight local Zstd Parquet + DuckDB + FastAPI workbench that brings training metrics, GRPO groups and multi-turn conversations, train-inference numerical parity, and large-scale GPU/engine timelines into one open dataset without requiring a heavy monitoring cluster. Native cross-run SQL queries support both direct debugging and future automated diagnostics or agent-assisted attribution.
- **Declarative YAML Configuration (`venus.config`)**: Splits each post-training run into independent task, harness, model, runtime, algorithm, and deployment sections instead of sprawling shell scripts. Validates configs locally before allocating GPUs and compiles reproducible `train.py` commands, so switching models, algorithms, or sandboxes only touches a single block and scales cleanly to experiment templates, batch ablations, and cluster scheduling.
- **Cleanly Decoupled Package Structure**: Keeps upstream `slime/` modifications limited to minimal opt-in hooks while encapsulating extensions in `venus/` and separating config, trajectory, sandbox, and harness tooling from the GPU/PyTorch training runtime. This makes it straightforward to track upstream `THUDM/slime` updates, enable modules independently, and develop, test, and iterate on agents and configs in parallel without holding GPU nodes.

## Installation

### 1. From Source (CPU / Config / Agent Harness Tools)

```bash
pip install -e . --no-deps
pip install -e ".[dev]"
pip install -e /path/to/venus-insight
```

### 2. Full GPU Training Container (Megatron + SGLang 0.5.21 + CUDA 13)

Build from [`docker/Dockerfile`](docker/Dockerfile), which applies both upstream SGLang patches and the Venus observability patch (`docker/patch/venus/sglang-venus-observability.patch`) and builds `fake_int4_quant_cuda` for multi-architecture support (`TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;10.0;10.3"`):

```bash
docker build -f docker/Dockerfile -t venus:v0.5.21-cu130 .
```

## Quickstart

### Validate & Compile a YAML Config

```bash
# Local subprocess sandbox + Codex harness + Venus Insight
python3 -m venus.config validate examples/venus_local_sandbox.yaml

# E2B cloud sandbox + Claude Code harness
python3 -m venus.config validate examples/venus_e2b_claude_code.yaml

# Modular On-Policy Distillation (G-OPD / ExOPD)
python3 -m venus.config validate examples/venus_opd_grpo.yaml

# ModelOpt FP8 QAT with SGLang QDQ weight sync
python3 -m venus.config validate examples/venus_qat_fp8.yaml

# Optional TCloud sandbox with offline network policy
python3 -m venus.config validate examples/venus_tcloud_offline.yaml

# Start a config
python3 -m venus.config run /path/to/config.yaml
```

## OPD References

Full paper titles, authors, arXiv links, Apache-2.0 prompt attribution (`ROPD_official`), and BibTeX entries for all algorithms in `venus.opd` (GKD/Vanilla OPD, G-OPD/ExOPD, Lightning OPD, Uni-OPD, ROPD, Many Faces of OPD, TrOPD, and PowerOPD) are maintained in [`venus/opd/README.md`](venus/opd/README.md).

## Upstream Documentation & Attribution

Venus builds directly on **THUDM/slime**. For core Megatron/SGLang arguments, multi-node cluster launch recipes, PD disaggregation, delta weight sync, and model configs (`scripts/models/`), see the bundled upstream documentation in [`docs/`](docs/) and the [slime documentation](https://thudm.github.io/slime/).

See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for licensing and attribution details (Apache License 2.0).
