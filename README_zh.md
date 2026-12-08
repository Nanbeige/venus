# Venus

[English](./README.md)

**Venus** 是一套基于 [THUDM/slime](https://github.com/THUDM/slime) 构建的后训练与 Agent RL 框架，提供多模态 Agent 捕获与 CLI Harness 支持、低精度量化部署的 QAT/QAD、模块化 On-Policy Distillation、声明式 YAML 工作流，以及配套 RL 全流程可观测性方案 [**`venus-insight`**](https://github.com/Nanbeige/venus-insight)。

## 核心亮点

- **多模态 Agent 录制与 Harness 支持（`venus.agent` / `harness` / `harnesses` / `sandbox`）**：通过统一协议 Proxy 捕获 Agent 轨迹，不绑定特定 Agent 框架，支持在一次训练中同时启动不同外部 Harness 记录并处理轨迹，覆盖多模态与多轮任务。同一套链路既可直接用于在线 RL 采样，也可保存高质量轨迹并导出为 SFT 数据；后续接入新的编程、GUI 或多模态 Agent，只需补充轻量适配与沙箱配置即可运行。
- **面向低比特部署的 QAT / QAD 训练（`venus.qat`）**：支持 ModelOpt NVFP4/FP8 在线 QAT 与 SGLang QDQ 权重同步、Dense INT4 伪量化训练（`--qat-format int4`）、`--response-only-logits` 显存优化、零额外显存副本的 `quantizers_disabled` 参考/教师评估，以及离线 QAD 训练等。
- **模块化 On-Policy Distillation（`venus.opd`）**：采用 `OPDStrategy` × `SignalSource` 解耦架构，统一支持 6 种目标（`vanilla`、`gopd`/`exopd`、`power`、`uni`、`tropd`、`many_faces`）与 `online_teacher`、`offline_cache`、`rubric`（ROPD）、`self_pi`、`outcome` 信号源，支持根据任务和数据要求灵活组合不同的 OPD 训练与信号方案。
- **RL 训练可观测性（[**`venus-insight`**](https://github.com/Nanbeige/venus-insight)）**：通过 `--use-insight` 原生接入基于 Zstd Parquet + DuckDB + FastAPI 的轻量本地可观测方案，将训练指标、GRPO 样本与多轮对话、训练-推理数值偏差以及大规模 GPU/引擎时间线统一记录在同一份开放数据中，无需部署重型监控集群即可排查掉点和慢节点；同时原生支持跨实验 SQL 查询，既方便直接查询分析，也便于接入自动化诊断与 Agent 辅助分析。
- **声明式 YAML 的配置方案（`venus.config`）**：将一次后训练实验拆分为任务、Harness、模型、运行环境、算法与部署几个独立部分描述，替代冗长易错的手动启动脚本。提交训练前可在本地完成配置校验并生成可复现的 `train.py` 启动命令，切换模型、算法或沙箱只需修改对应配置块，便于复用标准化实验模板、批量开展消融并对接集群调度。
- **清晰解耦的包结构**：对上游 `slime/` 仅保留最小可选接入点，将扩展能力独立放在 `venus/` 包中，并将配置、轨迹、沙箱与 Harness 工具链与 GPU/PyTorch 训练运行时分离。既能持续跟进 `THUDM/slime` 上游更新、按需单独启用各能力模块，也让日常开发、单测与环境联调摆脱对训练卡的强依赖，便于并行迭代与持续扩展。

## 安装与构建

### 1. 本地源码安装（CPU 校验 / 配置编译 / Agent Harness）

```bash
pip install -e . --no-deps
pip install -e ".[dev]"
pip install -e /path/to/venus-insight
```

### 2. GPU 训练镜像（Megatron + SGLang 0.5.21 + CUDA 13）

使用 [`docker/Dockerfile`](docker/Dockerfile) 构建，默认打入上游及 Venus SGLang 可观测性补丁（`docker/patch/venus/sglang-venus-observability.patch`），并以 `TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;10.0;10.3"` 编译 `fake_int4_quant_cuda` 以同时兼容 Ampere/Ada/Hopper/Blackwell：

```bash
docker build -f docker/Dockerfile -t venus:v0.5.21-cu130 .
```

## 快速开始

### 校验与启动 YAML 配置

```bash
# 本地子进程沙箱 + Codex Harness + Venus Insight
python3 -m venus.config validate examples/venus_local_sandbox.yaml

# E2B 云沙箱 + Claude Code Harness
python3 -m venus.config validate examples/venus_e2b_claude_code.yaml

# 模块化 On-Policy Distillation（G-OPD / ExOPD）
python3 -m venus.config validate examples/venus_opd_grpo.yaml

# ModelOpt FP8 QAT + SGLang QDQ 权重同步
python3 -m venus.config validate examples/venus_qat_fp8.yaml

# 可选 TCloud 沙箱 + 离线网络策略
python3 -m venus.config validate examples/venus_tcloud_offline.yaml

# 启动配置
python3 -m venus.config run /path/to/config.yaml
```

## 关于 OPD 算法实现

`venus.opd` 所实现的全部 On-Policy Distillation 算法（GKD/Vanilla OPD、G-OPD/ExOPD、Lightning OPD、Uni-OPD、ROPD、Many Faces of OPD、TrOPD、PowerOPD）的完整论文标题、作者、arXiv 链接、`ROPD_official`（Apache-2.0）提示词改编说明与 BibTeX 见 [`venus/opd/README.md`](venus/opd/README.md)。

## 致谢与许可

Venus 基于 **THUDM/slime** 构建，完整上游文档见 [`docs/`](docs/) 与 [slime 文档](https://thudm.github.io/slime/)。本项目遵循 Apache License 2.0，详见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。
