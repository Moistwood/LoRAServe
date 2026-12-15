# LoRAServe

单卡多租户 LoRA 推理服务平台（WIP）。目标是在一张 8GB 显存 / 24GB 内存的笔记本上，实现支持分页 KV Cache、连续批处理、多 LoRA 异构批处理和 OpenAI 兼容接口的推理服务。

> 详细设计见 [docs/design.md](docs/design.md)。

## 当前状态

- [x] 仓库骨架与设计文档
- [x] `BlockManager`：分页 KV 块分配、引用计数、`fork` 共享（纯 Python，带单元测试）
- [x] SGMV token 分组辅助函数（后续 Triton kernel 使用）
- [x] M0 基线脚本 `benchmarks/baseline.py`
- [x] M0 在 4060 上跑通 `Qwen2.5-0.5B-Instruct`，记录基线数据（见 [docs/results.md](docs/results.md)）
- [x] M1 朴素推理引擎 + 分页 KV Cache + HF 一致性测试（`benchmarks/parity_check.py` 用于真实模型验收）
- [x] M2 连续批处理 + 分块 Prefill + 调度循环（见 [docs/results.md](docs/results.md)）
- [x] M3 适配器池 + Triton SGMV kernel + 引擎端到端多 LoRA 路由（见 [docs/results.md](docs/results.md)）
- [ ] M4 平台控制面：FastAPI + Postgres + Redis、租户/API Key/scope 鉴权、限流、配额与用量、OpenAI 兼容 API + SSE + 取消
- [ ] M5 训练平台：数据集上传、训练任务队列/worker/重试/取消、QLoRA、评测门禁、adapter 版本
- [ ] M6 稳定性与运维：故障注入、压测、配额对账重建、管理 CLI（可选简单管理页）

详细数据模型、接口清单与 12 周排期见 [docs/design.md](docs/design.md) 第 4、6 节。

## 环境

- 目标硬件：RTX 4060 Laptop（8GB VRAM）+ 24GB RAM
- 建议系统：WSL2 Ubuntu 或原生 Linux（不要在原生 Windows 上做 CUDA 开发）
- 纯 Python 单元测试不需要 GPU 或 torch

### 安装

```bash
cd /mnt/d/loraserve          # WSL 中
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[gpu,serve,dev]"
```

### Windows 原生环境（当前已配置）

本机已创建 `D:\loraserve\.venv`（Python 3.12），并安装：

- `torch 2.6.0+cu124`（CUDA 可用，RTX 4060 Laptop）
- `transformers 5.27.1`、`accelerate`、`safetensors`、`numpy`

在 Windows 下可以用该虚拟环境直接跑 CPU/GPU 基线与测试：

```bash
cd /d/loraserve
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe benchmarks/baseline.py --model Qwen/Qwen2.5-0.5B-Instruct --max-new-tokens 128 --repeats 3
```

注意：Triton kernel 需在 WSL2/Linux 下开发，Windows 原生环境不安装 Triton；M4 的 Postgres/Redis 也计划在 WSL2 内用 docker compose 启动（详见 [docs/design.md](docs/design.md) 4.5 节）。

### WSL2 环境（当前已配置）

WSL2 Ubuntu 中用 uv 安装了 Python 3.12 虚拟环境 `~/.venvs/loraserve`（torch 2.6.0、triton 3.2.0、transformers 5.27.1、accelerate、safetensors），无需系统 pip/sudo。仓库在 WSL 中位于 `/mnt/d/loraserve`，模型缓存位于 `/mnt/d/models/Qwen2.5-0.5B-Instruct`：

```bash
wsl.exe -d Ubuntu -e bash -lc 'cd /mnt/d/loraserve && export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && "$HOME/.venvs/loraserve/bin/python" -m unittest discover -s tests -q'
```

如果只跑纯 Python 测试（例如当前 Windows 环境），不需要安装任何第三方依赖：

```bash
python -m unittest discover -s tests -v
```

### M0 基线

```bash
# 在 WSL2 的虚拟环境中
python benchmarks/baseline.py --model Qwen/Qwen2.5-0.5B-Instruct --max-new-tokens 128 --repeats 3
```

脚本会输出每次运行的首 token 延迟（TTFT）、总耗时、生成 token/s 和峰值显存占用。

### M1 验收

```bash
# 纯 Python 单元测试（含 tiny 模型 greedy 一致性）
PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m unittest discover -s tests -v

# 真实模型逐 token 对比 HF generate（本机 GPU）
.venv/Scripts/python.exe benchmarks/parity_check.py \
  --model Qwen/Qwen2.5-0.5B-Instruct --max-new-tokens 16
```

### M2 验收

```bash
# 纯 Python 单元测试（共 68 项，含 tiny 模型批量 greedy 一致性）
PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m unittest discover -s tests -v

# 串行 vs 连续批处理吞吐压测（本机模型目录为 D:/models/Qwen2.5-0.5B-Instruct）
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/Scripts/python.exe benchmarks/throughput.py \
  --model D:/models/Qwen2.5-0.5B-Instruct --num-requests 16 --max-new-tokens 32
```

脚本会分别以串行和连续批处理方式各跑 16 条请求、每条最多生成 32 个 token，打印 wall time、输出吞吐、median TTFT 与请求延迟；连续批处理输出吞吐更高时打印 `RESULT: PASS`。模型也可以传 Hugging Face repo id（需能访问模型仓库）。

### M3 验收

```bash
# 在 WSL2 中运行（Triton kernel 需要 Linux + CUDA）
cd /mnt/d/loraserve
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$HOME/.venvs/loraserve/bin/python" -m unittest discover -s tests -q

# 多 LoRA parity + 吞吐（默认生成两个合成 rank=8 adapter；也可用 --adapter-a/--adapter-b 传真实 PEFT 目录）
"$HOME/.venvs/loraserve/bin/python" benchmarks/lora_check.py \
  --model /mnt/d/models/Qwen2.5-0.5B-Instruct --backend triton
# 只对齐 PyTorch 参考路径：--backend reference --skip-throughput
```

## 目录结构

```
loraserve/
├─ engine/
│  ├─ config.py              # EngineConfig
│  ├─ types.py               # Request / Sequence / SamplingParams / StepOutput
│  ├─ sampling.py            # greedy / temperature / top-p 采样（M2）
│  ├─ engine.py              # 连续批处理引擎入口（调度 → 批量前向 → 采样 → 回收）
│  ├─ cache/
│  │  ├─ block_manager.py    # 分页 KV 块管理（已实现）
│  │  ├─ paged_kv_cache.py   # 单序列 HF Cache 适配（M1 一致性参照）
│  │  ├─ batched_kv_cache.py # 多序列批量 HF Cache 适配（M2）
│  │  └─ adapter_pool.py     # 适配器内存池（M3 实现）
│  ├─ kernels/
│  │  ├─ paged_attention.py  # Triton decode kernel（M3）
│  │  └─ sgmv.py             # 多 LoRA 分段矩阵乘（Triton kernel，M3）
│  ├─ model/
│  │  ├─ lora.py             # LoRA 加载、MultiLoRALinear 包装与参考路径（M3）
│  │  └─ runner.py           # 模型加载 / 批量 forward（M2）
│  ├─ scheduler/
│  │  └─ scheduler.py        # 调度循环：chunked prefill / 抢占 / 优先队列（M2）
│  └─ server/
│     ├─ api.py              # FastAPI + SSE（M4）
│     ├─ quota.py            # 多租户 token 配额（M4）
│     └─ worker.py           # 引擎线程与异步队列桥接（M4）
├─ training/
│  └─ train_lora.py          # QLoRA 训练入口（M5）
├─ tests/
├─ benchmarks/
│  ├─ baseline.py            # M0 HF 基线
│  ├─ parity_check.py        # M1 真实模型 greedy 一致性验收
│  ├─ throughput.py          # M2 串行 vs 连续批处理吞吐验收
│  └─ lora_check.py          # M3 多 LoRA parity + 吞吐验收
└─ docs/
   ├─ design.md
   └─ results.md             # 里程碑实验与验收记录
```

## 开发约定

1. 正确性对照测试先于性能优化：任何引擎改动都必须通过 greedy 输出一致性测试。
2. 每个里程碑保留可复跑的数字，模型、序列长度、并发数、对比基线写清楚。
3. 4060 上笔记本 GPU 频率会波动：压测时插电、固定性能模式，可考虑 `nvidia-smi -lgc` 锁频；先 warmup，多轮取中位数和 P99。
