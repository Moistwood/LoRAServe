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
- [x] M4 平台控制面：M4A 完成 FastAPI 控制面、租户/API Key/scope 鉴权、配额表 CRUD 与审计、adapter 注册/上下线与 `/v1/models`、非流式 `/v1/chat/completions`（接入引擎 worker）；M4B 完成 SSE 流式与取消/慢客户端策略、Redis Lua 限流/配额/结算、usage 流水、幂等、`/v1/usage`、`/metrics`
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

注意：Triton kernel 需在 WSL2/Linux 下开发，Windows 原生环境不安装 Triton；M4 的 Postgres/Redis 用 WSL2 内的 docker compose 启动（详见 [docs/design.md](docs/design.md) 4.5 节）。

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

### M4A 验收（平台控制面 + 非流式推理）

```bash
# 1) 启动 Postgres/Redis（WSL2 Docker；Windows 宿主通过 localhost:5432 / 6379 访问）
wsl.exe -d Ubuntu -e bash -lc 'cd /mnt/d/loraserve && docker compose up -d'

# 2) 数据库迁移 + 创建首个管理员租户与 API Key（明文 Key 只打印一次，注意保存）
./.venv/Scripts/python.exe -m engine.server.migrate
./.venv/Scripts/python.exe -m engine.server.bootstrap --tenant-name admin

# 3) 后端测试（使用独立数据库 loraserve_test，每个用例清空表，不碰开发数据）
./.venv/Scripts/python.exe -m pytest tests/server -q

# 4) 启动服务（单进程：引擎在专属线程内运行；真实模型需本机 GPU/CUDA）
./.venv/Scripts/python.exe -m engine.server
```

已实现接口：

- 推理：`POST /v1/chat/completions`（非流式与 `stream=true` SSE；`model` 为 `base` 或本租户 `ACTIVE` adapter 名称；支持 `temperature/top_p/max_tokens/max_completion_tokens/stop/seed`、`stream_options.include_usage`、`client_request_id` 幂等；客户端断开或慢客户端会取消请求并按实际用量结算）、`GET /v1/models`、`GET /v1/usage`
- 租户控制面：`POST/GET /v1/adapters`、`GET /v1/adapters/{id}`、`GET /v1/adapters/{id}/evaluations`（M4A 返回空列表）、`POST /v1/adapters/{id}/activate`、`POST /v1/adapters/{id}/deactivate`
- 管理（admin）：`POST/GET /admin/tenants`、`GET/PATCH /admin/tenants/{id}`、`PATCH /admin/tenants/{id}/quotas`、`POST /admin/tenants/{id}/keys`、`DELETE /admin/keys/{id}`、`GET /admin/usage`、`GET /admin/audit`
- 运维：`GET /healthz`、`GET /readyz`（DB + Redis + 引擎线程就绪）、`GET /metrics`（Prometheus 文本格式）

配置通过 `LORASERVE_*` 环境变量或 `.env` 覆盖（见 `engine/server/config.py`，默认值适配本地 docker compose）。

### M4B 验收（SSE 流式、配额限流、用量与可观测性）

```bash
# 1) 启动 Postgres/Redis（WSL2 Docker；Windows 宿主通过 localhost:5432 / 6379 访问）
wsl.exe -d Ubuntu -e bash -lc 'cd /mnt/d/loraserve && docker compose up -d'

# 2) 迁移 + 创建首个管理员租户与 API Key（首次执行；明文 Key 只打印一次）
./.venv/Scripts/python.exe -m engine.server.migrate
./.venv/Scripts/python.exe -m engine.server.bootstrap --tenant-name admin

# 3) 后端测试（独立测试库 loraserve_test + Redis db 15，会清空测试库）与 lint
./.venv/Scripts/python.exe -m pytest tests/server -q
./.venv/Scripts/python.exe -m ruff check engine/server tests/server tests/test_worker.py

# 4) 启动服务（单进程：引擎在专属线程内运行；真实模型需本机 GPU/CUDA）
./.venv/Scripts/python.exe -m engine.server

# 5) 冒烟：流式对话（Key 来自 bootstrap / 创建 Key 的输出）
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $LORASERVE_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"base","messages":[{"role":"user","content":"你好"}],"stream":true,"max_tokens":32}'

# 6) 观测
curl http://127.0.0.1:8000/readyz
curl http://127.0.0.1:8000/metrics
```

## 目录结构

```
loraserve/
├─ docker-compose.yml        # 本地 Postgres 16 + Redis 7（M4）
├─ .env.example              # 环境变量模板（M4）
├─ migrations/
│  └─ 0001_init.sql          # 初始 9 张业务表（M4A）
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
│     ├─ api.py              # FastAPI 路由与 SSE（M4）
│     ├─ auth.py             # Bearer Key 鉴权与 scope（M4A）
│     ├─ chat.py             # chat template / 采样参数转换（M4A）
│     ├─ config.py           # ServerSettings（LORASERVE_* 环境变量）
│     ├─ db.py               # Postgres 异步访问层（M4A）
│     ├─ errors.py           # 统一错误体与异常处理（M4A）
│     ├─ migrate.py          # SQL 迁移执行器（M4A）
│     ├─ schemas.py          # Pydantic 请求/响应模型（M4A）
│     ├─ security.py         # API Key 生成与哈希（M4A）
│     ├─ bootstrap.py        # 创建首个租户与 admin Key（M4A）
│     ├─ quota.py            # 多租户 token 配额、限流与幂等存储（Redis Lua，M4B）
│     ├─ metrics.py          # Prometheus 指标注册与渲染（M4B）
│     ├─ sse.py              # SSE 编码、StopSequenceFilter、token 编码缓存（M4B）
│     └─ worker.py           # 引擎线程桥接、SSE 流式与取消（M4A/M4B）
├─ training/
│  └─ train_lora.py          # QLoRA 训练入口（M5）
├─ tests/
│  ├─ server/                # 后端 API / DB / 配额 / SSE 测试（M4，需 Postgres + Redis）
│  └─ test_worker.py         # 真实 EngineWorker / Engine.cancel 测试（M4B）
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
