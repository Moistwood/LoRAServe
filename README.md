# LoRAServe

> 单卡多租户 LoRA 推理与微调平台：在 RTX 4060 Laptop 8GB 显存上自研分页 KV Cache、连续批处理与多 LoRA 异构批处理推理引擎，提供 OpenAI 兼容 API、QLoRA 训练—评测—上线闭环和多租户运营能力。

**核心结果（Qwen2.5-0.5B-Instruct / RTX 4060 Laptop 8GB）**

| 场景 | 结果 |
| --- | --- |
| 连续批处理（16 并发 × 32 token） | 串行 35.92 → 179.90 tok/s（**5.01×**），与 Hugging Face generate 逐 token 对齐 |
| 多 LoRA 混合批（base + 2 个 adapter） | 混合 117.80 tok/s，按 adapter 串行 78.64 tok/s（**1.50×**） |
| QLoRA 闭环（200 条工单数据，160 训练 / 40 留出） | 留出集 score 0.1409 → **0.9778**，训练约 33s，训练—评测—上线全流程约 71s |
| 自动化测试 | **215 passed, 7 skipped**（7 个为 GPU/Triton 用例，在 WSL2 单独跑通） |

**主要能力**

- **推理引擎**：块表式 Paged KV Cache + 引用计数共享、连续批处理 / chunked prefill / 抢占重算、adapter 槽位池 + Triton SGMV 多 LoRA 融合、Triton PagedAttention decode kernel。
- **平台后端**：FastAPI + PostgreSQL + Redis；API Key / Scope 鉴权与租户隔离；SSE 流式输出、stop 序列过滤、取消与慢客户端背压；请求幂等；Redis Lua 原子限流 / 配额预扣与结算；Prometheus 指标、`/readyz`。
- **训练平台**：数据集上传校验、训练任务队列（`FOR UPDATE SKIP LOCKED` 领取、租约、心跳、重试、取消时终止进程树）、QLoRA / LoRA 训练、评测门禁、adapter 免重启懒加载。
- **运维与演示**：运维 CLI、配额对账与 CAS 修复、只读运维面板 `/admin/ui`、演示客户端 `/client`（对话 / 数据集 / 训练 / 适配器 / 用量）、API 并发压测脚本。

> 文档：[设计文档](docs/design.md) · [实验结果](docs/results.md) · [面试结构化笔记](docs/interview-notes.md) · [面试背诵稿（精简版）](docs/recite-notes.md) · [全文背诵稿（完整版）](docs/recite-notes-full.md)

## 快速开始

仅跑纯 Python 单元测试（无需 GPU / Postgres / Redis）：

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
```

本地启动平台服务（Postgres + Redis 由 Docker Compose 提供，默认配置适配本地）：

```bash
cp .env.example .env
docker compose up -d postgres redis
pip install -e ".[serve,dev]"    # 真实 GPU 推理/训练另装 ".[gpu]" / ".[train]"
python -m engine.server.migrate
python -m engine.server.bootstrap --tenant-name admin   # 明文 API Key 只打印一次，请保存
python -m engine.server                                 # API 服务 + 引擎线程
# 打开演示客户端：http://127.0.0.1:8000/client
# 只读运维面板：  http://127.0.0.1:8000/admin/ui
```

> 详细环境配置、各里程碑验收命令与示例见下文；模型、数据分组、对比基线均写清楚，所有数字可在 [docs/results.md](docs/results.md) 中找到原始记录。

## 里程碑与实现状态

- [x] M0 基线脚本 `benchmarks/baseline.py`，在 4060 上跑通 `Qwen2.5-0.5B-Instruct` 并记录基线
- [x] M1 朴素推理引擎 + 分页 KV Cache + HF 一致性测试（`benchmarks/parity_check.py`）
- [x] M2 连续批处理 + 分块 Prefill + 调度循环
- [x] M3 适配器池 + Triton SGMV kernel + 引擎端到端多 LoRA 路由
- [x] M4 平台控制面：M4A FastAPI 控制面、租户 / API Key / scope 鉴权、配额 CRUD 与审计、adapter 注册 / 上下线、非流式对话；M4B SSE 流式与取消 / 慢客户端策略、Redis Lua 限流 / 配额 / 结算、usage 流水、幂等、`/v1/usage`、`/metrics`
- [x] M5 训练平台：数据集上传 / 校验 / 落盘、训练任务队列与 worker（`SKIP LOCKED`、租约回收、心跳、重试、取消耗子进程树）、QLoRA / LoRA 训练、评测与门禁、adapter 版本
- [x] M6 稳定性与运维：运维 CLI、配额对账与 CAS 修复、只读运维面板 `/admin/ui`、演示客户端 `/client`、API 并发压测脚本
- [x] 真实 GPU 端到端（WSL2 + RTX 4060 8GB）：真实 QLoRA 训练 + 评测门禁 + adapter 懒加载 + 非流式 / 流式推理全链路跑通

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

吞吐压测对同一请求集依次运行 base 批、A/B 混合批与按 adapter 串行批（先跑完所有 A，再跑完所有 B，同一 adapter 不混合批处理），并打印 `lora mixed vs serial` 与 `lora mixed vs base` 两个比值；`--json` 输出里对应 `lora_serial_per_adapter` 与 `lora_mixed_vs_serial_throughput_ratio`。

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
- 租户控制面：`POST/GET /v1/adapters`、`GET /v1/adapters/{id}`、`GET /v1/adapters/{id}/evaluations`（真实评测结果，M5）、`POST /v1/adapters/{id}/activate`、`POST /v1/adapters/{id}/deactivate`、`POST /v1/adapters/{id}/evaluate`（M5）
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

### M5 验收（训练控制面 + 数据集 + 评测门禁）

```bash
# 1) 迁移（新增 datasets / training_jobs / eval_runs 与 adapter 评测相关列，见 migrations/0002_training.sql）
./.venv/Scripts/python.exe -m engine.server.migrate

# 2) 后端测试（含 M5 19 项；独立测试库 loraserve_test，会清空测试库）与 lint
./.venv/Scripts/python.exe -m pytest tests/server -q
./.venv/Scripts/python.exe -m ruff check engine/server tests/server

# 3) 启动服务后，另起训练 worker（独立进程；单卡时注意与推理错峰）
./.venv/Scripts/python.exe -m engine.server.training_worker
# 只处理一个任务后退出（用于调试/脚本化）
./.venv/Scripts/python.exe -m engine.server.training_worker --once
```

已实现接口：

- 数据集：`POST /v1/datasets`（multipart：`name`、`format=sft|dpo|tool_call`、`file` 为 JSONL，单文件 ≤ `LORASERVE_MAX_DATASET_BYTES` 默认 50MB，按格式校验样本并计算 sha256）、`GET /v1/datasets`
- 训练任务：`POST /v1/fine_tuning/jobs`（`adapter_name`、`dataset_id`、`base_model` 可省略默认取服务模型、`hyperparams` 仅允许 rank/lora_alpha/lora_dropout/epochs/learning_rate/batch_size/max_seq_len/seed 并带范围校验、`client_token` 幂等：重复提交返回同一任务且 HTTP 200）、`GET /v1/fine_tuning/jobs`（可带 `status`、`limit`）、`GET /v1/fine_tuning/jobs/{id}`、`POST /v1/fine_tuning/jobs/{id}/cancel`
- 管理：`GET /admin/jobs`（可按 `tenant_id/status` 过滤）
- 评测与上线：训练成功后自动进入评测（`training/evaluate_lora.py`，阈值 `LORASERVE_EVAL_THRESHOLD` 默认 0.5）：通过则 adapter 置 `ACTIVE` 并可由 `/v1/chat/completions` 以 `adapter_name` 调用，不通过置 `REJECTED`；`GET /v1/adapters/{id}/evaluations` 返回真实 `eval_runs`；`POST /v1/adapters/{id}/activate` 拒绝未通过评测的版本；`POST /v1/adapters/{id}/evaluate` 可对指定数据集重跑评测
- 任务状态：`QUEUED → RUNNING → SUCCEEDED | FAILED | CANCELLED`；`FAILED` 在达到 `LORASERVE_MAX_TRAINING_ATTEMPTS`（默认 3）前可重试；worker 崩溃后超过 `LORASERVE_TRAINING_LEASE_SECONDS`（默认 30s）的 `RUNNING` 任务被回收并重试

说明：训练/评测在子进程中执行，Windows 原生事件循环（psycopg 需要 `SelectorEventLoop`）不支持 `asyncio` 子进程，因此 worker 用 `subprocess.Popen` + 线程轮询/终止（Windows 用 `taskkill /F /T`，POSIX 用进程组 kill），兼顾两个平台。真实 QLoRA 训练需要 torch(CUDA)+peft+bitsandbytes+datasets，本机 `.venv` 未安装 peft/bitsandbytes，离线验收用 fake 训练/评测脚本覆盖 worker 全链路（租约/重试/取消/门禁/异常）；真实 GPU 训练与完整端到端已在 WSL2 上跑通，见下一节。

### 真实 GPU 端到端验证（WSL2 + RTX 4060 8GB）

在 WSL2 Ubuntu 中用真实 `Qwen2.5-0.5B-Instruct` 跑通「上传数据集 → 提交训练任务 → QLoRA 训练 → 评测门禁 → adapter 上线 → 非流式/流式对话」全链路（推理 `LORA_BACKEND=reference`，离线运行 `HF_HUB_OFFLINE=1`）：

```bash
# WSL2 中；venv 需 torch(CUDA) + peft + bitsandbytes + datasets + prometheus-client + python-multipart
export LORASERVE_DATABASE_URL=postgresql://loraserve:loraserve@127.0.0.1:5432/loraserve_e2e
export LORASERVE_REDIS_URL=redis://127.0.0.1:6379/1
export LORASERVE_API_KEY_PEPPER=e2e-pepper
export LORASERVE_MODEL_NAME=/mnt/d/models/Qwen2.5-0.5B-Instruct
export LORASERVE_LORA_BACKEND=reference
export LORASERVE_ADAPTERS_DIR=/mnt/d/loraserve/e2e_data/adapters
export LORASERVE_DATASETS_DIR=/mnt/d/loraserve/e2e_data/datasets
export LORASERVE_TRAINING_RUNS_DIR=/mnt/d/loraserve/e2e_data/training_runs

# 0) 生成演示数据集（确定性；电商客服工单 JSON 三分类/优先级标注，银标数据）
python -m training.build_demo_dataset --output data/demo_support_sft.jsonl --size 200

# 1) 迁移 + 创建管理员租户与 API Key（明文只显示一次）
python -m engine.server.cli migrate
python -m engine.server.bootstrap --tenant-name e2e-admin --scopes admin,control,inference

# 2) 启动 API 服务（另开终端）
python -m engine.server

# 3) 上传数据集、提交训练、跑训练 worker（只处理一个任务）
export KEY=ls_xxx.xxx
curl -s -X POST http://127.0.0.1:8000/v1/datasets -H "Authorization: Bearer $KEY" \
  -F name=demo_support_sft -F format=sft -F file=@data/demo_support_sft.jsonl
curl -s -X POST http://127.0.0.1:8000/v1/fine_tuning/jobs -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' -d '{"adapter_name":"demo_support_qlora_e2e","dataset_id":"<上一步 id>","hyperparams":{"rank":8,"lora_alpha":16,"lora_dropout":0.05,"epochs":2,"learning_rate":0.0002,"batch_size":4,"max_seq_len":512,"seed":42}}'
python -m engine.server.training_worker --once

# 4) 轮询任务直到 SUCCEEDED，然后用 adapter_name 对话（流式加 "stream":true）
curl -s http://127.0.0.1:8000/v1/fine_tuning/jobs/<job_id> -H "Authorization: Bearer $KEY"
curl -s -X POST http://127.0.0.1:8000/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' -d '{"model":"demo_support_qlora_e2e","messages":[{"role":"user","content":"订单 123 的快递到哪了"}]}'
```

实测结果（2026-12-15，RTX 4060 Laptop 8GB，WSL2）：

- 200 条样本训练 80 步（160 训练 / 40 留出），`train_loss 0.2623`、`eval_loss 0.0279`、评测 `score 0.9725` 通过门禁，adapter 自动 `ACTIVE`；训练耗时约 46s。
- 新增修复：推理请求指定未加载的 adapter 时，API 通过 `Engine.ensure_adapter` / `EngineWorker.ensure_adapter` 懒加载（此前仅在服务启动时预加载 `ACTIVE` adapter，训练后上线的 adapter 会 404/不可用）；加载失败返回 503 `adapter_unavailable`，且不扣额度。
- 真实引擎实测：非流式 `model=demo_support_qlora_e2e`（adapter）与 `model=base` 均 200；流式 SSE 84 行、带 `include_usage`；任务响应中 `adapter_id == result_adapter_id`（训练完成时同时写入）。
- 详细数据与 parity 分析见 [docs/results.md](docs/results.md) 末节。

### M6 验收（运维 CLI、配额对账、只读面板与压测）

```bash
# 1) 后端测试与 lint（测试库 loraserve_test + Redis db 15，会清空测试库）
./.venv/Scripts/python.exe -m pytest tests/server -q
./.venv/Scripts/python.exe -m pytest tests/test_api_load.py -q
./.venv/Scripts/python.exe -m ruff check engine/server tests/server

# 2) 管理 CLI（不依赖 API 进程/GPU，读同一份 LORASERVE_* 环境变量；输出 JSON，错误 JSON 到 stderr 且 exit 2）
./.venv/Scripts/python.exe -m engine.server.cli ping
./.venv/Scripts/python.exe -m engine.server.cli tenants
./.venv/Scripts/python.exe -m engine.server.cli tenant-create --name acme --monthly-tokens 1000000 --rpm 60 --tpm 60000
./.venv/Scripts/python.exe -m engine.server.cli key-create --tenant-id <tenant-id> --scopes inference,control
./.venv/Scripts/python.exe -m engine.server.cli quota-set --tenant-id <tenant-id> --monthly-tokens 500000
./.venv/Scripts/python.exe -m engine.server.cli usage --tenant-id <tenant-id> --group-by tenant
./.venv/Scripts/python.exe -m engine.server.cli jobs --status RUNNING
./.venv/Scripts/python.exe -m engine.server.cli audit --limit 20
./.venv/Scripts/python.exe -m engine.server.cli key-revoke --key-id <key-id>

# 3) 配额对账（只审计；加 --fix 用 CAS 修复 Redis 月度计数）
./.venv/Scripts/python.exe -m engine.server.cli reconcile-quotas
./.venv/Scripts/python.exe -m engine.server.cli reconcile-quotas --fix

# 4) 启动服务后打开只读运维面板（浏览器输入 admin Key，key 只存 sessionStorage）
#    http://127.0.0.1:8000/admin/ui

# 5) 演示客户端（浏览器输入带 inference+control scope 的 Key，Key 只存 sessionStorage）
#    对话/流式生成、数据集上传、训练任务提交与取消、适配器评测/激活/停用、用量
#    http://127.0.0.1:8000/client

# 6) API 并发压测（默认流式；--no-stream 切换非流式；报告 JSON，可 --output 落盘）
./.venv/Scripts/python.exe benchmarks/api_load.py --base-url http://127.0.0.1:8000 \
  --api-key $LORASERVE_API_KEY --requests 64 --concurrency 8 --max-tokens 32
```

已实现内容：

- **运维 CLI**（`engine.server.cli`，`python -m engine.server.cli <command>`）：`tenants`、`tenant-create`、`keys`、`key-create`（明文只显示一次，stderr 提示）、`key-revoke`、`quota-set`、`usage`（`--from/--to/--group-by day|adapter|tenant`）、`jobs`（`--tenant-id/--status/--limit`）、`reconcile-quotas`（`--month YYYYMM`、`--fix`）、`audit`、`ping`、`migrate`。CLI 写操作记入 `audit_events`（`actor_key_id=NULL`，action 以 `cli.` 开头，可与 API 操作区分）。
- **配额对账**（`engine.server.reconcile`）：`expected = 当月 usage_records 合计 + 未结算 reservation 合计`，`drift = Redis 月度计数 - expected`；只审计不改数据，`--fix` 通过 Lua CAS（仅当 Redis 当前值仍等于快照值才写入）修复，避免覆盖并发的 reserve/settle；报告 `ok/checked/drifted/repaired/tenants[]`（含每租户 `db_tokens/outstanding_tokens/expected_tokens/redis_tokens/drift_tokens/fixed/consistent`）；`--fix` 且实际修复数 > 0 时写 `cli.quota.reconcile` 审计事件。
- **Redis 计数丢失的懒重建补强**（`engine.server.quota`）：月度计数不存在时重建值 = `usage_records` 合计 + 该租户当月未结算 reservation 合计（扫描 `ls:resv:*`），再 `SET NX` 后进入预扣，避免重建时抹掉在途请求的预扣。
- **只读运维面板**：`GET /admin/ui`（`engine/server/static/admin.html`，无需鉴权，`Cache-Control: no-store`）读取 `/readyz`、`/admin/tenants`、`/admin/usage`、`/admin/jobs`、`/admin/audit`；无任何写操作，DOM 用 `textContent` 渲染；admin Key 仅存 `sessionStorage`。
- **演示客户端**：`GET /client`（`engine/server/static/client.html`，无需鉴权、无外部依赖、`Cache-Control: no-store`）是单文件 SPA，按五个标签页直接调用平台 API：对话（`/v1/models` + `/v1/chat/completions`，SSE 增量渲染、停止按钮中止请求、显示 finish_reason/usage/耗时/request_id）、数据集（multipart 上传与列表）、训练任务（提交、进度、取消、活跃时 4s 轮询）、适配器（列表、评测、激活/停用）、用量（按天/按 adapter）；Key 只存 `sessionStorage`，所有 DOM 用 `textContent` 渲染，API Key 不写入 HTML 或 `localStorage`。对话/用量需要 inference scope，数据集/训练/适配器需要 control scope；真正训练需另起 `python -m engine.server.training_worker`。
- **API 压测脚本**（`benchmarks/api_load.py`）：并发驱动 `/v1/chat/completions`（默认 SSE 流式），报告完成/失败数、RPS、输出 token/s、TTFT（最近秩 p50/p95/p99）与端到端延迟分位数、错误分类（HTTP 状态或 SSE error 事件）；报告不含 API key；全部失败时退出码 1。

验收结果：`tests/server` **111 passed**（M5 的 98 项 + `test_m6.py` 12 项），`tests/test_api_load.py` **4 passed**，全量 `pytest` **215 passed, 7 skipped in 52.26s**（7 个 skip 为既有 GPU/Triton 用例）；改动文件的 `ruff check` 全部通过。未在本机对真实 GPU 推理服务跑压测数字，`benchmarks/api_load.py` 的网络与 SSE 解析逻辑用 `httpx.MockTransport` 覆盖；`/admin/ui` 与 `/client` 页面经路由测试（含演示客户端内嵌脚本的 `node --check` 语法检查）覆盖，但未做真实浏览器端到端。

## 目录结构

```
loraserve/
├─ docker-compose.yml        # 本地 Postgres 16 + Redis 7（M4）
├─ .env.example              # 环境变量模板（M4）
├─ migrations/
│  ├─ 0001_init.sql          # 初始 9 张业务表（M4A）
│  └─ 0002_training.sql      # 训练平台：datasets / training_jobs / eval_runs / adapter 评测列（M5）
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
│     ├─ metrics.py          # Prometheus 指标注册与渲染（M4B/M5）
│     ├─ sse.py              # SSE 编码、StopSequenceFilter、token 编码缓存（M4B）
│     ├─ worker.py           # 引擎线程桥接、SSE 流式与取消（M4A/M4B）
│     ├─ datasets.py         # 数据集 JSONL 校验、sha256 与落盘（M5）
│     ├─ training_worker.py  # 训练任务领取/租约回收/心跳/子进程训练与评测/门禁（M5）
│     ├─ cli.py              # 运维 CLI：租户/Key/配额/用量/任务/对账/审计/ping/migrate（M6）
│     ├─ reconcile.py        # Redis 月度计数 vs Postgres+reservation 对账与 CAS 修复（M6）
│     └─ static/
│        ├─ admin.html       # 只读运维面板（M6，/admin/ui）
│        └─ client.html      # 演示客户端（/client，单文件 SPA）
├─ training/
│  ├─ dataset.py             # JSONL 读取、格式探测与 sft/dpo/tool_call 样本解析（M5）
│  ├─ train_lora.py          # QLoRA/LoRA 训练入口（M5）
│  └─ evaluate_lora.py       # adapter 评测与打分（M5）
├─ tests/
│  ├─ server/                # 后端 API / DB / 配额 / SSE / 训练平台 / CLI / 对账测试（M4/M5/M6，需 Postgres + Redis）
│  ├─ test_worker.py         # 真实 EngineWorker / Engine.cancel 测试（M4B）
│  └─ test_api_load.py       # 压测脚本的 SSE 解析/统计/错误分类测试（M6，离线 MockTransport）
├─ benchmarks/
│  ├─ baseline.py            # M0 HF 基线
│  ├─ parity_check.py        # M1 真实模型 greedy 一致性验收
│  ├─ throughput.py          # M2 串行 vs 连续批处理吞吐验收
│  ├─ lora_check.py          # M3 多 LoRA parity + 吞吐验收
│  └─ api_load.py            # API 并发压测：TTFT/延迟分位数、吞吐、错误分类（M6）
└─ docs/
   ├─ design.md
   └─ results.md             # 里程碑实验与验收记录
```

## 开发约定

1. 正确性对照测试先于性能优化：任何引擎改动都必须通过 greedy 输出一致性测试。
2. 每个里程碑保留可复跑的数字，模型、序列长度、并发数、对比基线写清楚。
3. 4060 上笔记本 GPU 频率会波动：压测时插电、固定性能模式，可考虑 `nvidia-smi -lgc` 锁频；先 warmup，多轮取中位数和 P99。
-