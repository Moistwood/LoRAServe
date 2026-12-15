# LoRAServe 设计文档

## 1. 目标与边界

**目标**：在单张消费级 GPU（RTX 4060 Laptop 8GB）+ 24GB 内存上，从零实现一个可用的多租户 LLM 推理服务：

- 分页 KV Cache、连续批处理、分块 Prefill；
- 多 LoRA 异构连续批处理（同一 batch 混跑不同适配器）；
- 适配器内存池（GPU slot + CPU 锁页内存 + LRU + 异步换入换出）；
- **平台控制面**：多租户、API Key/scope 鉴权、限流、实时配额与用量流水、模型与适配器注册、训练任务队列、评测门禁、审计与指标；
- OpenAI 兼容 API（SSE 流式、取消传播）；
- QLoRA 训练任务与适配器版本/评测门禁。

**MVP 非目标**：分布式多机、从零写训练框架、完整 Web 前端、NVMe 层、CUDA C++ 重写、按量支付的第三方支付渠道。这些作为 M6+ 或后续工作；控制面采用“单进程 FastAPI + 独立训练 worker + Postgres/Redis”，不拆微服务。

**核心取舍**：

| 决策 | 理由 |
|---|---|
| 引擎从零实现，不基于 vLLM | 可控、可讲清每一层；面试可深入问到调度与显存管理 |
| Python/PyTorch + Triton kernel | 当前只熟悉 Python 侧 CUDA，先用 Triton 写真实 kernel，后续可选 CUDA C++ 重写 |
| 基座 Qwen2.5-0.5B（开发）/ 1.5B（演示） | 0.5B 权重约 1GB，1.5B 权重约 3GB，8GB 显存足够做 batching / 缓存实验 |
| MVP 固定 LoRA rank（如 8 / 16） | 适配器池可按 slot 下标索引，避免可变 rank 的 kernel 复杂度；rank padding 后续再做 |
| 前缀缓存区分 `(prefix, adapter)` | 不同适配器下同一 token 前缀的 KV 不同，不能跨适配器共享 |

显存估算（Qwen2.5 架构，FP16 KV）：

| 模型 | 层数 | KV heads | head_dim | 每 token KV |
|---|---|---|---|---|
| Qwen2.5-0.5B | 24 | 2 | 64 | 约 12 KB |
| Qwen2.5-1.5B | 28 | 2 | 128 | 约 28 KB |

## 2. 总体架构

```
客户端 / SDK / 管理 CLI
   │  HTTP + SSE（OpenAI 兼容）
   ▼
FastAPI 接入层 ── 鉴权(API Key/scope) / 限流 / 配额预扣 / SSE / 取消 / 幂等
   │  request queue ▲ token stream
   │
   ├── 控制面存储
   │     ├─ Postgres：租户、API Key、配额、adapter、训练任务、评测、用量流水
   │     └─ Redis：实时配额/限流计数、取消事件、worker 唤醒
   │
   └── 训练 Worker（独立进程）
         └─ QLoRA 子进程 → 产物登记 adapter → 评测门禁 → 上线/拒绝
   ▼
Scheduler（引擎线程）
   ├─ BlockManager：分页 KV，block_table，ref_count
   ├─ AdapterPool：GPU slot / CPU pinned / LRU / 引用计数
   └─ 步进循环：decode → chunked prefill → 抢占
   ▼
Model Runner
   ├─ 基座线性层（cuBLAS）
   ├─ PagedAttention kernel（Triton）
   └─ SGMV kernel（Triton，按 adapter slot 分段的 LoRA 增量）
   │
   ▼
采样 → 逐 token 推回接入层 → SSE 客户端
```

请求生命周期：推理请求 `WAITING → RUNNING → FINISHED`（显存不足可 `PREEMPTED → WAITING`）；训练任务 `QUEUED → RUNNING → SUCCEEDED / FAILED / CANCELLED`；adapter 版本 `PENDING_EVAL → ACTIVE / REJECTED / INACTIVE`。

请求生命周期：`WAITING → RUNNING → FINISHED`；显存不足时可 `RUNNING → PREEMPTED → WAITING`（释放 KV，之后重新 Prefill）。

## 3. 核心数据结构

见 `engine/types.py`：

```python
Request:   request_id, tenant_id, adapter_id, prompt_ids, sampling_params,
           arrival_time, deadline, priority
Sequence:  request, token_ids, block_table, num_computed_tokens,
           status, generated_ids, finish_reason
```

`Sequence.block_table` 是逻辑块到物理块的映射：第 `i` 个 token 位于逻辑块 `i // block_size` 的第 `i % block_size` 个槽位；物理显存线性槽位为 `block_table[i // block_size] * block_size + i % block_size`。

### 3.1 BlockManager

已实现于 `engine/cache/block_manager.py`，只管理块编号与引用计数，不持有显存 tensor：

- `allocate()` / `allocate_blocks(n)`：分配物理块，失败抛 `OutOfMemoryError` 且不改变已有分配；
- `free(block_id)` / `free_blocks(ids)`：引用计数减一，归零才真正回收；
- `fork(block_id)` / `fork_blocks(ids)`：引用计数加一，用于前缀共享（COW 的基础）；
- `slot_for(block_id, offset)`：计算线性 KV 槽位；
- `num_blocks_for_tokens(num_tokens)`：向上取整。

不变量：

1. `ref_count == 0` 的块必须恰好出现在 free 队列中一次；
2. 对未分配块 `free` 或重复 `free` 立刻抛错，不静默；
3. `free_blocks` / `fork_blocks` 先整体校验再修改，失败时状态不变。

M1 的朴素引擎先在 CPU/GPU 上建立 KV 大 tensor（形状近似 `[num_layers, 2, num_blocks, block_size, num_kv_heads, head_dim]`），用 BlockManager 分配块号、写 KV、跑 Torch 参考 attention；M3 再替换为 Triton paged-attention kernel。

### 3.2 AdapterPool（M3）

每个 LoRA 适配器保存每层的 `A`、`B` 权重（Qwen2.5 通常挂在 q/k/v/o 与 MLP 的 gate/up/down 上）。状态机：

```
CPU ──load()──► LOADING ──done──► GPU_RESIDENT ──evict()──► EVICTING ──done──► CPU
                    │                 ▲                        │
                    └── 失败回滚 ─────┘                        └── 失败保留在 GPU
```

- GPU 侧按固定 rank 预分配 slot 池，kernel 通过 `seg_ids` / `slot_ids` 索引；
- CPU 副本用 `pin_memory=True`，用独立 CUDA stream 做 H2D/D2H，与计算 stream 用 event 同步；
- 每个执行中的 batch 对涉及的 adapter 做 `acquire/release`（引用计数），引用计数非零禁止卸载；
- 换入在调度步之间发起，下一批需要该 adapter 时若仍在 LOADING 则等待 event；
- LRU 淘汰顺序基于最后一次使用；M6 可加入 SLO/未来复用价值的策略。

### 3.3 调度循环（M2）

引擎线程每步执行：

1. 计算本步 `token_budget = max_num_batched_tokens`；
2. 遍历 running 序列，预留 1 个 token 的 decode 预算（每个序列 1 token）；如显存不足以追加新块则先抢占；
3. 按优先级/到达顺序从 waiting 取序列，分配 KV 块；prompt 按剩余预算切分（chunked prefill），未完成的停留在 running 状态，下一步继续 prefill；
4. 显存不足时抢占：优先选优先级最低、已生成 token 最少的序列，释放其 KV 块、移回 waiting，后续重新 prefill（M6 再评估 swap）；
5. 组批：把本步所有 token 展平，携带 `positions`、`block_tables`、`seq_lens`、`adapter_slot`；
6. 前向、采样、追加 token；若生成结束或达到 `max_tokens` 则释放块、释放 adapter 引用、结束；
7. 通过队列把新 token 交给接入层做 SSE 推送。

batch 中共享同一个 `adapter_slot` 的 token 会在 SGMV 前按 slot 分组。

### 3.4 SGMV kernel 设计（M3）

对 LoRA 挂载的线性层：基座输出 `base = X @ W^T` 由 cuBLAS 计算；LoRA 增量为

```
delta[t, o] = scale * (X[t, :] @ A[s]^T) @ B[s]^T
```

其中 `s = slot_of_token[t]`，`A[s]` 形状 `[r, in]`，`B[s]` 形状 `[out, r]`。

步骤：

1. `group_tokens_by_slot(slot_ids)` 将 token 按 slot 升序稳定分组，返回 `token_indices`、`seg_offsets`、`seg_ids`（已实现，见 `engine/kernels/sgmv.py`）；
2. Triton kernel 输入：排序后的 `x`（`[T, in]`）、`base_out`（`[T, out]`）、按 slot 索引的 `A_pool` / `B_pool`、`seg_offsets`、`seg_ids`、`scale`；
3. grid 覆盖 `(segment, out-tile)`；每个 program 读取该段 `A_s`/`B_s`，对段内 token 分块计算 `tmp = x @ A^T` 再乘 `B^T`，加到 `base_out` 对应位置；
4. MVP 固定 rank，用零填充处理不足 rank 的适配器；输出 dtype 与基座一致。

正确性判据：同一批混合多个 adapter 的 greedy 输出，与“逐个适配器单独调用 HF + PEFT”的输出完全一致。

## 4. 平台后端：租户、API 与训练控制面（M4/M5）

控制面是一等公民，不只是推理接口的包装。目标是形成一个传统后端闭环：
**租户/API Key → 鉴权限流 → 推理/训练请求 → 引擎或 worker → 用量/状态落库 → 查询与审计**。
实现上用单进程 FastAPI（模块化分层，不拆微服务）+ 独立训练 worker + Postgres + Redis。

### 4.1 组件与职责

| 组件 | 职责 |
|---|---|
| FastAPI 接入层 | 鉴权、scope 校验、限流、配额预扣/结算、请求校验、SSE 流式、取消传播、幂等、错误码规范 |
| 控制面模块（同进程） | 租户/API Key 管理、数据集上传、adapter 注册与上下线、训练任务提交/查询/取消、评测结果、用量与审计查询 |
| Postgres | 业务数据的权威存储：租户、Key、配额、数据集、adapter、训练任务、评测、用量流水、审计事件 |
| Redis | 实时配额计数、RPM/TPM 限流、取消事件、worker 唤醒；计数可丢失并从 DB 重建 |
| 训练 Worker（独立进程） | 用 DB 任务表领任务，子进程跑 QLoRA；心跳/租约、取消、重试、产物登记、调评测门禁 |
| 引擎线程 | 只处理 Sequence、调度、显存与 adapter 显存池；与接入层通过请求队列 + 每请求 token 通道解耦 |

训练与推理共享同一份 adapter 仓库：只有 `ACTIVE` 的 adapter 会出现在推理的 `model` 解析和 `GET /v1/models` 中。

### 4.2 数据模型（Postgres）

核心 9 张表；所有表带 `created_at`，状态列用枚举/CHECK 约束，关键状态迁移用“条件 UPDATE + 检查影响行数”的 CAS 写法。

| 表 | 关键字段 | 约束/索引 |
|---|---|---|
| `tenants` | `id uuid pk, name, status` | `name` 唯一；`status ∈ {active, suspended}` |
| `api_keys` | `id, tenant_id fk, key_hash, key_prefix, scopes text[], status, last_used_at` | `key_hash` 唯一；明文只在创建时返回一次，存 SHA-256；`scopes ⊆ {inference, control, admin}` |
| `tenant_quotas` | `tenant_id pk/fk, monthly_token_limit, rpm_limit, tpm_limit` | 每租户一行，默认值来自配置 |
| `datasets` | `id, tenant_id, name, path, num_samples, sha256, size_bytes` | `(tenant_id, name)` 唯一；JSONL 校验 + 大小上限 |
| `adapters` | `id, tenant_id, name, base_model, version, rank, artifact_path, status, created_at, updated_at` | `(tenant_id, name, version)` 唯一；`status ∈ {PENDING_EVAL, ACTIVE, INACTIVE, REJECTED}` |
| `training_jobs` | `id, tenant_id, base_model, adapter_name, dataset_id fk, hyperparams jsonb, status, attempts, progress, error, cancel_requested bool, heartbeat_at, result_adapter_id, client_token, started_at, finished_at` | `(tenant_id, client_token)` 唯一（提交幂等）；`status ∈ {QUEUED, RUNNING, SUCCEEDED, FAILED, CANCELLED}`；`(status, heartbeat_at)` 索引供 worker 扫描 |
| `eval_runs` | `id, tenant_id, adapter_id fk, dataset_path, metrics jsonb, passed bool` | 按 `adapter_id` 查最新评测；决定 adapter 能否上线 |
| `usage_records` | `id, request_id unique, tenant_id, adapter_id nullable, model, prompt_tokens, completion_tokens, total_tokens, stream bool, status, queue_ms, prefill_ms, decode_ms, total_ms` | `request_id` 唯一保证结算幂等；`(tenant_id, created_at)` 索引用于用量查询/对账 |
| `audit_events` | `id, tenant_id, actor_key_id, action, target_type, target_id, metadata jsonb` | 记录租户/Key/配额变更、adapter 上下线、任务取消等操作 |

`training_jobs` 与 `adapters` 之间不设硬删除：任务失败保留记录，adapter 下线是改状态，便于审计和复现。

### 4.3 HTTP 接口

鉴权：`Authorization: Bearer ls_<prefix>.<secret>`；scope 不满足返回 403。错误体统一为
`{"error": {"message", "type", "code", "request_id"}}`，响应头带 `x-request-id`。

**推理（OpenAI 兼容）**

- `POST /v1/chat/completions`：`model` 取 `base` 或某租户下 `ACTIVE` adapter 名称；`messages` 按 tokenizer chat template 转成 token；支持 `stream=true`（SSE，`data: {...}\n\n`，结束 `data: [DONE]`）与 `stream_options.include_usage`；支持 `temperature/top_p/max_tokens`（M2 起完整采样）、`stop`、`client_request_id`（幂等）。
- `GET /v1/models`：基座 + 当前租户 `ACTIVE` adapter。
- `GET /v1/usage?from=&to=&group_by=day|adapter`：租户用量汇总。

**租户控制面**

- `GET /v1/adapters`、`GET /v1/adapters/{id}`、`GET /v1/adapters/{id}/evaluations`
- `POST /v1/adapters/{id}/activate`、`POST /v1/adapters/{id}/deactivate`
- `POST /v1/datasets`（multipart JSONL 上传，校验格式/大小，算 sha256）、`GET /v1/datasets`
- `POST /v1/fine_tuning/jobs`、`GET /v1/fine_tuning/jobs`、`GET /v1/fine_tuning/jobs/{id}`、`POST /v1/fine_tuning/jobs/{id}/cancel`

**管理（admin scope）**

- `POST /admin/tenants`、`PATCH /admin/tenants/{id}`
- `POST /admin/tenants/{id}/keys`（返回一次明文 Key）、`DELETE /admin/keys/{id}`（吊销）
- `PATCH /admin/tenants/{id}/quotas`
- `GET /admin/jobs`、`GET /admin/usage`、`GET /admin/audit`

**运维**

- `GET /healthz`（进程存活）、`GET /readyz`（DB/Redis/引擎就绪）、`GET /metrics`（Prometheus）。

> 实现状态（M4B）：在 M4A 基础上已实现 `stream=true` SSE（含 `stream_options.include_usage`、`stop` 跨 chunk 序列过滤）、客户端断开与慢客户端取消（按实际 token 结算并记 `CANCELLED`）、`client_request_id` 幂等（已完成响应重放 / 进行中 409 / 失败清理）、Redis Lua 原子限流与配额预扣/结算/孤儿 reservation 回收、`GET /v1/usage`、`GET /admin/usage`、`GET /metrics`，以及 `readyz` 的 DB + Redis + 引擎探活。`/admin/jobs`、datasets、fine_tuning 与 `/v1/adapters/{id}/evaluations` 的真实数据在 M5 实现。

### 4.4 关键流程与一致性设计

**SSE 流式、取消与慢客户端**

- 引擎线程每生成 token 通过 `loop.call_soon_threadsafe` 推入该请求的 `asyncio.Queue(maxsize=256)`；
- 客户端断开 → 设置取消事件入队 → 调度器在步边界丢弃序列、释放 KV 块与 adapter 引用；仍推送一个终止信号让 SSE 协程退出；
- 慢客户端导致 token 队列满时取消该请求并返回错误事件，**不能阻塞引擎线程**（推理引擎只保证不被单个慢连接拖住）；
- 预扣额度按实际生成 token 结算，取消请求记 `CANCELLED` 并写用量流水。

**配额与限流**

- 请求进入时估算 `prompt_tokens + max_tokens`，在 Redis 用一个 Lua 脚本原子完成：RPM 滑动窗口/令牌桶检查、月度 token 配额预扣、登记 reservation（带 TTL）；
- 结束（成功/取消/异常）时 Lua 按实际用量结算：多退少补或补扣，并删除 reservation；随后在 DB 事务中插入 `usage_records`（`request_id` 唯一，重复结算返回已存在）；
- Redis 是实时扣减的原子点，Postgres 是对账/查询的权威来源；Redis 重启/丢数据时从 `usage_records` 汇总重建当期计数（并叠加该租户当月未结算 reservation，避免抹掉在途请求的预扣），进程重启会取消进行中的请求并释放其 reservation；
- 对账（M6）：`expected = 当月 usage_records 合计 + 未结算 reservation 合计`，`drift = Redis 计数 - expected`；CLI `reconcile-quotas [--fix]` 审计所有租户，`--fix` 用 Lua CAS（当前值仍等于快照才写入）修复，不覆盖并发的 reserve/settle，修复失败留待下次对账；
- Redis 不可用时配额/限流 fail-closed（返回 503），避免超发；同时通过指标告警。

**多租户与安全**

- API Key 只在创建时返回明文，DB 存哈希；鉴权结果带短 TTL 缓存，吊销后最迟一个 TTL 生效（或吊销时主动清缓存）；
- 所有租户资源查询强制带 `tenant_id` 谓词；adapter/数据集路径做白名单与 `..` 校验；不记录 prompt 明文（调试开关除外）；
- 管理操作写 `audit_events`；`/admin/*` 仅 admin scope。

**训练任务**

- 提交时 `(tenant_id, client_token)` 唯一保证幂等重试返回同一个任务；
- Worker 用 `SELECT ... FOR UPDATE SKIP LOCKED` 原子领取任务并写 `heartbeat_at`；崩溃后超过租约时间的 `RUNNING` 任务被回收，`attempts` 递增，超过上限转 `FAILED`；
- 训练在子进程中执行，取消时先置 `cancel_requested=true`，worker 轮询到后终止子进程树并清理临时文件，任务转 `CANCELLED`（子进程无法响应则 `kill`）；
- 训练成功后登记 adapter 为 `PENDING_EVAL`，再跑评测（结果写 `eval_runs`）：通过才置 `ACTIVE`，不通过置 `REJECTED`；同一 adapter 版本的评测可重跑；
- `activate/deactivate` 只对已通过评测的版本生效；正在被推理引用的 adapter 由引擎侧的 `AdapterPool` 引用计数保护，不因控制面状态变化而被立即卸载。
- 推理请求指定尚未加载的 adapter（例如训练 worker 在另一进程新写库、服务未重启）时，API 经 `Engine.ensure_adapter(path, adapter_id=...)` 在引擎线程内懒加载；加载失败返回 503 `adapter_unavailable`（`server_error`），且发生在配额预扣之前，不占用租户额度。`load_adapter` 对重复注册仍抛 `DuplicateAdapterError`，幂等入口由 `ensure_adapter` 提供。

**可观测性**

- 结构化 JSON 日志带 `request_id/tenant_id/job_id`；
- Prometheus 指标：请求量/错误码、限流与配额拒绝数、队列长度、waiting/running 序列数、KV 块利用率、TTFT/TPOT 直方图、adapter 命中与换入耗时、训练任务各状态数量、worker 心跳延迟；
- 每步引擎统计 `queue_time`、`prefill_time`、`decode_time`、tokens。

### 4.5 部署与环境

- 推荐运行环境：WSL2 Ubuntu（M3 的 Triton kernel 需要 Linux）运行引擎、FastAPI、训练 worker；
- Postgres 16 + Redis 7 用 WSL2 内的 docker compose 启动（若机器不便装 Docker，则改为 WSL2 内原生安装，接口不变）；
- Windows 原生 Python 环境保留用于纯 Python 单元测试与 M0 基线，不再承担 Triton 路径；
- 配置全部走环境变量（`DATABASE_URL`、`REDIS_URL`、`LORASERVE_API_KEY_PEPPER` 等），仓库提供 `.env.example` 与 `docker-compose.yml`。

### 4.6 运维：CLI、配额对账、只读面板与压测（M6）

- **管理 CLI**（`python -m engine.server.cli <command>`）：直接连 Postgres/Redis（与 API 用同一份 `LORASERVE_*` 环境变量），不依赖 API 进程或 GPU。stdout 输出 JSON，用户/输入错误以 JSON 打到 stderr 并返回退出码 2。命令：`tenants`、`tenant-create`、`keys`、`key-create`（明文 key 只显示一次）、`key-revoke`、`quota-set`、`usage`、`jobs`、`reconcile-quotas`、`audit`、`ping`、`migrate`。CLI 写操作写 `audit_events`（`actor_key_id = NULL`，action 以 `cli.` 为前缀：`cli.tenant.create`、`cli.key.create`、`cli.key.revoke`、`cli.quota.set`、`cli.quota.reconcile`）。
- **配额对账**（`engine.server.reconcile.reconcile_month(db, quota, *, now=None, fix=False)`）：`expected = DB 当月 usage_records 合计 + 未结算 reservation（ls:resv:*，按 tenant+month 汇总）`，`drift = Redis 月度计数（ls:usage:*） - expected`。租户集合 = 租户表 ∪ DB 本月用量租户 ∪ Redis 本月计数租户 ∪ 有在途 reservation 的租户；只审计不改数据，`--fix` 用 Lua CAS 把计数从快照值改为 expected（并发变更导致 CAS 失败则 `fixed=false`，报告 `ok=false`，可重跑），全部修复或本无漂移时 `ok=true`。
- **只读运维面板**：`GET /admin/ui`（`engine/server/static/admin.html`，无需鉴权，`Cache-Control: no-store`）是纯静态页面，只读调用 `/readyz`、`/admin/tenants`、`/admin/usage`、`/admin/jobs`、`/admin/audit`；管理员在页面输入 admin key 后仅存 `sessionStorage`；无写操作，所有数据用 `textContent` 渲染以避免注入。
- **API 压测**（`benchmarks/api_load.py`）：以 `--requests/--concurrency` 并发请求 `/v1/chat/completions`，默认 `stream=true`（解析 SSE：首个 content 记 TTFT、末尾 usage chunk 记 token 数；缺 usage 时回退为内容 chunk 数），`--no-stream` 走非流式；输出 JSON 含完成/失败数、RPS、输出 token/s、TTFT 与端到端延迟的 min/p50/p95/p99/max/mean（最近秩分位数）、错误分类（非 200 归 `HTTP <status>`，其余为错误文本截断）；报告不回显 API key；全部失败 exit 1。

> 边界：M6 的"稳定性"以真实 Postgres/Redis + fake worker 的测试（Redis flush 后重建、对账漂移/在途 reservation/CAS 修复、CLI 与 API 联动）覆盖，未做独立故障注入框架；压测脚本未对真实 GPU 服务产出性能数字。

## 5. 正确性与性能验证

### 5.1 正确性

- `BlockManager` 单元测试（已实现）；
- `group_tokens_by_slot` 单元测试（已实现）；
- 引擎 greedy 输出与 HF 逐 token 一致（M1）；
- 多适配器混合 batch 输出与逐个适配器单独推理一致（M3）；
- 取消/抢占/换入换出后 `num_used_blocks == 0`、adapter 引用计数归零（M2–M4）；
- 并发压测下无重复 token、无丢失 token、无死锁；
- 后端：鉴权/scope/吊销、配额预扣结算与并发不超发、幂等重复请求、SSE 断连取消、慢客户端不阻塞引擎；
- 训练任务：worker 崩溃后租约回收重试、取消能杀掉子进程、重复提交幂等、评测门禁阻止未通过版本上线；
- 故障注入：Redis 不可用、DB 写失败、worker 被 kill、训练失败重试上限。

### 5.2 性能实验（4060，同机对比）

- 基线：HF `generate` 逐请求串行；
- 对比：本引擎连续批处理；多 LoRA 场景下“按适配器串行” vs “混合批处理”；
- 控制面开销：直连引擎 vs 经 FastAPI + SSE 的额外 TTFT；并发流式/非流式 API 压测；
- 负载：固定 prompt 长度分布 + 泊松到达，混合 3–5 个 adapter；
- 指标：吞吐（tokens/s）、TTFT P50/P99、TPOT P50/P99、显存峰值、adapter 换入延迟；
- 纪律：插电、固定性能模式、warmup、多轮取中位数；不引用别的大卡数据。

## 6. 里程碑

| 阶段 | 内容 | 验收 |
|---|---|---|
| M0 | 环境 + 仓库 + HF 基线 | 4060 跑通 0.5B，记录 TTFT/显存（已完成，见 `docs/results.md`） |
| M1 | 朴素引擎 + BlockManager | HF greedy 一致；BlockManager 测试通过（已完成，真实模型验收 `benchmarks/parity_check.py`） |
| M2 | 连续批处理 + 分块 Prefill + 调度循环 | 吞吐优于串行；压测脚本可复跑 |
| M3 | AdapterPool + SGMV（Triton kernel） | 混合适配器正确性通过；相对按适配器串行有吞吐提升 |
| M4 | **平台控制面**：FastAPI + Postgres + Redis；租户/API Key/scope；模型与 adapter 注册；推理 API + SSE + 取消；限流 + 配额 + 用量流水；指标 | 多租户并发流式稳定；断连取消零泄漏；重复请求幂等；并发下配额不超发（M4A 已完成控制面/鉴权/租户 Key 配额/adapter 注册与上下线/`/v1/models`/非流式 chat；M4B 已完成 SSE/取消/慢客户端/Redis 限流配额结算/usage/幂等/`/v1/usage`/`/metrics`） |
| M5 | **训练平台**：数据集上传、训练任务队列/worker/重试/取消、QLoRA 训练、adapter 版本、评测门禁 | 训练出的 adapter 通过评测后可被 API 调用；worker 崩溃可恢复；未通过评测不可上线（M5 已完成数据集/任务队列与 worker 租约重试取消/训练与评测子进程/评测门禁/adapter 版本/手动重跑评测；真实 GPU QLoRA 训练因本机 `.venv` 缺 peft+bitsandbytes 未跑，用 fake 训练/评测脚本验收全链路，见 `docs/results.md`） |
| M6 | 稳定性与运维：故障注入、压测、对账重建、管理 CLI、可选简单管理页、前缀缓存/公平调度/CUDA C++ 等 | 压测与恢复测试通过；数据可对账；按余力追加 |

### 6.1 三个月排期（12 周，按每周约 20 小时估算）

如果某周投入更多，可压缩 M6 或提前进入后端；若某周投入少，用 W12 缓冲吸收。

| 周 | 目标 | 产出/验收 |
|---|---|---|
| W1–2 | M2 连续批处理 + 分块 Prefill + 调度器 | 调度器/抢占测试、请求级与 batch 级 greedy 一致性、压测脚本与对比数据 |
| W3–4 | M3 AdapterPool + Triton SGMV | 在 WSL2 中验证 CUDA/Triton，多 LoRA 混合 batch 与逐个 HF+PEFT 输出一致，测加速比 |
| W5–6 | M4A 控制面地基 + 非流式推理（已完成） | FastAPI 工程结构、WSL2 Postgres/Redis（docker compose）、鉴权/租户/Key、模型与 adapter 注册、`/v1/chat/completions` 非流式接入引擎、迁移脚本 |
| W7 | M4B 流式与配额（已完成） | SSE、取消、慢客户端策略、Redis Lua 限流/配额/结算、usage 落库、幂等、`/metrics`、后端测试 |
| W8–9 | M5 训练平台（已完成） | 数据集上传、任务表 + worker（SKIP LOCKED/租约/重试/取消）、QLoRA 训练子进程、adapter 版本、评测门禁、端到端“训练→评测→上线→推理” |
| W10 | 集成与压测 | 并发压测（流式/非流式/混合 adapter）、故障注入（Redis 挂、worker kill、客户端断连、OOM）、配额对账测试、性能结果 |
| W11 | 文档与演示 | 更新 README/design/results、`.env.example`、docker-compose、演示脚本、管理 CLI、面试要点梳理 |
| W12 | 缓冲与补测 | 还技术债/补边界测试；可选简单管理页或 M6 前缀缓存；模拟面试 |

前端不属于核心范围；若 W11 有余力，只做一个只读的用量/任务状态页即可，不投入过多时间。

## 7. 风险

- **Triton / PyTorch 版本兼容**：优先在当前 4060 环境中验证 `torch` 与 `triton` 可用后再写 kernel；WSL2 的 CUDA 透传需在 W3 开工前先跑通最小 Triton 样例；
- **WSL2 内存**：24GB 主机内存要给 WSL 留余量，CPU pinned 缓存先控制在 2–4GB；Postgres/Redis 容器限制内存上限；
- **笔记本 GPU 降频**：压测数据波动大，记录原始样本与相对提升，避免绝对数字误导；
- **控制面范围膨胀**：M3 的多 LoRA 批处理是核心卖点，也是简历最硬的技术点；控制面要“完整但克制”，不做支付、复杂 RBAC、微服务拆分、完整前端；后端任务若超期，优先砍管理页面和 M6 增强项，不砍 M3；
- **时间风险**：M3 的 Triton kernel 与 M5 的训练/worker 是两个最可能超期的点；M3 失败时可先保留 PyTorch 参考实现完成端到端链路，再回头补 Triton（但不能把“没写 kernel”宣传成已实现）；
- **单机进程故障**：训练 worker 与 API 同机，训练时显存/内存与推理争抢；训练任务默认在推理服务之外调度（控制并发/QPS 或暂停服务），worker 崩溃通过租约恢复。
