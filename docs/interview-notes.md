# LoRAServe 面试背诵笔记

> 项目：面向单卡消费级 GPU（RTX 4060 Laptop 8GB）的多租户 LLM 推理 + LoRA 微调平台。
> 核心关键词：**自研推理引擎（分页 KV / 连续批处理 / chunked prefill / 抢占重算）+ 多 LoRA 异构批处理（Triton SGMV）+ FastAPI 控制面（SSE / Redis Lua 配额 / 幂等）+ 训练 worker（租约 / fencing / 评测门禁）+ QLoRA 真实训练闭环**。
>
> 使用方式：先背第 1 节（30 秒 / 2 分钟口述版），再背第 5 节 9 张背诵卡，最后刷第 7 节 Q&A 和第 8 节踩坑故事。数字来自 `docs/results.md`，可复跑命令见 README。

---

## 1. 开场口述稿

### 30 秒版

> 我做过一个单卡 8GB 显存上的多租户 LLM 推理与微调平台 LoRAServe，没有用 vLLM，而是用 PyTorch 从零实现了推理引擎：分页 KV Cache、连续批处理、chunked prefill、KV 不足时抢占重算；在上面用 Triton 写了 SGMV kernel，让多个 LoRA adapter 在同一批里混合推理。服务端用 FastAPI + Postgres + Redis，做了 OpenAI 兼容的 SSE 流式、Redis Lua 原子配额、幂等、训练任务 worker 和评测上线门禁，并且在本机用 4bit QLoRA 真实训练跑通了「上传数据 → 训练 → 评测 → 上线 → 推理」全流程。

### 2 分钟版（按“背景 → 做了什么 → 结果 → 收获”）

1. **背景**：消费级 8GB 显卡，大模型服务的主要约束是显存和吞吐；业务侧同时有多个客户、多个 LoRA 微调模型要服务。直接跑 HuggingFace `generate()` 只能串行、一次处理一条请求，GPU 利用率低，也没法给租户做隔离、限流、训练管理。
2. **引擎层**：从零写了推理引擎。
   - **PagedAttention 风格的 BlockManager**：KV Cache 按块分配、引用计数、fork、OOM 原子回滚；执行层支持非连续块表 gather/write。
   - **调
   度器**：每个 step 分三阶段——running 的 decode（每条 1 token）→ running 中未完成的 chunked prefill → 按优先级准入 waiting；预算受 `max_num_batched_tokens`、
   `max_num_seqs` 约束；KV 不足时抢占低优先级序列，释放 KV、重算。
   - **模型执行**：基于 Qwen2.5 架构手写 forward（RoPE、GQA、SwiGLU、RMSNorm），用 PyTorch eager + 融合算子；真实模型上与 HF `generate` 逐 token 对齐验证过。
   - **多 LoRA**：AdapterPool 管理固定 GPU 槽位（CPU pin memory ↔ GPU，独立 copy stream，引用计数 + LRU 驱逐）；线性层改为 base 分支 + LoRA delta 分支，用 Triton SGMV kernel 按 token 的 slot 分组算 delta，一个 batch 内不同 adapter 的 token 混在一起。
3. **服务层**：FastAPI + Postgres + Redis。
   - OpenAI 兼容 `/v1/chat/completions`：非流式 + SSE 流式；stop 序列过滤做跨 chunk hold-back；`client_request_id` 幂等（进行中 409、完成后重放）。
   - 鉴权：`ls_<prefix>.<secret>`，只存 SHA-256 + pepper；RBAC scope（inference/control/admin）；租户隔离。
   - 配额：Redis Lua 单脚本原子预扣（RPM 滑动窗口 + TPM 令牌桶 + 月度计数），结束时按实际 token 多退少补；Redis 故障 fail-closed 返回 503。
   - SSE 取消/背压：客户端断开或慢客户端（队列 256 满）取消引擎序列，后台协程继续 drain 并结算，不阻塞引擎线程。
   - 训练控制面：上传 JSONL 数据集→提交任务（`client_token` 幂等）→worker 用 `FOR UPDATE SKIP LOCKED` 抢占、租约心跳、attempt fencing 防重复执行→子进程真实跑 QLoRA 训练→自动评测，`score = exp(-eval_loss)` 过 0.5 阈值才置 ACTIVE，否则 REJECTED；activate 有门禁。
   - 运维：Prometheus `/metrics`、`/readyz`、CLI、只读管理面板、配额对账与重建、压测脚本。
4. **结果**：真实模型 16 请求 × 32 token：连续批处理 **179.90 tok/s vs 串行 35.92 tok/s（5.01×）**；多 LoRA 混合批 **117.80 tok/s vs 按 adapter 串行 78.64 tok/s（1.50×）**；真实 QLoRA 训练 80 步约 33 秒，held-out score 从 base 的 0.1409 提到 0.9778；全量测试 214 passed / 7 skipped（skip 为 GPU/Triton 用例，在 WSL2 单独跑通）。
5. **收获/取舍**：对推理引擎的每一层（调度、显存、KV、采样、数值）有了可落地的理解；工程上补齐了流式协议、并发安全、幂等、配额一致性、任务队列租约等后端能力；也清楚项目边界（单机单卡，不做分布式）。

---

## 2. 技术链总览

| 层次 | 技术 / 工具 | 在项目里解决什么 |
| --- | --- | --- |
| 推理引擎 | Python、PyTorch（CUDA）、手写 Transformer 层（RoPE / GQA / SwiGLU / RMSNorm） | 不依赖 vLLM/HF generate，自己调度、组批、管理 KV、前向计算与采样 |
| 显存管理 | Paged KV Cache、BlockManager（块号分配、ref_count、fork、OOM 原子性） | 按块管理 KV，消除连续显存预分配浪费，支持前缀共享与抢占回收 |
| 调度 | 连续批处理、chunked prefill、优先级调度、抢占重算 | 提高吞吐、降低长 prompt 阻塞，处理显存不足 |
| 多 LoRA | PEFT adapter 加载（safetensors）、MultiLoRALinear、AdapterPool、CUDA stream/event、pin_memory、LRU | 一套 base 权重服务多个 adapter，显存内固定 rank 槽位 |
| GPU 算子 | **Triton**（SGMV LoRA kernel）、cuBLAS（base GEMM） | 按 slot 分组 tokens 的 segmented GEMM，一个 kernel 完成所有 adapter 的 delta |
| 模型 | Qwen2.5-0.5B-Instruct、transformers/tokenizer、safetensors | 目标模型；tokenizer / chat template / 真实权重 |
| 训练与微调 | QLoRA（4bit NF4）、peft、bitsandbytes、torch | 8GB 显存内微调 0.5B 模型，产出 PEFT adapter |
| Web 服务 | **FastAPI**、Pydantic v2、uvicorn、Starlette | API、请求校验、依赖注入、SSE 流式响应 |
| 关系数据库 | **PostgreSQL 16**、psycopg 3（连接池）、SQL 迁移脚本 | 租户/Key/配额/模型/数据集/任务/评测/用量/审计 9+ 张表，事务与一致性 |
| 缓存与状态 | **Redis 7**、redis-py、**Lua 脚本**（ZSET / Hash / INCRBY / CAS） | 分布式配额预扣/结算、幂等占位、孤儿 reservation 回收、对账 |
| 后台任务 | 训练 worker、`SELECT ... FOR UPDATE SKIP LOCKED`、租约/心跳、attempt fencing | 多 worker 安全领取任务、失败重试、取消、防旧 worker 覆盖 |
| 子进程管理 | `subprocess.Popen` + `asyncio.to_thread`、Windows `taskkill /F /T` / POSIX 进程组 kill | 训练/评测子进程执行、超时/取消杀进程树（兼容 Windows 事件循环限制） |
| 认证安全 | Bearer API Key（`ls_<prefix>.<secret>`）、SHA-256 + pepper、scope RBAC、审计事件 | 多租户隔离、最小权限、密钥不可回查 |
| 协议与流式 | OpenAI Chat Completions 兼容、SSE（`data: ...` + `[DONE]`）、stop 序列过滤、usage chunk、幂等重放 | 兼容生态客户端；可中断、可控的流式输出 |
| 可观测性 | Prometheus 文本格式（自实现 registry）、`/metrics`、`/readyz`、结构化日志 | 请求、token、队列、KV、配额、DB/Redis/引擎健康指标 |
| 运维工具 | 自研 CLI（argparse）、只读 HTML 面板（fetch + sessionStorage）、对账脚本、`benchmarks/api_load.py` | 租户/Key/配额/任务/审计管理，配额漂移修复，并发压测 |
| 测试与质量 | pytest（asyncio）、httpx/ASGITransport、ruff、真实 Postgres/Redis 测试库、tiny 随机 Qwen2 模型单测、真实模型 parity 测试 | 214 项测试；CPU 单测覆盖引擎逻辑，GPU 上做数值/吞吐验收 |
| 部署与开发环境 | Docker Compose（Postgres + Redis）、WSL2（CUDA/Triton）、Windows 原生 `.venv` | 开发与测试环境；离线模型加载（`HF_HUB_OFFLINE=1`） |

**面试关键词速记**：PagedAttention、continuous batching、chunked prefill、preemption/recompute、reference counting、CUDA stream、pinned memory、Triton、segmented GEMM、LoRA、QLoRA/NF4、multi-tenant、token bucket、sliding window、Lua atomicity、idempotency、SSE backpressure、lease/fencing、SKIP LOCKED、row-level isolation、Prometheus、reconciliation。

---

## 3. 架构与一次请求的生命周期

```
客户端
  │  HTTP / SSE  (Bearer ls_xxx)
  ▼
FastAPI (engine/server/api.py)
  ├─ 请求校验 (schemas.py) / 认证鉴权 (auth.py) / 错误信封 (errors.py)
  ├─ 幂等占位 (IdempotencyStore, Redis ls:idem:*)
  ├─ adapter 解析 + 懒加载 ensure_adapter → EngineWorker 线程命令
  ├─ 配额预扣 (Redis Lua: RPM/TPM/月额度)
  ├─ EngineWorker (独立线程, queue.Queue + asyncio future/Queue)
  │     └─ Engine.step() 循环
  │          ├─ Scheduler.schedule()  [decode → chunked prefill → 准入]
  │          ├─ BlockManager / BatchedPagedKVCache  [分页 KV]
  │          ├─ ModelRunner.forward()  [RoPE/QKV/multi-LoRA SGMV]
  │          └─ sample_token() → 完成/取消 → 释放 KV 与 adapter 引用
  ├─ 非流式：等 future → 结算配额 + 写 usage_records + 幂等 finish
  └─ 流式：asyncio.Queue(256) 取事件 → SSE 输出 → 断开触发 cancel
        └─ 后台协程继续 drain 到 done，结算/落库/幂等 finish
```

**一次非流式请求的步骤（可背诵）**

1. 解析 `Authorization`，按 key 前缀取出 `key_hash` 校验，得到 `AuthContext(tenant_id, scopes, key_id, status)`。
2. Pydantic 校验请求（model、messages、sampling、`max_completion_tokens` 别名等）；解析 `adapter_name` 为 adapter 记录（只允许本租户 ACTIVE）；上下文超长截断/超限 400。
3. 若带 `client_request_id`：查 Redis 幂等记录——已完成直接重放、进行中 409、已失败清理后可重试。
4. `ensure_adapter`：adapter 未加载则通过 EngineWorker 在引擎线程内加载（发生在配额预扣之前，失败 503 不扣额度）。
5. 配额预扣：估算 `prompt_tokens + max_tokens`，`reserve()` Lua 原子检查 RPM/TPM/月额度并写入 reservation key（带 TTL）。
6. `EngineWorker.submit()` 把 job 放入 `queue.Queue` 并唤醒引擎线程；引擎线程 `step()` 循环直到序列完成。
7. 完成后：按实际 `prompt + completion` 调 `settle()` 多退少补并写 `usage_records`（`request_id` 唯一）；幂等 finish；响应带 `x-request-id`。

**流式差异**：第 6 步改为 `submit_stream()`，EngineWorker 把每个 token / done / error 通过 `loop.call_soon_threadsafe` 放进 `asyncio.Queue(maxsize=256)`；客户端断开时设 cancel 事件，worker 在 step 边界调 `Engine.cancel(seq_id, reason="client_disconnect")`；队列满则 worker 发送 `slow_client` 错误并取消序列——引擎线程不被慢客户端阻塞。

---

## 4. 核心模块实现位置（被追问细节时能报出名字）

| 模块 | 路径 | 关键类/函数 |
| --- | --- | --- |
| 调度器 | `engine/scheduler/scheduler.py` | `Scheduler.schedule()` 三阶段；`_preempt`、`_priority_key`、`_victim_key`；`finish`、`abort_all` |
| 块管理 | `engine/cache/block_manager.py` | `BlockManager`：`allocate` / `free` / `fork` / `slot_for` / `num_blocks_for_tokens`；`ref_count` |
| 分页 KV | `engine/cache/batched_kv_cache.py` | `BatchedPagedKVCache`：批量写入/按块表 gather、物理槽位映射 |
| 引擎主循环 | `engine/engine.py` | `Engine.step()`、`add_request()`、`cancel()`、`generate()`、`ensure_adapter()`；异常时 `abort_all` + 释放 adapter + 清采样器 |
| 模型执行 | `engine/model/runner.py` | `ModelRunner.forward()`，`build_batched_causal_mask`、`build_batched_position_ids` |
| 多 LoRA | `engine/model/lora.py` | `load_lora_adapter`、`build_lora_plan`、`multi_lora_linear`、`lora_slot_context`、`MultiLoRALinear`、`install_lora_adapters` |
| 适配器池 | `engine/cache/adapter_pool.py` | `AdapterPool`：CPU → LOADING → GPU_RESIDENT → EVICTING；`acquire/release/evict_idle`；CUDA copy stream |
| Triton kernel | `engine/kernels/sgmv.py` | `group_tokens_by_slot`、`prepare_sgmv_metadata`、`sgmv_lora`、`_sgmv_lora_kernel` |
| 采样 | `engine/sampling.py` | `sample_token`（greedy / temperature / top-p / seed） |
| Worker 桥接 | `engine/server/worker.py` | `EngineWorker`：专属线程、`queue.Queue`、`_wake` Event、`submit / submit_stream / ensure_adapter / call / snapshot`、`SlowClientError` |
| 配额 | `engine/server/quota.py` | `_RESERVE_SCRIPT` / `_SETTLE_SCRIPT` / `_RELEASE_SCRIPT` / `_CAS_USAGE_SCRIPT`；`RedisQuota`；`IdempotencyStore` |
| SSE 与 stop | `engine/server/sse.py` | `SSE_DONE`、`encode_sse`、`chat_completion_chunk`、`StopSequenceFilter`（feed/flush） |
| 训练 worker | `engine/server/training_worker.py` | `TrainingWorker.run_once / run_forever`、`_run_monitored`、`_terminate_process`；`TrainingCancelled`/`TrainingAttemptLost` |
| 数据校验 | `engine/server/datasets.py` | `validate_dataset`（JSONL sft/dpo/tool_call）、`write_dataset_file`（sha256） |
| 鉴权 | `engine/server/auth.py`、`security.py` | `authenticate`、`require_scope`、`generate_api_key`、`hash_api_key` |
| 数据库 | `engine/server/db.py` | 9+ 张表；CAS 条件 UPDATE；`claim_training_job`（`FOR UPDATE SKIP LOCKED`）；`finish_training_job`（`expected_attempts`） |
| CLI / 对账 / 面板 | `engine/server/cli.py`、`reconcile.py`、`static/admin.html` | 子命令、`reconcile_month(fix=...)`、只读面板 `GET /admin/ui` |
| 基准脚本 | `benchmarks/` | `baseline.py`、`parity_check.py`、`throughput.py`、`lora_check.py`、`api_load.py` |

---

## 5. 九大核心背诵卡

### 卡 1：分页 KV Cache（PagedAttention 思想）

- **问题**：每条序列的 KV 长度未知且增长；按 `max_seq_len` 预分配连续显存会严重浪费和碎片化；LoRA 之外显存就是第一瓶颈（8GB）。
- **做法**：固定大小 block（如 16 tokens）；`BlockManager` 只管块号和引用计数：
  - `allocate` 找空闲块；`free` 归还；`fork` 复制块表并递增 ref_count（前缀共享）；OOM 时原子回滚不泄漏。
  - 每条序列有 `block_table`（逻辑块 → 物理块），层维度上 KV 存成 `[num_blocks, block_size, num_kv_heads, head_dim]` 或扁平化。
  - 写入：按 token 位置算 `logical_block = pos // block_size`，查 block_table 得物理块，写入偏移 `pos % block_size`。
  - 读取/注意力：用 gather 按 block_table 把序列 KV 拼成连续布局再算注意力（或 kernel 内间接索引）。
- **为什么好**：按需分配（接近实际使用量）、无外部碎片、支持共享前缀。
- **面试追问**：
  - *块大小怎么选？* 小则块表长、碎片少；大则分配粒度粗、内部碎片多。实现里默认 16。
  - *OOM 原子性怎么做？* 先检查 `needed - 已有块数 <= free`，不足不修改状态；分配失败回滚已分配的。
  - *怎么知道块何时能回收？* 每条序列持有块引用；序列 finish 或抢占时释放块表并减少 ref_count，为 0 进 free list。

### 卡 2：连续批处理 + chunked prefill + 抢占重算（调度器）

- **连续批处理**：每一步都重新组 batch，完成的序列立刻退出、新请求（waiting）在预算内加入，而不是等整批结束。这是吞吐 5.01× 的主因（decode 阶段 16 条序列一次前向算完，权重只读一次，显存带宽利用率提高）。
- **调度三步（`Scheduler.schedule()`）**：
  1. **Phase 1 decode**：running 中处于 decode 的序列按优先级排序，每条本轮算 1 token；若预分配的 KV 块不足，从“位置 ≥ 当前序列”的低优先级候选中选 victim（`_victim_key`：低优先级、生成长度少等）抢占；若某序列需求块数超过总块数直接抛 `OutOfMemoryError`。
  2. **Phase 2 chunked prefill 续跑**：running 里未完成 prefill 的序列继续吃剩余 token 预算（`chunk = min(remaining, budget - used)`），块不重新分配。
  3. **Phase 3 准入 waiting**：按 `_priority_key`（priority, arrival_time, seq_id）排序；需要一次预留 `full_blocks`（整段 prompt 的块数），不够就跳过（较小请求可能放得下）；`used < budget` 且 `running < max_num_seqs`；同一步被抢占的不再准入；waited 序列断言 `num_computed_tokens == 0`（抢占后清零重算）。
- **chunked prefill 的意义**：长 prompt 不会独占一个 step，把 prefill token 预算切成多步，与 decode 交错，降低 decode 延迟（TTFT 略增可换整体公平性）。
- **抢占策略**：被抢占序列释放 KV 块、状态回 waiting、`num_computed_tokens=0`，下一轮重新 prefill（重算换空间，避免 OOM 崩溃）。
- **预算约束**：`max_num_batched_tokens` 限制每步 token 总数；`max_num_seqs` 限制并发序列数。
- **面试追问**：
  - *为什么先 decode 后 prefill？* 先保证正在生成的请求每步都有进展，避免被长 prefill 饿死。
  - *抢占为什么用重算而不是 swap 到 CPU？* 一致性与实现简单；0.5B 重算成本低；swap 需要额外显存/CPU 带宽和状态管理。
  - *调度器线程模型？* 单引擎单线程跑 `step()`（GIL 下 GPU 调用主导），API 线程/协程通过 `EngineWorker` 的队列提交；不允许多线程并发调 `Engine`。

### 卡 3：模型执行与数值对齐

- **Qwen2.5 结构**：RMSNorm、RoPE（rope_theta 等从 config 读）、GQA（num_key_value_heads < num_heads，KV 头重复）、SwiGLU FFN、tied/untied embedding；手写 forward 不依赖 HF 模型代码。
- **批量前向**：`ForwardBatch(runs=...)`，每个 run 带 `start`、`num_tokens`、positions、block_tables、seq_lens、adapter_slot。prefill 和 decode 统一按 token 展平，`build_batched_position_ids`、`build_batched_causal_mask`（支持 prefill / chunked prefill / decode 三种几何）。
- **采样**：greedy argmax；temperature / top-p + seed 可复现。
- **对齐验证**：
  - tiny 随机 Qwen2 单测：与 HF `generate` 逐 token greedy 一致（含 block_size=1、跨块、碎片化空闲块）。
  - 真实模型 `benchmarks/parity_check.py`：3 prompts × 16 tokens 全 match。
  - **踩坑**：Qwen2.5 的 `generation_config` 带 `repetition_penalty=1.1`，`generate()` greedy 下仍会应用，导致假不一致；验收脚本显式 `repetition_penalty=1.0` 后一致。
- **面试追问**：
  - *为什么不是“差不多的 logits”就行？* 需要逐 token 精确匹配来证明实现正确；发现 1.1 penalty 这种默认参数差异是调试的典型坑。
  - *GQA 怎么处理？* KV 头数少，K/V 张量按 `num_heads // num_kv_heads` 复制到 Q 头数再算注意力。

### 卡 4：多 LoRA 异构批处理（核心亮点）

**LoRA 数学**：`W_eff = W_base + (alpha / r) * B @ A`。若合并权重每个 adapter 一份，显存 ×N；本项目的选择是 **base 权重共享 + 在线 delta**。

- **加载**：只认 PEFT 键名 + safetensors；加载时解析 `rank`、`alpha`（`scale = alpha / rank`），A/B 矩阵放到固定 rank 槽位（rank 不够零填充），校验模块名。
- **AdapterPool**：
  - 状态机：`CPU` → `LOADING` → `GPU_RESIDENT` → `EVICTING` → `CPU`。
  - GPU 固定 `num_gpu_slots` 个 rank slot；CPU 侧 `pin_memory`；H2D/D2H 在独立 CUDA copy stream 上做并用 `event` 同步，不阻塞计算流。
  - 引用计数 `ref_count`：序列/请求 acquire 后 +1，finish/取消 release 后 -1；`evict_idle()` 对 `ref_count == 0` 的槽位按 LRU 驱逐回 CPU。池满时新 adapter 不能加载（拒绝/报错，Lazy load 场景可能先驱逐空闲）。
- **MultiLoRALinear / `multi_lora_linear`**：
  - `base_out = x @ W_base^T`（cuBLAS）。
  - LoRA 分支：`delta = scale * (x @ A^T) @ B^T`，只对带 slot（非 -1）的 token 计算。
  - **Triton SGMV kernel**：每个 batch 中 token 按 `slot_id` 分组（`group_tokens_by_slot`），`grid = (segment, out_tile)`，kernel 内按分组偏移读对应 slot 的 A/B，完成 segmented 矩阵乘再累加回 base_out；固定 rank 避免动态 shape。
  - 参考实现（PyTorch loop）用于单测和 `--backend reference`，WSL2 上证明 Triton 与参考路径 4/4 匹配。
- **结果**：混合 A/B/base 的同一批请求，4/4 match；base 166.95 tok/s、LoRA 混合 117.80 tok/s、按 adapter 串行 78.64 tok/s——**混合比串行 1.50×**，比 base 0.71×（额外 LoRA 路由 + GEMM 开销）。
- **面试追问**：
  - *为什么不给每个 adapter 合并权重？* N 个 adapter 各存一份合并权重，显存 ×N；0.5B 在 8GB 上多 adapter 不可持续。在线 delta 共享 base。
  - *为什么用 SGMV 而不是逐 adapter 循环？* 循环会把 batch 切成多个小 GEMM，GPU 利用率低、launch 多；SGMV 一个 kernel 内按 segment 分组处理所有 adapter 的 token，保留连续批处理。
  - *fp16 精度问题？* 真实 adapter parity 为 3/4；差异项是 fp16 舍入导致 top1/top2 logits 完全相等（15.594 打平），fp32 下与引擎一致；`reference` 同样 3/4 说明不是 Triton 的额外误差。合成 adapter 权重幅度从 0.05 降到 0.005 才在 fp16 下逐 token 对齐。
  - *槽位耗尽怎么办？* `AdapterPoolFullError` → 503 `adapter_pool_full`；先 `evict_idle` 再加载。

### 卡 5：SSE 流式、stop 过滤与取消/背压

- **协议**：`text/event-stream`；首 chunk 为 `delta.role`，之后内容 chunk；结束时带 `finish_reason` 的 chunk + `data: [DONE]\n\n`；`stream_options.include_usage=true` 时最后内容 chunk 附 usage（prompt/completion/total）。
- **stop 过滤**：`StopSequenceFilter` 支持最多 4 条、每条 ≤64 字符；每次 feed 保留“可能是 stop 前缀的最长后缀”（hold-back），命中立即截断输出并 `finish_reason=stop`；多条同时命中取文本中最早出现者；流结束时 flush 残留。非流式路径复用同一逻辑截断。
- **生产端**：EngineWorker 在线程里通过 `loop.call_soon_threadsafe(queue.put_nowait, event)` 投递 token；队列 `asyncio.Queue(maxsize=256)`。
- **消费者取消**：ASGI 层检测 `http.disconnect` → 设置取消事件 / `Engine.cancel(seq_id, "client_disconnect")`；取消在 step 边界生效，KV 块与 adapter 槽位立即释放；后台协程继续 drain 事件直到 done，按实际 token 记 `usage_records(status=cancelled)` 并结算配额。
- **慢客户端**：队列满 256 → worker 发 `slow_client` 错误事件并取消序列（不阻塞引擎线程），同样后台结算。
- **流中途异常**：发 SSE error 事件后跟 `[DONE]`，usage 记录 `status=failed`。
- **面试追问**：
  - *为什么队列要有界，满了丢弃/取消？* 防止慢客户端让内存无限增长并拖住生产者；引擎线程绝不能因网络 IO 阻塞（否则整个 GPU 服务卡住）。
  - *为什么取消在 step 边界而不是立刻？* 安全释放 KV 与 adapter 引用需要一致的引擎状态；step 之间是天然的安全点。
  - *断开后为什么还要后台 drain？* 要拿到真实生成 token 数做结算和 usage 落库，并回收引擎侧资源，避免泄漏。
  - *如何测试 SSE 断开？* httpx 的 `ASGITransport` 会缓冲整个响应，无法触发 disconnect；用原生 ASGI 调用，首个 body chunk 后返回 `http.disconnect` 模拟。

### 卡 6：鉴权、租户隔离与错误处理

- **API Key**：`ls_<prefix>.<secret>`；`prefix = token_hex(6)` 用于查库，`secret = token_urlsafe(24)`；库中只存 `hash_api_key = sha256(f"{pepper}:{raw}")`，明文只在创建/CLI/面板时返回一次；比较用 hash 查找。
- **Scope**：`inference`（聊天、models、usage、adapters 只读？）、`control`（数据集、训练任务、adapter 注册/评测/上下线）、`admin`（跨租户管理、配额、审计）。inference key 调控制/管理接口 → 403 `insufficient_scope`。
- **租户隔离**：所有业务 SQL 带 `tenant_id` 条件；跨租户资源按 404 处理（避免存在性泄露）；租户暂停 → 403 `tenant_suspended`；adapter 版本唯一 `(tenant, name, version)`，同名仅一个 ACTIVE。
- **错误信封**：`{"error": {"message", "type", "code", "request_id"}}` + `x-request-id` 响应头；404/405/422 统一转换；引擎内部异常不泄露堆栈，返回 503 `engine_error`。
- **审计**：`audit_events` 记录 `tenant.create`、`api_key.create/bootstrap`、`dataset.upload`、`training_job.create/cancel`、`adapter.evaluate`、`cli.*`（actor_key_id 为 NULL）。
- **面试追问**：
  - *为什么用 SHA-256 + pepper 而不是 bcrypt？* API Key 是 192-bit 高熵随机串，不需要慢哈希抗暴力；加 pepper 防库泄露后的彩虹表/离线猜测；查找需要可索引哈希。
  - *跨租户为什么返回 404 而不是 403？* 不暴露资源是否存在。

### 卡 7：配额限流（Redis Lua）+ 幂等 + 一致性

- **为什么 Redis + Lua**：限流/配额需要原子“读-判断-写”，多进程/多协程并发下必须先检查再扣减；Lua 脚本在 Redis 单线程内原子执行，避免 check-then-act 竞态。
- **预扣（`_RESERVE_SCRIPT`，4 个 key：usage、rpm zset、tpm hash、reservation）**：
  1. **RPM 滑动窗口**：`ZREMRANGEBYSCORE(rpm_key, '-inf', now-60000)` 清过期，`ZCARD >= rpm_limit` 拒绝；通过则 `ZADD(now, request_id)`，key 过期 120s。
  2. **TPM 令牌桶**：Hash 存 `tokens`、`ts`；`tokens = min(limit, stored + elapsed * limit / 60000)`；`tokens < reserve` 拒绝；否则存 `tokens - reserve`。
  3. **月度额度**：`used = GET(usage_key)`；`used + reserve > monthly_limit` 拒绝；`INCRBY reserve`，TTL 35 天。
  4. 写入 reservation key（Hash：tenant_id、month_key、amount；TTL 1h）。
  - 返回 `{0,'ok',used}` 或 `{1/2,'rate_limit_exceeded',...}` 或 `{3,'quota_exceeded',used}`。超限 → 429 + `Retry-After`。
- **结算（`_SETTLE_SCRIPT`）**：先查 `settled marker`（`ls:settled:<request_id>`，TTL 24h）防重复结算；读 reservation 的 tenant/month/amount；`delta = actual - amount`，`INCRBY usage_key delta`（<0 归零），删 reservation，写 settled marker。**按实际 `prompt + completion` 多退少补，只扣一次**。
- **释放/退款**：异常或取消走 release（回滚预扣），或按实际结算。
- **幂等（`client_request_id`）**：`ls:idem:<tenant>:<client_request_id>` 状态机——首个请求 SET NX 占位为 in_progress；完成后存响应（非流式响应体/流式重放记录）；进行中重复 → 409；失败后清理可重试；响应重放不重复扣费/推理。
- **故障语义**：Redis 不可用 fail-closed 返回 503 `quota_backend_unavailable`（宁可拒绝也不超发）。
- **对账与重建**（M6）：
  - 启动时回收超过 TTL 的孤儿 reservation 并退款；月度计数懒重建：`usage_records` 当月合计 + 未结算 reservation，`SET NX` 后进入预扣。
  - `reconcile_month()`：`expected = DB 月合计 + 在途 reservation`；比较 Redis 月计数（可含 ghost 租户），`--fix` 用 Lua CAS（仅当当前值仍等于快照才写）避免覆盖并发扣减；修复数 >0 写审计。
- **面试追问**：
  - *reserve 和 settle 之间服务崩溃怎么办？* reservation 有 TTL 自动过期；启动时回收孤儿并退款；对账用 DB usage 做基准。
  - *reserve 成功但请求立即失败？* release/refund 回滚；幂等 abort 清理。
  - *为什么按 `prompt + max_tokens` 预扣？* 防止并发超额；结束后按实际多退少补。
  - *怎么保证 Redis 计数和 DB 一致？* DB `usage_records` 是事实来源；Redis 是可重建的缓存式计数；启动重建 + 对账修复。

### 卡 8：训练控制面、任务 worker 与评测门禁

- **数据**：`POST /v1/datasets` multipart（name、format=sft|dpo|tool_call、file）逐行 JSONL 校验、统计样本数、sha256，落盘到 `LORASERVE_DATASETS_DIR`，超 `LORASERVE_MAX_DATASET_BYTES`（50MB）→ 413。
- **任务**：`POST /v1/fine_tuning/jobs` 校验 adapter_name 格式、dataset 归属、base_model、hyperparams 白名单与范围（rank 1–64、alpha 1–128、dropout 0–0.5、epochs 0.01–20、lr 1e-6–0.1、batch 1–64、max_seq_len 8–8192、seed uint32）；`client_token` 幂等（重复提交返回 200 同一任务）；列表/详情/取消（终态 409）。
- **worker 并发安全**：
  - `SELECT ... FOR UPDATE SKIP LOCKED` 领 `QUEUED` 任务，同时 `attempts += 1`、写 `worker_id`、lease、心跳。
  - 周期性心跳续租；超过 `LORASERVE_TRAINING_LEASE_SECONDS`（默认 30s）无心跳的 RUNNING 任务被回收：attempts 未超 `LORASERVE_MAX_TRAINING_ATTEMPTS`（默认 3）重新排队，否则 FAILED。
  - **attempt fencing**：领取、完成、失败都带 `expected_attempts` 条件 UPDATE；旧 worker 迟到的写入影响 0 行被拒绝（`TrainingAttemptLost`）。这就是防脑裂/重复执行的关键。
  - 取消：置 `cancel_requested`，worker 轮询进度时发现，在任务边界终止整个子进程树（Windows `taskkill /F /T`，POSIX 进程组），任务转 CANCELLED，清理临时目录。
- **子进程执行**：训练 spec/eval spec 写 JSON，传递给 `training/train_lora.py` / `training/evaluate_lora.py`；进度写 progress 文件同步到任务。
  - **Windows 坑**：psycopg 异步强制 `WindowsSelectorEventLoopPolicy`，该 loop 不支持 `asyncio.create_subprocess_exec`（`NotImplementedError`）；所以用 `subprocess.Popen` + `asyncio.to_thread(proc.wait, poll_interval)` 轮询（TimeoutExpired=仍在运行），终止用 `_terminate_process`。
- **真实 QLoRA**：4bit NF4 量化基座 + LoRA（peft + bitsandbytes），rank=8、alpha=16、lr=2e-4、epochs=2、batch=4、max_seq_len=512；200 条合成电商客服工单 JSON（160 训练 / 40 留出）；80 步约 33s，峰值在 8GB 内。
- **评测门禁**：训练产出 adapter 先 PENDING_EVAL，自动跑 `evaluate_lora` 计算 held-out loss/score，`score = exp(-eval_loss) = 1 / perplexity`，≥ `LORASERVE_EVAL_THRESHOLD`（0.5）则 ACTIVE，否则 REJECTED；`POST /v1/adapters/{id}/activate` 只接受已通过评测（`eval_runs.passed=true`），否则 409。
- **懒加载**：原实现只在启动时预加载 ACTIVE adapter，worker 在另一进程新上线的推理会找不到；修复：`AdapterPool.has_adapter` → `Engine.ensure_adapter`（幂等）→ `EngineWorker.ensure_adapter` 在引擎线程执行 → API 在配额预扣前调用，加载失败 503 `adapter_unavailable` 不扣额度。
- **面试追问**：
  - *为什么不用 Celery/RQ？* 需求简单（任务表 + worker 轮询），用 Postgres 做队列能复用事务和行锁，`SKIP LOCKED` 已足够；也少一个组件（但生产可换）。
  - *任务为什么会重复执行？* 进程崩溃/网络分区导致 lease 过期；fencing + attempts 条件更新保证旧 attempt 的写入无效，新 attempt 用新 workdir，结果只认当前 attempt。
  - *怎么防止恶意超参数/路径？* 白名单 + 范围校验 + adapter artifact 路径白名单（拦 `..`、绝对路径、目录本身）。

### 卡 9：可观测性、运维与测试策略

- **指标（Prometheus 文本）**：HTTP 请求数/耗时（status 标签）、推理请求数/token、`loraserve_redis_up` / `loraserve_db_up` / `loraserve_engine_running`、引擎 KV blocks / 序列数、worker 完成/取消/失败与 token 计数、`loraserve_training_jobs{status}`、`loraserve_training_worker_heartbeat_lag_seconds`。`/readyz` 聚合 DB、Redis、引擎线程探活，任一挂 503。
- **运维 CLI**：`python -m engine.server.cli` 子命令 tenants/tenant-create/keys/key-create/key-revoke/quota-set/usage/jobs/reconcile-quotas/audit/ping/migrate；JSON stdout、错误 JSON stderr、退出码 2；`key-create` 明文只输出一次。
- **只读面板** `/admin/ui`：无需鉴权、`Cache-Control: no-store`、无写操作、key 仅 `sessionStorage`、DOM 用 `textContent` 防 XSS。
- **压测脚本** `benchmarks/api_load.py`：并发流式/非流式，统计 TTFT/延迟分位数/吞吐/错误分类，JSON 报告不回显 key。
- **测试金字塔**：
  - CPU 单测：BlockManager、PagedKVCache、Scheduler、采样、tiny 随机 Qwen2 模型与 HF greedy 对齐（M1 53 项、M2 68 项、M3 95 项）。
  - GPU/Triton 验收（Windows 跳过 7 项，WSL2 跑通）：parity_check、throughput、lora_check。
  - 后端测试 109 项：真实 Postgres `loraserve_test` + Redis db15，每个用例 TRUNCATE/清空；覆盖鉴权、配额、SSE、取消、慢客户端、训练 worker fake 脚本全链路、对账、CLI、面板、压测脚本解析。
  - Worker 测试：真实 `Engine` 上的 token/cancel/慢客户端/资源释放。
  - **最终**：全量 `pytest` **214 passed, 7 skipped**（含真实 e2e 补强提交 4921724）；ruff 对新增/改动文件 clean。
- **面试追问**：
  - *怎么测 streaming 的断连？* 原生 ASGI 调用模拟 `http.disconnect`（httpx ASGITransport 会缓冲无法模拟）。
  - *怎么测并发配额原子性？* 直接测 Lua 脚本语义 + 真实 Redis 多请求；对账测试覆盖漂移/在途/ghost/重建。
  - *慢客户端测试为什么会 flaky，怎么修？* 消费端 10ms 取一次与引擎速度接近，有时序列先跑完；改成 `max_model_len=256`（需 ≥128 个 KV block，否则 OOM 错误掩盖）并每 50ms 消费一次，稳定触发队列满。

---

## 6. 关键数字速记（面试被问“效果怎么样”）

| 项目 | 指标 | 数值 |
| --- | --- | --- |
| HF `generate` 单请求基线（M0） | median tokens/s / TTFT | 36.82 tok/s / 37.30 ms |
| 连续批处理（M2，16 请求 × 32 tokens） | serial → continuous | 35.92 → **179.90 tok/s（5.01×）**；TTFT 29.01 → 96.46 ms；中位延迟 869 → 2846 ms |
| 多 LoRA（M3，Triton，同请求集） | base / LoRA 混合 / 按 adapter 串行 | **166.95** / **117.80** / **78.64 tok/s**；混合/串行 **1.50×**，混合/base 0.71× |
| 真实 QLoRA（200 条数据，160/40） | base → adapter held-out | loss 1.9596 → 0.0225；ppl 7.0967 → 1.0227；score 0.1409 → **0.9778** |
| 真实端到端（API + worker） | 训练 80 步 / 全流程 | 训练 0.765 min；e2e 约 71s；score 0.9725，自动 ACTIVE |
| 真实 e2e 推理（reference 后端） | 非流式 / 流式 | 9.1s（62 prompt + 96 completion）；6.3s SSE 83 行 |
| 测试 | 全量 | **214 passed, 7 skipped**（7 个为 GPU/Triton 用例） |

**记忆技巧**：5× 是“连续批处理 vs 串行”；1.5× 是“多 LoRA 混合 vs 按 adapter 串行”；0.71× 是“LoRA 开销 vs base”；0.14 → 0.98 是“训练前后 score”。

---

## 7. 高频 Q&A（技术面）

**Q1：为什么不用 vLLM？**
> 项目目标就是吃透推理引擎的核心机制，并且要贴近 8GB 单卡和自研多 LoRA 调度；自研可以完全掌控调度、KV、adapter 槽位和和训练平台的集成。生产环境当然优先 vLLM/SGLang，自研版本的价值是理解原理和验证设计。

**Q2：推理引擎里最重要的数据结构？**
> `Sequence`（token_ids、generated_ids、block_table、num_computed_tokens、status、adapter_slot、sampling generator、请求参数），`BlockManager`（free list + ref_count），`Scheduler`（running/waiting 集合 + 优先级），`ForwardBatch/SequenceRun`（这一步要算哪些 token、从哪开始、多少）。

**Q3：PagedAttention 和本项目 BlockManager 的关系？**
> 思想一致：KV 按固定大小 block 管理和寻址，不要求连续。本项目 `BlockManager` 较小：负责分配/释放/fork/引用计数和 OOM 原子性，不做 prefix caching 的块哈希复用（fork 是基础）。

**Q4：为什么吞吐提升到 5×，但延迟变高？**
> 连续批处理把 16 条 decode 合成一次前向，batch 大了 GPU 计算/访存效率高，吞吐高；但每个请求要等其他请求一起算，且 batch 越大单次 step 时间越长，所以 median 延迟和 TTFT 比串行高。这是吞吐与延迟的典型权衡，可通过 `max_num_seqs`、`max_num_batched_tokens` 调节。

**Q5：chunked prefill 解决什么问题？**
> 长 prompt 的 prefill 会一次占满 token budget，让 decode 等很久；切成 chunk 后可与 decode 交替执行，控制 step 时间和尾延迟，代价是长 prompt 的完成时间略增。

**Q6：KV 显存不够时发生什么？**
> 调度器在 decode/准入时检查空闲块；不够时抢占低优先级 running 序列：释放其 KV、放回 waiting、`num_computed_tokens` 清零，之后再重新 prefill。若单条序列需求超过总块数，直接 `OutOfMemoryError` → 503。

**Q7：为什么抢占要重算？**
> swap 需要 CPU 内存和 PCIe 带宽，还要恢复状态；0.5B 模型重算成本低，实现更简单且一致性好。生产中也有 swap 策略，取决于模型大小和负载。

**Q8：多 LoRA 的一个 batch 里怎么区分不同 adapter？**
> 每个 run 带 `adapter_slot`（`-1` 表示 base），拼成 token 级 slot 张量；base 计算统一做，LoRA 分支把 token 按 slot 分组，Triton SGMV kernel 按 segment 用对应的 A/B 矩阵算 delta 再加回去。

**Q9：SGMV kernel 参数/grid 怎么设计？**
> 输入是展平 token 与每组的起止偏移、A/B 矩阵的槽位；grid 维度包含 segment 和输出特征 tile；每个 segment 对应一个 slot 的连续 token 段，块内循环 K 维累加，固定 rank 使 B 的第二维固定、避免动态 shape。

**Q10：AdapterPool 的槽位什么时候释放、什么时候驱逐？**
> 序列 acquire 时 ref_count+1，正常 finish、取消、异常释放时 -1；`evict_idle` 对 ref_count=0 的 GPU slot 按 LRU 驱逐到 CPU pinned memory。加载和驱逐都走独立 CUDA copy stream + event 同步，不与计算流冲突。

**Q11：为什么要在 API 校验和配额预扣前做 adapter 懒加载？**
> 加载失败时直接 503，不占用用户配额、不创建幂等 in-progress 记录；且适配器是在另一个进程（训练 worker）中上线的，不重启服务要能立刻使用。

**Q12：Redis Lua 脚本为什么能保证原子性？**
> Redis 单线程顺序执行命令，Lua 脚本执行期间不会插入其他命令；一个脚本内完成 RPM 清理/判断、TPM 令牌计算、月额度检查、计数更新和 reservation 写入，不会出现 check-then-act 竞态。

**Q13：settle 为什么还要 settled marker？**
> 结算可能因超时重试/重复回调被调用；`ls:settled:<request_id>` 存在就直接返回，避免重复 INCRBY 导致多扣。TTL 24h 后自然过期。

**Q14：服务器在 reserve 和 settle 之间崩溃，额度会永久泄漏吗？**
> reservation 有 TTL（1h）自动过期，Redis 月计数会在 TTL（35 天）后过期；启动时 `release_orphan_reservations` 回收过期 reservation；月度计数还能从 `usage_records` 重建并对账修复。

**Q15：Redis 挂了，服务怎么办？**
> 配额/限流 fail-closed 返回 503 `quota_backend_unavailable`，不会绕过配额；`/readyz` 报 Redis 不可用；指标里 `loraserve_redis_up=0` 和 503 请求数可告警。这是“安全优先”的取舍（可用性换不超发）。

**Q16：幂等的几个状态怎么处理？**
> `begin`: SET NX 成功进入“进行中”；若 key 已存在：记录已完成则重放（非流式响应体/流式事件重放），进行中返回 409；请求失败时 abort 删除占位以便重试；完成时 finish 写入结果和 TTL。

**Q17：流式响应怎么做到断开后不泄漏？**
> 取消在 step 边界执行，释放 KV blocks 和 adapter 引用；后台任务继续把 queue drain 完（拿到 done/finish_reason），按实际 token 结算并写 usage；SSE 生成器退出；这些路径有测试覆盖 (`Engine.cancel` 释放资源、直接 ASGI 断连)。

**Q18：客户端慢怎么办？**
> token 队列有界（256）；满了 worker 发 `slow_client` 错误并取消该序列，引擎线程和其他请求不受影响；后台同样结算已生成 token。

**Q19：训练任务怎么保证不重复/不丢？**
> Postgres 队列 + 行锁 + lease 心跳 + attempts fencing：领取用 `FOR UPDATE SKIP LOCKED`；所有权由 `(id, attempts)` 绑定，所有状态更新带 `expected_attempts` 条件；租约过期由其他 worker 回收并递增 attempts，旧 worker 的迟到更新影响 0 行。失败最多 3 次。
> 严格说训练本身是 at-least-once（重试会重新训练），结果写入按尝试隔离 workdir，且最终只接受当前 attempt 的结果。

**Q20：为什么训练 worker 用 `Popen` 而不是 `asyncio.create_subprocess_exec`？**
> Windows 上 psycopg 异步需要 SelectorEventLoop，它不支持子进程的 asyncio transport，会抛 `NotImplementedError`；改用 `Popen` + `asyncio.to_thread(proc.wait, interval)` 轮询退出码，取消/超时用 `taskkill /F /T`（POSIX 用 `killpg`）杀整个进程树。

**Q21：评测门禁怎么设计，为什么用 `exp(-loss)`？**
> 自动评测在 held-out 集上算 token-level loss，转成 `score = exp(-eval_loss) = 1/perplexity`，取值 (0,1]，阈值 0.5；直接且可解释，避免 loss 越大越好的方向混淆。训练完成后 adapter 先进 PENDING_EVAL，过阈值 ACTIVE，否则 REJECTED；注册的旧 adapter 也必须通过评测才能 activate。

**Q22：`__getattr__`/数据模型/表怎么划分？**
> 9+ 张表：tenants、tenant_quotas、api_keys、datasets、adapters、training_jobs、eval_runs、usage_records、audit_events。所有业务表带 tenant_id 或通过外键关联；usage_records 有唯一 request_id；training_jobs 有 client_token 唯一幂等。
> （如果追问具体列：api_keys 存 key_prefix、key_hash（不存明文）；adapters 存 name、version、status、artifact_path、rank、base_model；training_jobs 存 status、attempts、worker_id、lease_expires_at、cancel_requested、hyperparams、progress、metrics、result_adapter_id。）

**Q23：数据库层面怎么防并发抢同一资源？**
> 条件 UPDATE（CAS）：如 `finish_training_job` 带 `WHERE id=%s AND attempts=%s`；claim 用 `FOR UPDATE SKIP LOCKED`；adapter 版本号/ACTIVE 唯一性由约束 + 事务保证。

**Q24：为什么 FastAPI 里用同步 psycopg 连接池 / 异步？**
> 实际 DB 访问是 async 的（psycopg 3 async pool），并与 FastAPI 事件循环集成；注意 Windows 上要设 SelectorEventLoop 才能用 psycopg async。测试里每个用例清空表。

**Q25：stop 序列跨 chunk 怎么处理？**
> 每次输出保留可能成为 stop 前缀的最长后缀不立刻发；命中完整 stop 就截断并发 `finish_reason=stop`；流结束 flush 残留；多条 stop 取最早出现的；非流式也在文本上做同样截断。

**Q26：怎么做性能压测？**
> `benchmarks/throughput.py` 用同一脚本对比 serial 与 continuous batching（16 请求 × 32 tokens）；`lora_check.py` 对比 base / 混合 LoRA / 按 adapter 串行；`api_load.py` 对 HTTP 层做并发流式/非流式压测，统计 TTFT 与延迟分位数（用 MockTransport 覆盖解析逻辑，真实 GPU 环境可按 README 跑）。

**Q27：项目里最有含金量的工作？**
> 自研调度 + 分页 KV + 抢占重算；多 LoRA SGMV 内核与 AdapterPool；生产级的租户/配额/幂等/SSE 取消；以及真实 QLoRA 训练与评测上线闭环。每一层都有测试和可复跑数字，而不是只写接口。

**Q28：如果让你继续扩展，会做什么？**
> ① prefix caching（块哈希复用，多个请求共享 system prompt KV）；② speculative decoding / 量化推理；③ 分布式/多卡（不是现在目标）；④ 训练 worker 拆分与 GPU 调度；⑤ 更完整的 OpenAI API（tools、json mode）和 Web 聊天前端；⑥ 压测在真实服务上产出完整基准。

---

## 8. 五个真实踩坑故事（STAR，面试加分）

### 故事 1：真实模型 parity 出现“假不一致”
- **S**：真实 Qwen2.5 上与 HF `generate` 对比 greedy，结果不一致。
- **T**：定位是引擎 bug 还是参照配置不一致。
- **A**：对比 logits 发现模型行为一致，但 HF 的 `generation_config` 默认 `repetition_penalty=1.1`，greedy 下仍生效；验收脚本显式设 1.0 后逐 token 完全一致。
- **R**：消除了假 bug，并在文档记录参照必须对齐采样/惩罚参数。

### 故事 2：合成 LoRA 权重导致 fp16 全部分叉
- **S**：合成 adapter（`weight_scale=0.05`）做 parity 时，合并权重参考与在线 LoRA 结果全部不一致。
- **A**：在 fp32 下两者 logits 最大差仅 2.67e-5；说明是 fp16 舍入让 logits 落在 argmax 边界。把合成权重缩到贴近真实训练的 0.005 并采用合并参照后，fp16 逐 token 一致。
- **R**：真实训练的 adapter 也出现 3/4 分叉，逐层排查发现分叉点 fp16 下 top1/top2 logits 完全相同（15.594 打平），fp32 合并权重 top1 与引擎一致；reference 路径同样 3/4 证明不是 Triton 额外误差。
- **教训**：数值对齐要区分“实现误差”和“浮点舍入导致的 argmax 并列”；低精度下平局顺序不稳定是正常现象。

### 故事 3：Windows 上 asyncio 子进程不可用
- **S**：训练 worker 在 Windows 上启动子进程报 `NotImplementedError`。
- **A**：psycopg async 强制 `WindowsSelectorEventLoopPolicy`，SelectorEventLoop 没有 subprocess transport；改为 `subprocess.Popen` + `asyncio.to_thread(proc.wait, interval)` 轮询，终止时 `taskkill /F /T`（POSIX `killpg`）。
- **R**：训练/评测子进程在 Windows 和 WSL 都能运行，取消/心跳丢失能杀进程树。

### 故事 4：慢客户端测试 flaky
- **S**：`EngineWorker` 慢客户端测试时随机不触发 `SlowClientError`。
- **A**：一开始 max_model_len=256 但 KV 只有 16 blocks×4=64 tokens，引擎先 OOM 报错；加到 128 blocks 后，消费端 10ms 取一次与引擎速度接近，序列有时在队列满之前就完成；调成每 50ms 消费、配合 `stream_queue_size=1` 稳定触发。
- **R**：测试稳定，验证了队列满时 worker 发错误事件并取消序列、不阻塞引擎。

### 故事 5：训练出来的 adapter 不重启就调不到
- **S**：训练 worker 进程完成训练并把 adapter 置 ACTIVE，但 API 进程推理时找不到 adapter。
- **A**：API 只在启动时预加载 ACTIVE adapter；修复为 `ensure_adapter` 懒加载（线程安全地在引擎线程内加载），并放到配额预扣之前，失败返回 503 `adapter_unavailable` 不扣额度。
- **R**：真实 e2e 中训练后无需重启即可 `model=adapter_name` 推理（非流式/流式都通过）。

---

## 9. 已知边界（诚实回答，体现工程判断）

- 单机单卡、小型模型（0.5B）验证；没有多机分布式、tensor/pipeline parallel。
- 没有 prefix caching（只有块级 fork 能力）、没有量化推理、没有 speculative decoding。
- 多 LoRA 默认固定 rank/同架构 adapter；不同 base 模型不在同一进程池内。
- 推理吞吐数字来自 Windows/WSL 的 RTX 4060 Laptop 8GB；`lora_check` 真实 adapter parity 3/4（数值平局解释），端到端推理用 `LORA_BACKEND=reference`，Triton 路径由 `lora_check` 单独验证。
- 训练 worker 是 at-least-once（失败重试会重训），靠 attempts fencing 保证结果不被旧尝试覆盖；Windows 没有多卡调度；`e2e` 数据在本地生成。
- 管理面板是只读简单页面，未做完整前端；`api_load.py` 的解析逻辑用 MockTransport 测，真实服务压测需在 GPU 环境执行。
- Redis 配额 fail-closed 是有意取舍；对账是运维级补偿，不是分布式事务。

---

## 10. 反问面试官（可选）

1. 团队推理服务的 QPS、模型规模、GPU 型号和延迟 SLO 大概什么样？是自研引擎还是基于 vLLM/SGLang？
2. 多租户隔离更看重配额/成本统计，还是数据与模型的安全隔离？
3. 训练平台这边，任务调度是自研还是用 K8s/Volcano 之类？需要支持哪些微调方式？
4. 对可观测性和一致性的要求有多高——配额能不能接受短暂超发？

---

## 11. 复习清单（面试前 10 分钟过一遍）

- [ ] 30 秒 / 2 分钟口述稿各说一遍（不看稿）。
- [ ] 在白纸上画出：请求 → API → 配额 → EngineWorker → Scheduler 三阶段 → KV/BlockManager → ModelRunner → 采样 → SSE/结算。
- [ ] 说出 5 个数字：5.01×、1.50×、0.71×、0.14→0.98、214 passed。
- [ ] 每张背诵卡能用“问题—做法—为什么—追问”讲 1 分钟。
- [ ] 准备 2 个踩坑故事（推荐：Windows 子进程 / fp16 平局 / 懒加载）。
- [ ] 能说出至少 3 个“如果继续做”的改进点及理由。
- [ ] 能解释一次完整请求里 Redis 的 4 个 key 和 Lua 脚本做了哪些判断。
- [ ] 能解释训练 worker 的 lease + attempts fencing 如何防止重复/脑裂。
