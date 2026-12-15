# LoRAServe 设计文档

## 1. 目标与边界

**目标**：在单张消费级 GPU（RTX 4060 Laptop 8GB）+ 24GB 内存上，从零实现一个可用的多租户 LLM 推理服务：

- 分页 KV Cache、连续批处理、分块 Prefill；
- 多 LoRA 异构连续批处理（同一 batch 混跑不同适配器）；
- 适配器内存池（GPU slot + CPU 锁页内存 + LRU + 异步换入换出）；
- OpenAI 兼容 API（SSE 流式、取消传播、多租户 API Key、token 配额）；
- 后续接入 QLoRA 训练任务、适配器版本与评测门禁。

**MVP 非目标**：分布式多机、训练框架本身、Web 前端、NVMe 层、CUDA C++ 重写。这些作为 M6+ 或后续工作。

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
客户端 / SDK
   │  HTTP + SSE（OpenAI 兼容）
   ▼
FastAPI 接入层 ── 鉴权 / 配额预扣 / 取消
   │  request queue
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

## 4. API 与配额（M4）

`POST /v1/chat/completions`（Bearer API Key），`model` 字段标识 `base` 或某个 adapter 名称；支持 `stream=true` 返回 SSE：

```
data: {"id":"...","choices":[{"delta":{"content":"..."}}]}
data: [DONE]
```

- 请求进入前按 `prompt_tokens + max_tokens` 预扣租户额度（Redis Lua 原子操作），结束时按实际用量结算、退还多扣部分；
- 客户端断开连接 → 取消信号入队 → 调度器释放该序列的 KV 块与 adapter 引用；
- 每步上报指标：`queue_time`、`prefill_time`、`decode_time`、tokens、adapter 命中/换入耗时。

## 5. 正确性与性能验证

### 5.1 正确性

- `BlockManager` 单元测试（已实现）；
- `group_tokens_by_slot` 单元测试（已实现）；
- 引擎 greedy 输出与 HF 逐 token 一致（M1）；
- 多适配器混合 batch 输出与逐个适配器单独推理一致（M3）；
- 取消/抢占/换入换出后 `num_used_blocks == 0`、adapter 引用计数归零（M2–M4）；
- 并发压测下无重复 token、无丢失 token、无死锁。

### 5.2 性能实验（4060，同机对比）

- 基线：HF `generate` 逐请求串行；
- 对比：本引擎连续批处理；多 LoRA 场景下“按适配器串行” vs “混合批处理”；
- 负载：固定 prompt 长度分布 + 泊松到达，混合 3–5 个 adapter；
- 指标：吞吐（tokens/s）、TTFT P50/P99、TPOT P50/P99、显存峰值、adapter 换入延迟；
- 纪律：插电、固定性能模式、warmup、多轮取中位数；不引用别的大卡数据。

## 6. 里程碑

| 阶段 | 内容 | 验收 |
|---|---|---|
| M0 | 环境 + 仓库 + HF 基线 | 4060 跑通 0.5B，记录 TTFT/显存 |
| M1 | 朴素引擎 + BlockManager | HF greedy 一致；BlockManager 测试通过 |
| M2 | 连续批处理 + 分块 Prefill | 吞吐优于串行；压测脚本可复跑 |
| M3 | AdapterPool + SGMV | 混合适配器正确性通过；相对按适配器串行有吞吐提升 |
| M4 | API + SSE + 取消 + 配额 | 并发流式稳定；取消后零泄漏 |
| M5 | QLoRA 训练 + 适配器仓库 + 评测门禁 | 训练出的 adapter 可被 API 调用 |
| M6+ | 前缀缓存、公平调度、CUDA C++ 重写、NVMe 层 | 按余力追加 |

## 7. 风险

- **Triton / PyTorch 版本兼容**：优先在当前 4060 环境中验证 `torch` 与 `triton` 可用后再写 kernel；
- **WSL2 内存**：24GB 主机内存要给 WSL 留余量，CPU pinned 缓存先控制在 2–4GB；
- **笔记本 GPU 降频**：压测数据波动大，记录原始样本与相对提升，避免绝对数字误导；
- **范围膨胀**：M3 的多 LoRA 批处理是核心卖点，训练平台和前端不能倒过来挤占时间。
