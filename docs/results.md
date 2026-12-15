# 实验与验收结果

本文件记录每个里程碑的可复跑结果。所有数字来自同一台机器：
RTX 4060 Laptop（8GB VRAM，Windows 原生）+ 24GB RAM，
模型 `Qwen/Qwen2.5-0.5B-Instruct`，`transformers 5.27.1`，`torch 2.6.0+cu124`。

## M0：HF `generate` 单请求基线

命令（见 README「M0 基线」）：

```bash
.venv/Scripts/python.exe benchmarks/baseline.py \
  --model Qwen/Qwen2.5-0.5B-Instruct --max-new-tokens 128 --repeats 3
```

用户本机运行得到的 summary：

| 指标 | 数值 |
| --- | --- |
| median_ttft_ms | 37.30 |
| median_total_ms | 3516.63 |
| median_tokens_per_s | 36.82 |
| max_peak_vram_mb | 970.91 |

说明：这是逐请求串行、无连续批处理的基线，后续 M1/M2/M3 的吞吐与延迟都以它为参照。

## M1：朴素引擎 + 分页 KV Cache

单元测试（53 项，CPU 即可运行）：

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m unittest discover -s tests -v
```

覆盖内容：

- `BlockManager` 分配/释放/引用计数/`fork`/OOM 原子性；
- `PagedKVCache` 非连续块表的写入与全前缀 gather、边界校验；
- `Engine` 的 prefill + decode 调用序列、EOS/长度停止、按块边界增长、OOM 与异常后块回收（`num_used_blocks == 0`）；
- 因果 mask 在 prefill / chunked prefill / decode 下的几何；
- tiny 随机 Qwen2 模型上与 HF `generate` 的逐 token greedy 一致性（含 block_size=1、跨块生成、碎片化空闲块表、上下文上限截断）。

真实模型验收（运行后会加载约 1GB 权重，需要本机 GPU）：

```bash
.venv/Scripts/python.exe benchmarks/parity_check.py \
  --model Qwen/Qwen2.5-0.5B-Instruct --max-new-tokens 16
```

预期每个 prompt 输出 `match: True`，最后打印 `RESULT: PASS`。

真实模型验收结果（2026-12-15，本地模型 `D:/models/Qwen2.5-0.5B-Instruct`，3 条 prompt × 16 tokens）：全部 `match: True`，`RESULT: PASS`。说明：Qwen2.5 的 `generation_config` 带有 `repetition_penalty=1.1`，`generate()` 在 greedy 模式下仍会应用；验收脚本显式传 `repetition_penalty=1.0`，与引擎的纯 argmax 对齐后逐 token 一致（最初因此出现假不一致，已定位并修正）。

## M2：连续批处理 + 分块 Prefill + 调度循环

单元测试（共 68 项，CPU 即可运行；其中 15 项为 M2 新增）：

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m unittest discover -s tests -v
```

覆盖内容：

- `BatchedPagedKVCache` 多序列批量写入/汇聚、左 padding、物理槽位映射与校验；
- `Scheduler` 双请求合批、请求中途加入、chunked prefill、优先级准入、KV 不足时的抢占与重跑、块回收；
- `sample_token` 的 greedy / temperature / top-p 与 seed 可复现；
- tiny Qwen2 模型上：批量 greedy 与 HF `generate` 逐 token 一致；混合 decode+prefill、chunked prefill、EOS/长度停止；OOM/异常后 `num_used_blocks == 0`。

真实模型吞吐验收（本机离线模型位于 `D:/models/Qwen2.5-0.5B-Instruct`）：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/Scripts/python.exe benchmarks/throughput.py \
  --model D:/models/Qwen2.5-0.5B-Instruct --num-requests 16 --max-new-tokens 32
```

本次结果（2026-12-15，RTX 4060 Laptop 8GB，float16，block_size=16，num_gpu_blocks=512，max_num_batched_tokens=512，max_num_seqs=32；16 条请求 × 每条生成 32 tokens，共 512 output tokens；prompt token 长度 25–33）：

| 模式 | wall time | 输出吞吐 | median TTFT | median 请求延迟 |
| --- | --- | --- | --- | --- |
| serial（逐请求） | 14.253 s | 35.92 tok/s | 29.01 ms | 869.09 ms |
| continuous batching（16 并发） | 2.846 s | 179.90 tok/s | 96.46 ms | 2846.00 ms |

连续批处理吞吐为串行的 **5.01×**（脚本输出 `RESULT: PASS`）。batched 模式一次提交 16 条请求，调度循环把 16 路 decode 合并为一步，因此单请求延迟比串行高，但总吞吐显著提升。

## M3：多 LoRA 异构批处理（适配器池 + Triton SGMV kernel + 引擎端到端路由）

单元测试（共 95 项，其中 M3 新增 27 项）：

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m unittest discover -s tests -q   # Windows：Ran 95 tests, OK (skipped=7)
# WSL2（含 Triton kernel 测试）：
wsl.exe -d Ubuntu -e bash -lc 'cd /mnt/d/loraserve && "$HOME/.venvs/loraserve/bin/python" -m unittest discover -s tests -q'   # Ran 95 tests, OK
```

覆盖内容：

- `AdapterPool` 的注册/校验/槽位分配/异步 H2D/空闲驱逐/引用计数，以及 LoRA safetensors 加载器（PEFT 键名、rank/alpha、safetensors-only）；
- Triton SGMV kernel 的分组正确性与数值对照；
- tiny Qwen2 模型上的 `Engine` 端到端多 LoRA：混合 A/B/base 批与各 adapter 合并权重后的 HF greedy 一致、chunked prefill 下 adapter 槽位常驻、未知 adapter / 池满 / OOM / forward 异常时的错误与槽位回收。

真实模型验收（WSL2 Ubuntu + RTX 4060 Laptop，CUDA，`Qwen2.5-0.5B-Instruct`，float16，2 个 adapter 槽位，合成 rank=8 / alpha=16 PEFT adapter，`weight_scale=0.005`）：

```bash
cd /mnt/d/loraserve
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$HOME/.venvs/loraserve/bin/python" benchmarks/lora_check.py \
  --model /mnt/d/models/Qwen2.5-0.5B-Instruct --backend triton
```

- 结果：`lora_backend: triton`，4 条混合请求（a / b / base / a）全部 `match=True`（4/4），其中 base 请求与基线一致，adapter 请求相对 base 有变化；`RESULT: PASS`。
- `--backend reference --skip-throughput` 同样 4/4 匹配，说明 Triton kernel 与 PyTorch 参考路径对齐。
- 数值说明：合成 adapter 最初使用 `weight_scale=0.05` 时，fp16 合并权重参考与逐 token 在线 LoRA 因舍入落在 argmax 边界附近而全部分叉；在 fp32 下两者 logits 最大差仅 2.67e-5。改为贴近真实训练幅度的 0.005 并采用合并权重参照后，fp16 下逐 token 一致。
- 吞吐（16 条请求 × 每条 32 tokens，Triton 后端）：

| 模式 | wall time | 输出吞吐 | median TTFT |
| --- | --- | --- | --- |
| base（无 adapter） | 3.067 s | 166.95 tok/s | 94.66 ms |
| lora（a/b 混合批） | 4.346 s | 117.80 tok/s | 141.66 ms |
| lora（按 adapter 串行，同一请求集：先跑完所有 a 再跑所有 b） | 6.511 s | 78.64 tok/s | 116.06 ms |

- a/b 混合批相对按 adapter 串行（不混合批处理）为 **1.50×** 输出吞吐（117.80 / 78.64），即多个 LoRA 共享连续批处理带来的收益；混合批相对 base 为 0.71×，开销主要来自每 token 的 LoRA 路由与额外矩阵乘。
- 串行基线复用同一请求构造（`build_bench_plan`），只是把请求按 adapter 分组后依次提交；`--json` 输出中为 `lora_serial_per_adapter` 与 `lora_mixed_vs_serial_throughput_ratio`。

## M4A：平台控制面 + 非流式推理

环境：Windows 原生 `.venv`（Python 3.12，FastAPI 0.168.1 / httpx 0.29.0 / psycopg 3.3.10 / pydantic-settings 2.16.4 / pytest 9.2.0 / ruff 0.17.7）和 WSL2 `~/.venvs/loraserve`；Postgres 16（WSL2 Docker，`localhost:5432`），测试库 `loraserve_test`。

```bash
# 后端测试（独立测试库，每个用例 TRUNCATE 全部业务表）
./.venv/Scripts/python.exe -m pytest tests/server -q

# 全量测试（M0–M4A）
./.venv/Scripts/python.exe -m pytest -q

# 代码检查
./.venv/Scripts/python.exe -m ruff check engine/server tests/server
```

结果：

- `tests/server`：**39 passed**（Windows 与 WSL2 各跑一遍均通过）——API 30 项、DB 层 7 项、bootstrap 2 项。
- 全量 `pytest`：**127 passed, 7 skipped**（7 个 skip 为既有的 GPU/Triton 用例）。
- `ruff check engine/server tests/server`：`All checks passed!`
- bootstrap 手工冒烟：`python -m engine.server.bootstrap --tenant-name smoke-admin` 成功创建租户与 admin Key，`GET /admin/tenants` 可用该 Key 访问；冒烟租户已清理。

覆盖内容：

- 鉴权与 scope：`Authorization: Bearer ls_<prefix>.<secret>`，参数化覆盖 5 种畸形/未知 Key，均返回 401 + `WWW-Authenticate`；inference Key 调 control/admin 接口返回 403 `insufficient_scope`；撤销后立即失效；租户暂停返回 403 `tenant_suspended`。
- 租户/Key/配额：创建租户 + 首个 Key、重复租户名 409、租户列表/详情、配额 PATCH（空 body/负值 400，未知租户 404）、吊销幂等、审计事件（`tenant.create`、`api_key.create`、`api_key.bootstrap`）。
- Adapter 注册与上下线：`PENDING_EVAL` → 激活，版本号递增，激活新版本自动停用同租户同名旧版本，跨租户隔离；`artifact_path` 白名单拦截 `..`/绝对路径/目录本身（400 `invalid_artifact_path`）；`/v1/models` 只列当前租户 `ACTIVE` adapter。
- 非流式推理：`/v1/chat/completions` 经 `EngineWorker` 线程安全提交生成并返回 OpenAI 兼容响应；usage 统计、`finish_reason=length`、`max_completion_tokens` 别名、上下文长度截断与超限 400；M4B 参数（`stream=true`、`stream_options`、非空 `stop`、`client_request_id`）返回 400 `unsupported_parameter`。
- 引擎错误映射：OOM / adapter 池满 / adapter 未加载 / tokenizer 未就绪 → 503 对应错误码；内部 `RuntimeError` → 503 `engine_error` 且不泄露内部消息。
- 错误信封：统一 `{"error": {"message", "type", "code", "request_id"}}` + `x-request-id` 响应头；404/405/422 均转换为统一格式。

说明：本阶段 Redis 尚未接入（M4B 的限流/配额/取消/用量流水依赖它），因此 `docker-compose.yml` 虽已包含 Redis 服务，但服务进程当前只连接 Postgres。

## M4B：SSE 流式、配额限流、用量与可观测性

环境：Windows 原生 `.venv`（Python 3.12，FastAPI 0.168.1 / httpx 0.29.0 / redis-py 8.2.1 / psycopg 3.3.10 / pytest 9.2.0 / ruff 0.17.7）+ WSL2 Docker 中的 Postgres 16 与 Redis 7（`localhost:5432` / `localhost:6379`）；测试库 `loraserve_test`、Redis db 15，每个用例清空。

```bash
# 后端测试与 lint
./.venv/Scripts/python.exe -m pytest tests/server -q
./.venv/Scripts/python.exe -m ruff check engine/server tests/server tests/test_worker.py

# 全量测试
./.venv/Scripts/python.exe -m pytest -q
```

结果：

- `tests/server`：**79 passed**（在 M4A 的 39 项基础上新增 40 项：`test_m4b.py` 22 项、`test_quota.py` 18 项）。
- `tests/test_worker.py`：**5 passed**（基于真实 `Engine` 的 worker 测试：非流式提交与快照、流式 token/done、取消、慢客户端，以及 `Engine.cancel` 的资源释放）。
- 全量 `pytest`：**172 passed, 7 skipped**（7 个 skip 为既有的 GPU/Triton 用例）。
- `ruff check engine/server tests/server tests/test_worker.py`：`All checks passed!`

覆盖内容：

- **SSE 流式**：`stream=true` 返回 `text/event-stream`，依次为首个 `delta.role` chunk、内容 chunk、带 `finish_reason` 的结束 chunk、`data: [DONE]`；`stream_options.include_usage=true` 仅在最后一个内容 chunk 附带 usage（prompt/completion/total），`stream=false` 携带 `stream_options` 返回 400。
- **stop 过滤**：支持最多 4 条、每条 ≤64 字符；`StopSequenceFilter` 跨 chunk 保留最长后缀做 hold-back，命中后立即截断并发出 `finish_reason=stop`，未命中时在 done 时 flush 残留；多条 stop 同时命中时取文本中最早出现者。非流式路径同样截断并置 `finish_reason=stop`。
- **取消与慢客户端**：客户端断开（直接 ASGI 调用在首个 body chunk 后返回 `http.disconnect` 模拟）会取消引擎序列（`cancel_reasons == ["client_disconnect"]`），后台协程继续 drain worker 直到 done，并按实际 token 记 `usage_records(status=cancelled)` 和结算配额；慢客户端（token 队列满 256）由 worker 发 `slow_client` 错误事件并取消序列，不阻塞引擎线程，同样后台结算。真实 `EngineWorker` 的流式/取消/慢客户端与 `Engine.cancel`（释放 KV blocks 与 adapter 槽位）由 `tests/test_worker.py` 直接覆盖。流中途引擎异常会输出 SSE error 事件后跟 `[DONE]`，并记 `status=failed`。
- **限流与配额（Redis Lua 单脚本原子）**：请求进入时按 `prompt_tokens + max_tokens` 预扣；RPM 滑动窗口、TPM 令牌桶按 60s 窗口/速率补充、月度配额按月计数；结束时按实际 `prompt+completion` 结算（多退少补，只扣一次），并在异常/取消路径调用 refund/abort；启动时回收超过 TTL 的孤儿 reservation 并退款；月度计数可从 `usage_records` 重建。超限返回 429 `quota_exceeded` + `Retry-After`；Redis 不可用时 fail-closed 返回 503 `quota_backend_unavailable`，拒绝可通过 `loraserve_http_requests_total{status="429"|"503"}` 观测。
- **用量与幂等**：`usage_records` 以 `request_id` 唯一约束幂等写入；`GET /v1/usage`（inference scope，强制带租户）与 `GET /admin/usage`（admin scope，可跨租户/按 `tenant` 分组）支持 `from/to/group_by=day|adapter|tenant`；`client_request_id` 非流式响应重放、流式 SSE 响应重放、进行中请求返回 409、失败后清理幂等记录可重试；跨租户隔离。
- **可观测性**：`GET /metrics` 输出 Prometheus 文本格式（HTTP 请求数/耗时、推理请求数与 token、`loraserve_redis_up`/`loraserve_db_up`/`loraserve_engine_running` 状态、引擎 KV blocks/序列数、worker 完成/取消/失败与 token 计数）；`GET /readyz` 聚合 DB、Redis 与引擎线程探活，任一不可用返回 503 并给出各项状态。

说明：Redis 不可用时配额与限流按 fail-closed 返回 503；测试中通过注入 BrokenRedis 覆盖该分支。

## M5：训练控制面、数据集与评测门禁

环境：同 M4B（Windows 原生 `.venv` + WSL2 Docker 中的 Postgres 16 / Redis 7；测试库 `loraserve_test`，每个用例清空）。本机 `.venv` 有 torch 2.6.0+cu124、transformers，但**未安装 peft / bitsandbytes / datasets**，因此未在本机执行真实 GPU QLoRA 训练；worker 全链路用 fake 训练/评测脚本（成功、失败、慢训练被取消、评测崩溃、缺失 adapter 产物）覆盖，训练/评测真实入口 `training/train_lora.py`、`training/evaluate_lora.py` 需在装齐 GPU 依赖的环境复验。

```bash
# 后端测试与 lint
./.venv/Scripts/python.exe -m pytest tests/server -q
./.venv/Scripts/python.exe -m ruff check engine/server tests/server tests/test_worker.py

# 全量测试
./.venv/Scripts/python.exe -m pytest -q
```

结果：

- `tests/server`：**98 passed**（在 M4B 的 79 项基础上新增 `test_m5.py` 19 项）。
- `tests/test_worker.py`：**5 passed**；全量 `pytest`：**191 passed, 7 skipped in 40.61s**（7 个 skip 为既有的 GPU/Triton 用例）。
- `ruff check engine/server tests/server tests/test_worker.py`：`All checks passed!`（仓库中 `engine/kernels/sgmv.py`、`engine/model/lora.py`、`engine/model/runner.py`、`engine/types.py` 尚有 21 条既有 lint 告警，本阶段未触碰）。

覆盖内容：

- **数据集**：`POST /v1/datasets` 以 multipart 上传 JSONL（`name`、`format=sft|dpo|tool_call`、`file`），按格式逐行校验并统计样本数，计算 sha256 后落盘到 `LORASERVE_DATASETS_DIR`（默认 `datasets/`，按 dataset_id 存文件）；超过 `LORASERVE_MAX_DATASET_BYTES`（默认 50MB）返回 413 `dataset_too_large`；非法 name/format 400、非法 JSONL 400 `invalid_dataset`；需要 control scope，跨租户数据集不可见；`GET /v1/datasets` 返回本租户列表。
- **训练任务与队列**：`POST /v1/fine_tuning/jobs` 校验 `adapter_name` 格式、`dataset_id` 归属、`base_model`（缺省取服务 `model_name`）、`hyperparams` 白名单与范围（rank 1–64、lora_alpha 1–128、lora_dropout 0–0.5、epochs 0.01–20、learning_rate 1e-6–0.1、batch_size 1–64、max_seq_len 8–8192、seed uint32）；`client_token` 幂等重复提交返回同一任务 HTTP 200；`GET /v1/fine_tuning/jobs`（`status`、`limit`）、`GET /v1/fine_tuning/jobs/{id}`、`POST /v1/fine_tuning/jobs/{id}/cancel`（终态 409 `job_not_cancellable`）；`GET /admin/jobs` 可跨租户过滤。
- **worker（`engine.server.training_worker`，`--once` 可单任务运行）**：`SELECT ... FOR UPDATE SKIP LOCKED` 领取 `QUEUED` 任务并递增 `attempts`、记录 `worker_id`/lease/心跳；每 `LORASERVE_TRAINING_HEARTBEAT_INTERVAL` 续租；超过 `LORASERVE_TRAINING_LEASE_SECONDS`（默认 30s）无心跳的 `RUNNING` 任务被回收，`attempts` 未超 `LORASERVE_MAX_TRAINING_ATTEMPTS`（默认 3）则重新排队，否则 `FAILED`；领取/回收都通过 attempt/fencing 校验（旧 worker 的迟到写入被拒绝）；取消置 `cancel_requested`，worker 轮询到后在任务边界终止整个子进程树（Windows `taskkill /F /T`，POSIX 进程组 kill），任务转 `CANCELLED`，保留临时目录清理。
- **训练与评测子进程**：训练 spec JSON 交给 `training/train_lora.py`，进度写 progress 文件并同步到任务 `progress`；成功后登记 adapter（若未存在则创建 `PENDING_EVAL` 记录，artifact 路径指向输出目录），随后自动调用评测：`training/evaluate_lora.py` 在指定数据集上计算 loss/score，结果写 `eval_runs`（含 `metrics.score`、`passed`、`dataset_id`、`run_id`），score ≥ `LORASERVE_EVAL_THRESHOLD`（默认 0.5）则 adapter 置 `ACTIVE` 并可由推理 API 按 `adapter_name` 调用，否则 `REJECTED`；训练失败/评测崩溃/缺少 adapter 产物都会使任务 `FAILED`（可重试）并记录错误；`POST /v1/adapters/{id}/evaluate` 可对指定数据集手动重跑评测（需 control scope 且 adapter/dataset 归属本租户）。
- **上线门禁与版本**：`POST /v1/adapters/{id}/activate` 只接受已通过评测（`eval_runs.passed=true`）的 adapter，否则 409；`GET /v1/adapters/{id}/evaluations` 返回真实评测历史（M4A 时为空列表）；训练产出 adapter 的版本/状态流转 `PENDING_EVAL → ACTIVE | REJECTED` 与 `POST /v1/adapters` 注册的版本共用同一张 `adapters` 表。
- **可观测性**：`/metrics` 新增 `loraserve_training_jobs{status=...}`（按状态计数）与 `loraserve_training_worker_heartbeat_lag_seconds`（运行中任务的最大心跳滞后秒数，无 RUNNING 任务时省略样本）；`/readyz`、`/admin/audit` 记录 `dataset.upload`、`training_job.create`、`training_job.cancel`、`adapter.evaluate` 等审计事件。
- **跨平台子进程实现**：Windows 上 psycopg 的异步访问要求 `WindowsSelectorEventLoopPolicy`，该事件循环不支持 `asyncio.create_subprocess_exec`（`NotImplementedError`），因此 worker 统一改用 `subprocess.Popen` + `asyncio.to_thread` 轮询 `proc.wait(timeout=poll_interval)`（`TimeoutExpired` 视为仍在运行），取消/超时/心跳丢失时在 `timeout` 内调用 `_terminate_process` 杀进程树；`tests/test_worker.py` 的慢客户端用例也在修复后稳定通过（用 `max_model_len=256` 时需要 ≥128 个 KV block，否则引擎按 OOM 报错；消费端每 50ms 取一次才能稳定触发 size-1 token 队列溢出）。

说明：以上 M5 结果基于 fake 训练/评测脚本与真实 Postgres/Redis；未验证 GPU 上的真实 QLoRA 训练收敛、PEFT 权重导出格式与 `training/evaluate_lora.py` 的真实 loss 打分（代码已按 `training/dataset.py` 的 sft/dpo/tool_call 解析实现，但依赖 peft/bitsandbytes 的部分需在 GPU 环境安装后复跑）。

---

## M6：运维 CLI、配额对账重建、只读运维面板与 API 压测

环境同 M4B/M5：Windows 11 + `.venv`（Python 3.12），Postgres 16（Docker，测试库 `loraserve_test`），Redis（db 15 用于测试），fake worker / fake 训练脚本；本轮未在真实 GPU 服务上跑压测。

执行命令：

```bash
./.venv/Scripts/python.exe -m pytest tests/server -q
./.venv/Scripts/python.exe -m pytest tests/test_api_load.py -q
./.venv/Scripts/python.exe -m pytest -q
./.venv/Scripts/python.exe -m ruff check engine/server/cli.py engine/server/reconcile.py engine/server/quota.py engine/server/db.py engine/server/api.py engine/server/static tests/server/test_m6.py tests/test_api_load.py benchmarks/api_load.py
```

测试结果：`tests/server` **109 passed in 31.00s**（M5 的 98 项 + `test_m6.py` 11 项），`tests/test_api_load.py` **4 passed in 0.35s**，全量 `pytest` **206 passed, 7 skipped in 49.55s**（7 个 skip 为既有 GPU/Triton 用例）；M6 新增/改动文件 `ruff check` 全部通过（仓库其余既有 GPU 代码的 lint 告警未在本轮处理）。

本轮交付的新增模块：

- `engine/server/reconcile.py`：`reconcile_month(db, quota, *, now=None, fix=False) -> ReconcileReport`（数据结构 `TenantQuotaCheck`/`ReconcileReport`）；租户集合覆盖租户表、DB 当月用量租户、Redis 当月计数租户、有在途 reservation 的租户；`expected = DB usage_records 当月合计 + 未结算 reservation 合计`；`--fix` 通过 Lua CAS 修复，CLI 在修复数 > 0 时写 `cli.quota.reconcile` 审计。
- `engine/server/cli.py`：`python -m engine.server.cli` 子命令 `tenants / tenant-create / keys / key-create / key-revoke / quota-set / usage / jobs / reconcile-quotas / audit / ping / migrate`；JSON stdout、错误 JSON stderr、退出码 2；`key-create` 明文 key 只输出一次；检测到 `LORASERVE_API_KEY_PEPPER` 为占位默认值时在 stderr 警告。
- `engine/server/static/admin.html`：`GET /admin/ui` 只读运维面板（`Cache-Control: no-store`，无写操作，key 仅存 `sessionStorage`，DOM 用 `textContent`）。
- `benchmarks/api_load.py`：并发压测脚本（流式/非流式，TTFT/延迟分位数、吞吐、错误分类，JSON 报告不回显 key，全失败 exit 1）。
- `quota.py` M6：懒重建时把当月未结算 reservation 叠加进重建值，再 `SET NX` 后进入预扣；新增 `outstanding_reservations()`（汇总 `ls:resv:*` 为 `{(tenant_id, month): tokens}`）、`snapshot_monthly_usage(month)`（扫描 `ls:usage:*:<month>` 得到 Redis 当月各租户计数）、`cas_monthly_usage(tenant_id, expected, value)`（Lua 脚本 `_CAS_USAGE_SCRIPT`，仅当当前值仍等于 `expected` 才写入）。
- `db.py` M6：新增 `list_api_keys(tenant_id=None)`（只返回 key 元数据，不含 hash/明文，供 CLI `keys`）与 `usage_totals_by_tenant(start, end)`（对账用的租户维度当月合计）；CLI/对账的其余数据访问复用 M5 已有查询。

M6 测试覆盖：

- **对账与重建**（5 项）：漂移检测与契约字段；`--fix` CAS 修复后再次对账无漂移；在途 reservation 计入 expected 且修复后结算不重复扣减；Redis 存在未知租户（ghost）时报告并修复归零；配额懒重建保留在途 reservation（两个租户交错 settle 后计数正确）。
- **CLI**（4 项）：tenant/key/quota/usage/jobs/revoke/audit 全流程，CLI 新签发的 key 能直接调用 API，被 revoke 的 key 返回 401，写操作留下 `cli.*` 审计且 `actor_key_id=NULL`；`reconcile-quotas --fix` 命令及二次运行不重复写审计；`ping` 与输入错误（未知 scope、缺失 quota 参数、`from>to`）的错误信息与退出码；`main` 经环境变量读取配置，成功 JSON 走 stdout、错误 JSON 走 stderr、退出码 0/2。
- **只读面板**（1 项）：`/admin/ui` 无需鉴权、`text/html`、`Cache-Control: no-store`，页面包含各只读 API、key placeholder、`sessionStorage` 且不含 `localStorage`/`DELETE`/`PATCH`。
- **Redis 丢失恢复**（1 项）：通过真实 API 请求扣减后 `flushdb`，配额收紧到已用量，下一次请求被重建后的计数拒绝（429 `quota_exceeded`），且不会重复调用引擎；`ls:usage` 计数等于 DB 用量。
- **压测脚本**（4 项）：分位数/汇总辅助函数；MockTransport 流式 SSE（首个 content 记录 TTFT、usage chunk 统计 token、请求路径/鉴权/body 校验）；非流式 429/500 错误分类；SSE `error` 事件与空流错误文本。

说明与边界：

- 管理 CLI 与只读面板未做真实浏览器端到端验证（面板仅经路由/HTML 断言），管理员 key 的输入与前端调用逻辑基于 `fetch` + 既有 `/admin/*` 接口。
- `benchmarks/api_load.py` 的并发与 SSE 解析逻辑用 `httpx.MockTransport` 覆盖，未对本机真实 GPU 推理进程产出吞吐/TTFT 数字；真实测量需在 GPU 环境启动 API 后按 README 命令运行。
- 对账 `--fix` 采用 CAS（若期间发生 reserve/settle 使当前值偏离快照则放弃本次修复并报告 `ok=false`），可安全重跑，不会覆盖并发扣减。

---

## 补强：真实 QLoRA 训练、adapter 懒加载与 WSL2 端到端

环境：Windows 11 + WSL2 Ubuntu 22.04，GPU RTX 4060 Laptop 8GB（CUDA 12.4），torch 2.6.0+cu124 / peft 0.22.0 / transformers 5.27.1 / bitsandbytes 0.51.0；模型 `Qwen2.5-0.5B-Instruct`，离线运行（`HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0`）；Postgres 16 + Redis 在 WSL2 本机。

### 1. 真实 LoRA 评测（`training/build_demo_dataset.py` 生成 200 条电商客服工单 JSON 标注数据，160 训练 / 40 留出）

```bash
# 数据生成（确定性，seed=42）
python -m training.build_demo_dataset --output data/demo_support_sft.jsonl --size 200
# QLoRA 训练（rank=8, alpha=16, lr=2e-4, epoch=2, batch=4, max_seq_len=512, 4bit NF4）
python -m training.train_lora --data data/demo_support_sft.jsonl --output data/runs/demo_support_qlora/adapter
# 评测（base 与 adapter 各跑一次）
python -m training.evaluate_lora --adapter base --data data/demo_support_sft.jsonl --output data/runs/demo_support_qlora/base_eval.json
python -m training.evaluate_lora --adapter data/runs/demo_support_qlora/adapter --data data/demo_support_sft.jsonl --output data/runs/demo_support_qlora/adapter_eval.json
```

| 模型 | eval_loss | perplexity | held-out score | 是否通过阈值 0.5 |
| --- | --- | --- | --- | --- |
| base（Qwen2.5-0.5B-Instruct） | 1.9596 | 7.0967 | 0.1409 | 否 |
| demo_support_qlora（rank=8，80 步，约 33s 训练） | 0.0225 | 1.0227 | 0.9778 | 是 |

训练终态 `train_loss=0.2597`（160 样本，80 步，`train_runtime_minutes=0.554`）。评测分数定义为 `score = exp(-eval_loss) = 1 / perplexity`（见 `training/evaluate_lora.py::compute_score`），`score >= LORASERVE_EVAL_THRESHOLD`（默认 0.5）即通过。

### 2. 真实 adapter 多 LoRA parity（`benchmarks/lora_check.py`）

```bash
python benchmarks/lora_check.py --adapter-a data/runs/demo_support_qlora/adapter --adapter-b data/runs/demo_support_qlora/adapter \
  --backend reference   # 以及默认 backend=triton（--skip-throughput）
```

- Triton SGMV 路径与参考 PyTorch 路径均为 **3/4** 匹配（`prompt[0]/prompt[2]/prompt[3]` 一致，`prompt[1]` 不一致）。
- 对不一致项做逐层排查：`prompt[1]` 在 prefix 17 token 后首次分叉，前 16 个位置 logits 完全一致；分叉点 fp16 下 top-1 与 top-2 logits **完全相等**（`102169: 15.594, 100751: 15.594`，舍入打平），fp32 合并权重下 top-1 为 `100751`，与引擎（无合并、在线 LoRA 计算）top-1 一致——即差异来源于 fp16 平局取 argmax 顺序，而非常规数值误差。`--backend reference` 同样是 3/4，说明 Triton kernel 没有额外精度退化。
- 样例自检（`lora_check.py --samples`）在 4 个 prompt 上：adapter 槽位分配 `a/ b/ none/ a` 正确，adapter 输出相对 base 改变 3/4。

### 3. 真实端到端（API + worker + Postgres + Redis）

启动 API 服务（`python -m engine.server`，`LORA_BACKEND=reference`），另起 `python -m engine.server.training_worker --once`：

1. 上传 `data/demo_support_sft.jsonl`（名称 `demo_support_sft`，格式 `sft`）→ 201，`sample_count=200`。
2. 提交训练任务 `adapter_name=demo_support_qlora_e2e`，hyperparams：`rank=8, lora_alpha=16, lora_dropout=0.05, epochs=2, learning_rate=0.0002, batch_size=4, max_seq_len=512, seed=42`。
3. worker 真实执行 QLoRA 训练 + 评测并自动过门禁：任务 `SUCCEEDED`，`train_loss=0.2623`、`eval_loss=0.0279`、`score=0.9725`、`passed=true`、`steps=80`、`samples=160`、`held_out_samples=40`，从开始到完成约 71s（训练 0.765 分钟 + 评测）；adapter 自动置 `ACTIVE`，生成 `eval_runs` 记录。
4. 推理验证（真实引擎）：
   - 非流式 `model=demo_support_qlora_e2e` 返回 200（约 9.1s，prompt 62 / completion 96 tokens）；`model=base` 返回 200（37 completion tokens）。
   - 流式 `"stream": true, "include_usage": true` 返回 200（约 6.3s，83 行 SSE 事件），`usage` 正常出现在最终 chunk。
   - 训练后新上线的 adapter 在服务未重启时即可被 `adapter_name` 调用——验证了下面的懒加载修复。

### 4. 修复：训练后上线 adapter 的懒加载

原实现只在 API 启动时预加载当时已 `ACTIVE` 的 adapter；训练 worker 在另一个进程写入的新 adapter 推理时会找不到（400/失败），必须先重启服务。修复后：

- `AdapterPool.has_adapter(adapter_id)` 判断是否已加载。
- `Engine.ensure_adapter(path, *, adapter_id)`：已加载直接返回，否则 `load_adapter`。
- `EngineWorker.ensure_adapter(adapter_id, path)` 在引擎线程内调用。
- `/v1/chat/completions` 解析出 adapter 后先 `ensure_adapter`，加载失败返回 503 `adapter_unavailable`（`server_error`），且发生在配额预扣之前，不扣额度。
- 测试：`tests/server/test_m4b.py` 断言 adapter 路由触发 `ensure_adapter`，新增加载失败 503 用例；`tests/test_engine_lora.py` 覆盖 `ensure_adapter` 幂等；全量 `pytest` 通过。

顺带修复：`finish_training_job` 成功时同时写 `training_jobs.adapter_id`（旧列）与 `result_adapter_id`，使任务查询响应里的 `adapter_id` 不再为 `null`；`tests/server/test_m5.py` 已加断言。

### 5. 产物与边界

- 真实训练/评测产物在 `data/runs/`（已加入 `.gitignore`，含 adapter 配置、tokenizer、`metrics.json`、eval 结果与日志）；端到端证据在 `e2e_data/`（已忽略）。
- 训练/评测均在 8GB 显存内完成（4bit QLoRA + max_seq_len 512）；端到端推理 `LORA_BACKEND=reference`（非 Triton），Triton 路径由 `lora_check` 单独验证为与参考路径同精度（见第 2 节）。
