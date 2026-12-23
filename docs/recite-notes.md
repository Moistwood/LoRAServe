# LoRAServe 面试背诵稿（精简版）

> 用途：先背每节的【口述版】，正文只记加粗关键词和数字。已删掉面试很少深挖的内容（kernel 实现、张量形状、脚本细节等）。
> 面试主线：**第 1、3、4、5、6、8、9、10 节**；第 2、11 节知道大意即可；第 12 节挑 2～3 个讲。
> 数字来源：`docs/results.md`；结构化问答见 `docs/interview-notes.md`。

## 0. 十个词（看懂即可）

1. **token / 自回归**：文本切成 token 编号；模型每次预测下一个 token，再把它接到输入后面继续预测。
2. **prefill / decode**：一次读完整段 prompt 叫 prefill（并行算得多、GPU 利用率高）；之后每次只生成 1 个 token 叫 decode（瓶颈是反复搬运模型权重）。
3. **Attention / Q/K/V**：每个 token 生成 Q、K、V；当前 token 用 Q 与前面 token 的 K 算相关性，再对 V 加权求和，因果掩码保证不看未来。
4. **KV Cache**：前面 token 的 K、V 只算一次并缓存，后续 decode 直接复用；显存随序列长度线性增长，是 8GB 卡上的主要瓶颈。
5. **TTFT / 吞吐 / 延迟**：首 token 时间 / 每秒生成 token 数 / 整条请求耗时。batch 越大吞吐越高，但单个请求等得更久。
6. **连续批处理**：每个 step 重新组 batch；已结束的请求退出，等待队列的请求马上补位，替代“等最慢的才算完”的静态批处理。
7. **LoRA / QLoRA**：冻结 base 权重，只训练低秩矩阵 A、B；QLoRA 再把 base 权重用 4bit NF4 加载，省显存。
8. **SSE**：一个长连接里持续推 `data: ...` 文本块，适合流式返回。
9. **Redis + Lua**：把“检查 + 修改 + 记录”写成一个 Lua 脚本，Redis 单线程执行，保证原子性。
10. **幂等 / 租约 / fencing**：同一请求重复提交只生效一次；租约是带期限的任务工牌，过期可被接管；fencing 给每次领取递增编号，数据库只接受当前编号的写入，防止旧 worker 覆盖新结果。

## 1. 一句话定位与结果（必背）

**定位**：在 8GB 单卡（RTX 4060 Laptop）上，用 PyTorch 从零实现的**多租户 LLM 推理与 LoRA 微调平台**；模型 Qwen2.5-0.5B-Instruct，不依赖 vLLM / HF `generate()` 做核心。

**四层结构**
- **推理引擎**：Paged KV Cache、连续批处理、chunked prefill、抢占重算，PyTorch 手写前向。
- **多 LoRA**：共享 base，多个 adapter 按需加载进固定槽位，同一 batch 混合计算（Triton SGMV）。
- **多租户后端**：FastAPI + PostgreSQL + Redis，OpenAI 兼容接口、流式/非流式、鉴权、配额、幂等、指标。
- **训练平台**：数据集上传 → 训练队列 → 子进程 QLoRA → 留出集评测门禁 → adapter 上线。

**四个必记结果**
- 连续批处理：16 请求 × 32 token，**35.92 → 179.90 tok/s（5.01×）**；代价：TTFT 29.01 → 96.46ms，中位延迟 869 → 2846ms。
- 多 LoRA：base **166.95** / A+B+base 混合 **117.80** / 按 adapter 串行 **78.64 tok/s**；混合比串行 **1.50×**，是纯 base 的 **0.71×**。
- 真实 QLoRA：200 条工单（160 训练 / 40 留出），训练 80 步约 33 秒；留出集 **score 0.1409 → 0.9778**；经 API 端到端约 71 秒，评测 score 0.9725。
- 测试：**215 passed、7 skipped**（7 个 GPU/Triton 用例在 WSL2 跑通），`tests/server` 111 项。

> **口述版**：LoRAServe 是我在 RTX 4060 8GB 上做的单卡多租户 LoRA 推理与微调平台，基于 Qwen2.5-0.5B，用 PyTorch 从零写推理引擎。分四层：分页 KV Cache + 连续批处理的引擎、基于 AdapterPool 和 Triton SGMV 的多 LoRA 批处理、FastAPI + PostgreSQL + Redis 的多租户后端、QLoRA 训练与评测门禁。结果：连续批处理 35.92 → 179.90 tok/s（5.01×，延迟上升）；多 LoRA 混合比串行快 1.50×；留出集 score 0.1409 → 0.9778；215 个测试通过。

## 2. 模型执行与数值对齐（只理解）

- 用 PyTorch 按 Qwen2 结构手写前向（RMSNorm、RoPE、GQA、SwiGLU）；prefill、chunked prefill、decode 用同一个展平的 `ForwardBatch` 统一处理，采样支持 greedy / temperature / top-p / seed。
- 正确性验证两层：
  1. **tiny 随机 Qwen2** 与 HF `generate` greedy 逐 token 对齐，覆盖 `block_size=1`、跨块、碎片化块表——随机权重能放大实现错误。
  2. **真实模型**：3 个 prompt × 16 token 全部逐 token 一致。
- **踩坑**：HF `generation_config` 默认 `repetition_penalty=1.1`，我的引擎没做惩罚，导致“看似没对齐”；验收脚本显式设成 1.0 后完全一致。教训：对比实现前先对齐超参数和配置。

> **口述版**：模型侧我用 PyTorch 手写了 Qwen2 的 forward，用统一 batch 表示同时支持 prefill、chunked prefill 和 decode，采样支持 greedy/温度/top-p。正确性先在 tiny 随机 Qwen2 上与 HF greedy 逐 token 对齐，覆盖 block_size=1、跨块、碎片块表；真实模型 3 个 prompt × 16 token 全对齐。中间踩过 repetition_penalty 默认 1.1 的坑，把脚本设成 1.0 才对上。

## 3. 分页 KV Cache（必背）

- **问题**：每条请求长度未知，按最大长度预留连续显存既浪费又产生碎片。
- **做法**：把 KV 切成固定大小的块（**block_size=16**）；`BlockManager` 管理空闲块和每个块的 **ref_count**；每条序列用 **block_table** 把逻辑块映射到物理块；token 位置用 `pos // 16` 和 `pos % 16` 定位。
- **生命周期**：按需分配、结束/取消时释放；`fork` 复制块表并把 `ref_count +1`，归零才回收（为将来 prefix caching 打基础）。
- **失败处理**：分配前先检查空闲块是否足够，不够直接报 `OutOfMemoryError`（API 映射 503），不改到一半；测试结束断言 `num_used_blocks == 0`。
- **边界**：只实现了块级 fork，**没有做基于块哈希的自动 prefix caching**。

> **口述版**：8GB 卡上最大的瓶颈是 KV 显存。我按操作系统分页的思路把 KV 切成每块 16 个 token，BlockManager 维护空闲块和引用计数，每条序列用 block_table 做逻辑块到物理块的映射；按需分配、释放，fork 时共享前缀并加引用计数；分配前先检查、失败回滚，测试后断言无泄漏。项目实现了 fork，但没做自动前缀缓存。

## 4. 连续批处理、chunked prefill 与抢占（必背）

- **为什么快**：16 路 decode 合进一次前向，模型权重只读一遍，吞吐从 **35.92 → 179.90 tok/s（5.01×）**；代价是 TTFT 和延迟升高（共享 batch），可以调小 batch 换低延迟。
- **调度三阶段**（每个 step）：
  1. **decode**：running 中正在生成的序列各生成 1 个 token（优先，保证不被饿死）。
  2. **chunked prefill**：用剩余 token 预算继续跑没读完的长 prompt。
  3. **准入 waiting**：按 `(priority, arrival_time, seq_id)` 取新请求；预算受 `max_num_batched_tokens` 和 `max_num_seqs` 限制。
- **chunked prefill**：长 prompt 分多步 prefill，避免一步算太久拖高其他请求延迟；代价是该请求 TTFT 变差。
- **抢占**：KV 块不够时抢占低优先级序列——释放 KV、放回 waiting、`num_computed_tokens=0`，之后**重新 prefill**。选重算而不是 swap：0.5B 重算便宜、实现简单；大模型/超长序列可能更适合 swap。
- **线程模型**：Engine 只在**专属线程**执行 step；FastAPI 通过 `EngineWorker` 的队列提交/取消/取状态，避免直接加锁和调度状态混乱。

> **口述版**：连续批处理每个 step 重新组 batch：先给 running 的序列各 decode 1 个 token，再用剩余预算跑 chunked prefill，最后按优先级和到达时间准入新请求，受 token 预算和 max_num_seqs 限制。KV 不够就抢占低优先级序列，释放 KV、放回 waiting、清零已算长度，之后重算；因为 0.5B 重算便宜，没有做 swap。16 路 decode 合并让吞吐从 35.92 到 179.90 tok/s（5.01×），代价是 TTFT 29 → 96ms、延迟 869 → 2846ms。Engine 只在专属线程跑 step，API 通过队列提交命令。

## 5. 多 LoRA 与 Triton SGMV（理解思路即可，不考 kernel 实现）

- **LoRA**：冻结 `W_base`，训练低秩 A、B，`W_eff = W_base + (alpha/rank)·B·A`；推理不合并权重，直接算 `base_out + scale·(x·A^T)·B^T`，一个 base 服务多个 adapter，省显存。
- **QLoRA**：推理侧 base 仍是 fp16；4bit NF4 只用于训练时加载 base。
- **AdapterPool**：GPU 固定槽位（`max_loras=8`），小 rank 零填充成固定 shape；按需加载、引用计数、LRU 驱逐空闲槽位，槽满返回 503。
- **SGMV 的动机**：一个 batch 里混着不同 adapter 的 token，逐个 adapter 循环会产生很多小矩阵乘和 kernel launch；SGMV 按 token 的 slot 分组，**一次 kernel 算完所有 adapter 的 delta**，再累加回 base 输出。项目保留 PyTorch 参考实现做单测和对比。
- **结果**：base 166.95 / 混合 117.80 / 串行 78.64 tok/s；混合比串行 **1.50×**、比纯 base **0.71×**（开销来自路由和额外矩阵乘）。
- **精度**：真实 PEFT adapter 逐 token 对齐 **3/4**；剩下 1 条是 fp16 下 top1/top2 打平（都是 15.594），fp32 和参考实现也一致，不是 Triton 的额外误差。

> **口述版**：LoRA 冻结 base，只训练低秩 A、B，推理时算 `base_out + scale·(x·A^T)·B^T`，多个 adapter 共享一份 base；AdapterPool 用固定槽位、引用计数和 LRU 管理。SGMV 解决的是混合 batch 里不同 adapter 的 token 分组计算问题：按 slot 把 token 分组，一次 kernel 算完全部 delta，避免很多小矩阵乘；同时保留 PyTorch 参考实现。结果是混合批 117.80 tok/s，比串行快 1.50×、是纯 base 的 0.71×。精度对齐 3/4，剩下一条是 fp16 平局，不是实现错误。

## 6. 一次请求的完整路径（必背）

1. **鉴权**：`Authorization: Bearer ls_<prefix>.<secret>`；按 prefix 查 `api_keys`，校验 key、租户状态和 scope（inference）。
2. **请求号**：解析或生成 `X-Request-Id`，所有响应、错误、日志都带它。
3. **校验**：FastAPI/Pydantic 校验 body（model、messages、temperature、top_p、max_tokens、stop、seed、stream、client_request_id 等）；错误统一 `{"error": {message, type, code, request_id}}`。
4. **编码与长度检查**：chat template + tokenizer 得到 prompt；超 `max_model_len`（默认 4096）返回 400；`effective_max = min(max_tokens 或 256, 剩余长度)`。
5. **解析模型/adapter**：base 直接走；adapter 名匹配自己租户的 active adapter，调用 `ensure_adapter` 懒加载（放在配额预扣前，加载失败不白扣额度）。
6. **幂等**：带 `client_request_id` 时检查：已完成 → 回放响应（`x-idempotent-replay: true`）；处理中 → 409；否则占位继续。
7. **预扣配额**：`reserve_tokens = prompt_len + effective_max`；Redis Lua 原子完成 RPM/TPM/月度检查并预扣；失败返回 429 并撤销幂等占位；Redis 故障 503。
8. **提交引擎**：生成 `exec_id`，`engine_worker.submit(...)`，等 future 返回。
9. **结算与落账**：解码文本、组装 OpenAI 兼容响应和 usage；`settle(exec_id, 实际 tokens)` 多退少补；写 `usage_records`；保存幂等记录。
- **流式**：前 8 步相同，结果通过 SSE 推回，结束时结算。
- **错误码**：400 参数/上下文、401 鉴权、403 scope、404 不存在（跨租户也返回 404）、409 幂等进行中、429 限流/配额、502/503 引擎/OOM/池满/Redis 不可用。

> **口述版**：请求进来先做 Bearer Key 哈希鉴权和 scope 检查，生成 request_id，校验 body；把 messages 编码成 token，检查上下文长度并算最大输出；按 model 找到 base 或自己的 adapter 并懒加载；带 client_request_id 的做幂等占位；按 prompt + 最大输出在 Redis Lua 里原子预扣 RPM/TPM/月度配额；然后提交到引擎线程，拿结果解码、组装响应；最后按实际 token 结算、写 usage 和幂等记录。流式只是把结果用 SSE 推回，在结束时结算。

## 7. SSE、stop、取消与背压（必背）

- **SSE 格式**：`Content-Type: text/event-stream`，每条 `data: <JSON>\n\n`；内容为 `chat.completion.chunk`（首块带 role，最后带 finish_reason），带 `stream_options.include_usage` 时补 usage 块，以 `data: [DONE]` 结束。
- **增量解码**：每次把已生成的全部 token 解码成完整文本，只发送比上次新增的后缀，避免单个 token 解码丢空格。
- **stop 过滤**：用 `StopSequenceFilter` 缓冲“可能是 stop 前缀”的尾部，命中就截断并且不发送 stop 本身，同时 cancel 引擎。
- **取消来源**：stop 命中、客户端断开（轮询 `is_disconnected`）、慢客户端（有界队列满，抛 `SlowClientError`）。取消只是设置取消标志，引擎在 **step 边界**生效并释放 KV 块。
- **断开后的结算**：后台 detached finalize 继续消费完剩余事件，只计数不发送，按实际生成数结算配额并写账单，避免留下永远不结算的预扣。

> **口述版**：流式用 SSE 发 OpenAI 兼容的 chunk，首块带 role、末块 finish_reason，可选 usage 块，最后 [DONE]。文本每次全量 decode 后只发新增后缀。stop 用过滤器把可能构成 stop 前缀的尾部先扣住，命中就截断并取消，不把 stop 返回给用户。取消有三种：stop、客户端断开、慢客户端队列满；引擎在 step 边界取消并释放 KV。客户端断开后用后台任务消费完剩余事件并按实际 token 结算，保证账目正确。

## 8. 鉴权、多租户与安全（必背）

- **API Key**：形式 `ls_<prefix>.<secret>`，明文只显示一次；库里只存加 pepper 的 SHA-256 哈希和前缀；鉴权时校验 key 与租户均为 ACTIVE。
- **三个 scope**：`inference`（推理/查用量）、`control`（数据集、任务、adapter）、`admin`（租户、Key、配额、审计）；缺权限 403。
- **租户隔离**：业务表都带 `tenant_id`，查询强制按租户过滤；跨租户资源统一返回 404（不泄露是否存在）；唯一名用 `UNIQUE(tenant_id, name)`；配额和 Redis key 按租户隔离。
- **审计**：关键管理动作写 `audit_events`。
- **安全细节**：密钥来自环境变量、错误不回显堆栈；演示客户端 Key 只放 sessionStorage；`/metrics` 假设内网暴露。

> **口述版**：每个租户有自己的 Key、配额、数据集、adapter 和账单。Key 是 `ls_prefix.secret`，只存加 pepper 的 SHA-256 哈希，明文创建时展示一次；鉴权同时校验 key、租户状态和 scope（inference/control/admin）。所有业务表带 tenant_id，查询强制隔离，跨租户统一 404；管理动作写审计。这样数据库泄露也不能直接冒充用户。

## 9. 配额、幂等与对账（必背）

- **为什么预扣**：先按最坏情况（`prompt + 本次最大输出`）扣住，结束后按实际结算，避免并发超支或 GPU 白算。
- **三档限制**：RPM 用 Redis 有序集合（60 秒滑动窗口）；TPM 用令牌桶；月度配额用租户+月份计数器。任一为 0 表示不启用。
- **为什么用 Lua**：检查、扣减、写预扣记录必须原子；项目用 `_RESERVE_SCRIPT` / `_SETTLE_SCRIPT`，结算幂等（同一 `request_id` 只生效一次）。
- **Redis 不可用**：fail-closed 返回 503，不放行；代价是可用性单点。
- **计数重建与对账**：Redis 只是缓存，PostgreSQL `usage_records` 是真相源；计数缺失时按“当月实际用量 + 在途预扣”重建；`reconcile --fix` 用 CAS 修漂移。每次请求无论成功失败/流式/断开都写 usage 账单。
- **幂等**：Redis 记录 `in_progress` / `done`；进行中重复请求 409，完成后回放响应；失败删除记录允许重试。边界：不校验重放请求的 body 是否一致，需要客户端保证 id 对应同一请求。

> **口述版**：计费是“先预扣、后结算、可对账”。预扣量是 prompt 加本次最大输出，在一个 Redis Lua 脚本里原子完成 RPM 滑动窗口、TPM 令牌桶、月度配额检查和预扣；结束后按实际 token 多退少补，结算本身幂等。Redis 出错就 fail-closed 返回 503。月度计数丢了会从 Postgres 的 usage_records 重建并加上在途预扣，另有 reconcile 命令用 CAS 修漂移。幂等用 client_request_id 记录进行中/完成，进行中返回 409，完成回放响应，失败删除。

## 10. 训练平台（只背主线，实现细节不用抠）

- **数据集**：`POST /v1/datasets` 上传 JSONL，支持 sft / dpo / tool_call；流式读取、大小限制（默认 50MB）、逐行校验、算 sha256，按租户隔离保存。
- **训练队列**：状态存 PostgreSQL 的 `training_jobs`。worker 用 `FOR UPDATE SKIP LOCKED` 原子认领 QUEUED 任务；`attempts+1`；租约（默认 30 秒）+ 10 秒心跳；所有更新带 `expected_attempts` 做 fencing；最多 3 次，失败重排/超限 FAILED。
- **取消**：API 只置 `cancel_requested`；运行中的 worker 轮询到后杀掉进程树（Windows `taskkill /F /T`，POSIX `killpg`）。
- **QLoRA**：4bit NF4 加载 base，LoRA rank=8、alpha=16、2 epoch、batch 4、lr 2e-4、seed=42；200 条按 seed 切 160 训练 / 40 留出。
- **评测门禁**：留出集 masked next-token loss 换算 `score = exp(-loss) = 1/perplexity`；阈值 0.5，过了才 ACTIVE，否则 REJECTED；激活接口还会再检查最近评测 passed。
- **懒加载**：按 adapter 名称请求推理时 `ensure_adapter`，把磁盘/CPU 的 adapter 装进空闲槽位；没重启服务也能用新训练的 adapter；放在配额预扣之前。
- **Windows 坑**：psycopg 需要 SelectorEventLoop，而 asyncio 子进程在 Windows 需要 ProactorEventLoop，所以用 `subprocess.Popen` + `asyncio.to_thread` 启动/等待子进程。
- **结果**：训练 80 步约 33 秒，train_loss 0.2597；留出集 base score 0.1409 → adapter 0.9778；API 端到端约 71 秒，score 0.9725。**数据是模板生成的 200 条合成客服工单，不是真实业务数据**，要主动说明。

> **口述版**：训练平台是“上传数据 → 队列 → QLoRA 训练 → 评测门禁 → 懒加载上线”。数据集是 50MB 内的 JSONL（sft/dpo/tool_call），校验后落盘。任务存在 Postgres，worker 用 FOR UPDATE SKIP LOCKED 认领，attempts+1、租约加心跳、写入带 fencing，取消时杀进程树。训练用 4bit QLoRA，rank 8，200 条切 160/40；评测用留出集 loss 换算 score=exp(-loss)，阈值 0.5，过了才 ACTIVE，激活再校验。推理按 adapter 名懒加载，新 adapter 免重启。Windows 下用 Popen+to_thread 规避事件循环限制。真实结果是 score 0.1409 → 0.9778，训练 80 步约 33 秒。

## 11. 可观测性、测试与压测（知道有什么即可）

- **指标**：自己写的轻量 `/metrics`（Prometheus 文本格式）：HTTP 请求数/延迟、推理请求与 token、Redis/DB 是否可用、引擎 running/waiting 与 KV 块使用量、训练任务状态与 worker 心跳。
- **健康检查**：`/healthz` 进程存活；`/readyz` 检查数据库、Redis、引擎 worker，异常返回 503。
- **日志/排障**：每个请求有 `x-request-id` 贯穿错误和日志。
- **运维工具**：CLI 管租户/Key/配额/用量/任务/对账/审计；`/admin/ui` 只读面板；`/client` 演示客户端。
- **测试**：引擎单测（BlockManager、调度、采样、tiny 模型对齐、多 LoRA）；API 用真实 PostgreSQL + Redis 测 Lua、事务、SSE、取消、结算；训练 worker 测租约/取消/重试/门禁；**215 passed、7 skipped**（GPU 用例在 WSL2 跑通）。
- **压测**：数字见第 1 节；对比 HF `generate()` 单请求基线约 36.82 tok/s、TTFT 37.30ms、峰值显存 970.91MB。

> **口述版**：可观测性有自写的轻量 Prometheus 指标（HTTP、推理、依赖健康、引擎 KV 和队列、训练任务心跳）、/healthz 和 /readyz、贯穿请求的 x-request-id，以及运维 CLI、只读 admin 面板和演示客户端。测试用真实 Postgres 和 Redis 覆盖配额 Lua、租约、SSE、取消、门禁，共 215 passed、7 个 GPU 用例 skip。压测就是前面那几组数字。

## 12. 踩坑、边界与改进（挑重点讲）

**踩坑（讲 2～3 个就够）**
1. **repetition_penalty 假不一致**：HF 默认 1.1，脚本设 1.0 后对齐。
2. **fp16 平局**：真实 adapter 对齐 3/4，第 17 个位置 top1/top2 同为 15.594；fp32 和 reference 路径同样 3/4，说明不是 Triton 实现错误。教训：用高精度和参考实现区分“舍入平局”和“逻辑 bug”。
3. **Windows 异步子进程**：SelectorEventLoop 不支持 asyncio 子进程 → 改用 Popen + to_thread + taskkill/killpg。
4. **慢客户端测试 flaky**：给足 KV 块、队列设为 1、消费端明显更慢，路径才稳定触发。
5. **训练完的 adapter 不重启用不了**：改成按模型名懒加载，并放在配额预扣前。
6. **配额不能只放 Redis**：Redis 重启会让“额度复活”，所以以 Postgres 为真相源重建并支持对账。

**主动说清的边界**
- 单机单卡、单进程引擎；模型只支持 Qwen2 系列、只做文本对话；没有张量并行/多 GPU/分布式。
- 没有自动 prefix caching（只有块级 fork）；抢占是重算，没有 swap；KV 是 fp16；没有 KV 量化、投机解码、CUDA Graph。
- 多 LoRA 固定 8 个槽位、固定 rank；推理侧没有 4bit。
- 评测 score 是 loss 代理指标，不是人工/业务评估；训练数据是合成数据。
- 幂等回放不校验 body；幂等记录在 Redis，丢失会失效。
- `/metrics` 无鉴权（内网假设）；admin 面板只读；数据/adapter 在本机文件系统；没有 CI；训练队列是轮询加锁，不是 MQ / LISTEN-NOTIFY。
- stop 匹配是字符串级，不是 token 级；慢客户端直接结束流并后台结算，不保证浏览器收到错误事件。

**如果继续优化（记 3 个）**
1. 推理侧前缀缓存：block 哈希索引 + LRU 驱逐。
2. CUDA Graph / 更融合的 kernel，降低 decode 的 launch 开销。
3. 训练队列加通知机制、补 CI/GPU 测试、监控面板与链路追踪。

**只问三句话时**
- 做了什么：单卡 8GB 上从零实现 LLM 推理引擎（分页 KV、连续批处理、chunked prefill、抢占）和多 LoRA 混合批处理，外加 FastAPI 多租户服务和 QLoRA 训练评测门禁。
- 效果：连续批处理 35.92 → 179.90 tok/s（5.01×）；多 LoRA 混合 1.50×；QLoRA score 0.1409 → 0.9778；215 passed。
- 难点：KV 分页与调度一致性、多 LoRA 混合计算与数值对齐、配额/幂等原子性与对账、训练任务租约与 fencing、Windows 异步子进程兼容。
