# LoRAServe 全文背诵稿（详细易懂版）

> 怎么用这份稿子：第 0 节是“先修词表”，读到后面卡住就回来看这里；第 1～12 节按项目的因果链一路讲下来，每一节都是先讲“人话”——这个概念到底在解决什么问题、用类比说清楚，再讲“本项目怎么做”——用了什么结构、什么数字、踩了什么坑，最后给一段【口述背诵版】，是面试时可以直接说出口的完整段落。数字来自 `docs/results.md`，更偏检索的结构化卡片见 `docs/interview-notes.md`。

## 0. 读前速通：先看懂这 10 个词

1. **token 与自回归生成**：模型不直接读写文字，而是先把文本切成一个个 token（可以理解为字或词的一部分），每个 token 对应词表里的一个编号。生成时模型每次只预测“下一个 token 是谁”，把这个 token 接回输入再预测下一个，所以叫“自回归”。
2. **prefill（预填充）与 decode（解码）**：请求刚进来时，模型把整段 prompt 一次读进去、算出每个位置的中间结果，这一步叫 prefill；之后每生成一个新 token，都要做一次只处理 1 个 token 的前向计算，这一步叫 decode。prefill 一次算很多 token，GPU 算得快；decode 一次只算 1 个 token，大部分时间在搬运模型权重，GPU 很闲。
3. **Attention（注意力）与 Q/K/V**：输入里的每个 token 会分别乘三个矩阵，得到 Q（我要找什么）、K（我能提供什么）、V（我的内容是什么）。当前 token 用 Q 和前面所有 token 的 K 做点积算相关性，再按相关性加权求和 V。模型生成第 N 个 token 时只能看到前 N-1 个和它自己，不能偷看后面的 token，这就是“因果掩码”（causal mask）。
4. **KV Cache**：因为生成时前面的 token 不会变，它们的 K 和 V 算一次就可以存起来，后面每步直接取，不用重算。这块缓存就叫 KV Cache，它随序列长度线性增长，是 8GB 显卡上最大的显存消耗。
5. **TTFT、吞吐与延迟**：TTFT（Time To First Token）是从请求发出到收到第一个 token 的时间；吞吐是每秒生成多少 token（tok/s）；端到端延迟是整个请求从开始到结束的时间。三者经常互相冲突：把更多请求塞进一个 batch，吞吐上升，但每个请求要等别人一起算，TTFT 和延迟变差。
6. **连续批处理（continuous batching）**：传统静态批处理是“凑一批请求一起算，等最慢的那个结束才接下一批”；连续批处理是“每一步都重新组一次 batch，谁结束了马上把空位让给排队的请求”，像公交车每到一站都重新上下客。
7. **LoRA 与 QLoRA**：LoRA 冻结原模型大权重，只训练两个小矩阵 A、B 作为权重的低秩修正，显存和可训练参数都小很多，一个 base 模型可以挂多个 LoRA；QLoRA 再把冻结的 base 权重压成 4bit（NF4），让 8GB 显卡也能微调。
8. **SSE（Server-Sent Events）**：普通的 HTTP 请求是“服务器算完一次性返回整个响应”；SSE 是服务器保持连接不断，把一条条 `data: ...` 文本小块持续推给浏览器，适合流式输出。
9. **Redis + Lua 原子操作**：限流、扣配额都要先“读当前值 → 判断够不够 → 写回新值”。如果多个请求并发执行这三步，就会互相覆盖（竞态）。Redis 是单线程执行命令的，把这一整段读改写写进一个 Lua 脚本后，脚本执行期间不会插入别的命令，这就是“原子”。
10. **幂等、租约与 fencing**：幂等指同一个请求重复提交只生效一次（比如同一个 `client_request_id` 不会重复扣费、重复生成）；租约是 worker 领任务时拿到的“有期限的工牌”，要续期，过期别人可以接手；fencing 是给每次领取分配递增的尝试编号 `attempts`
11. ，数据库只接受“编号仍然匹配”的写入，防止已被接管的旧 worker 迟到的结果覆盖新结果。

---

## 1. 一句话定位与结果

**先讲人话。** LoRAServe 是一个“自己搭的 LLM 服务平台”，目标硬件是一块 8GB 显存的笔记本显卡（RTX 4060 Laptop），模型是 Qwen2.5-0.5B-Instruct。它没有用 vLLM、Hugging Face `generate()` 这类现成方案来当核心，而是用 PyTorch 自己写了一个推理引擎，让多条请求能一起跑在 GPU 上；又在上面做了多 LoRA 支持，让多个客户各自的小微调模型共享同一份 base 权重；再往外是 FastAPI 后端（鉴权、流式、限流、配额、幂等）和一个训练平台（上传数据 → 提交训练 → 评测 → 上线 → 推理）。

**四层结构。**

- **推理引擎层**：把用户请求变成 token 序列，管理 GPU 上的 KV 缓存，做连续批处理、chunked prefill、显存不够时的抢占重算，最后采样出 token。
- **多 LoRA 层**：一个 base 权重常驻显存，多个 adapter（LoRA 微调产物）按需加载到固定槽位，在同一个 batch 里混着算；核心是 `AdapterPool` 和 Triton 写的 SGMV kernel。
- **多租户后端层**：FastAPI + PostgreSQL 16 + Redis 7，提供 OpenAI 兼容的 `/v1/chat/completions`（流式/非流式）、API Key 鉴权和租户隔离、Redis Lua 原子配额、请求幂等、错误信封、Prometheus 指标和演示客户端。
- **训练平台层**：数据集上传与校验、训练任务队列（PostgreSQL `FOR UPDATE SKIP LOCKED` 抢占 + 租约 + 心跳 + attempts fencing）、子进程执行 QLoRA 训练、留出集自动评测、门禁通过才允许激活 adapter。

**四个核心结果，要张口就能说。**

- 连续批处理：16 条请求 × 32 token 的测试里，串行只有 **35.92 tok/s**，连续批处理达到 **179.90 tok/s**，提升 **5.01 倍**；代价是 TTFT 从 29.01ms 升到 96.46ms、中位请求延迟从 869.09ms 升到 2846ms。
- 多 LoRA：同一批请求下，纯 base 是 **166.95 tok/s**，A/B/base 混合批是 **117.80 tok/s**，按 adapter 串行是 **78.64 tok/s**；混合批比串行快 **1.50 倍**，比纯 base 慢（是 base 的 0.71 倍），慢出来的部分是多 LoRA 路由和额外矩阵乘的开销。
- 真实 QLoRA：200 条合成电商客服工单，160 条训练、40 条留出；80 步约 33 秒；留出集 `score` 从 base 的 **0.1409** 提升到 adapter 的 **0.9778**。
- 测试：全量 pytest 目前 **215 passed、7 skipped**（7 个跳过的是 GPU/Triton 用例，在 WSL2 里单独跑通）；`tests/server` 111 项。

> **口述背诵版：** LoRAServe 是我在单卡 RTX 4060 8GB 上做的多租户 LLM 推理与 LoRA 微调平台，模型是 Qwen2.5-0.5B，用 PyTorch 从零实现了推理引擎。它分四层：分页 KV Cache 和连续批处理为核心的自研引擎、基于 AdapterPool 和 Triton SGMV 的多 LoRA 异构批处理、FastAPI + PostgreSQL + Redis 的多租户后端、以及 QLoRA 训练和评测门禁组成的训练平台。结果是连续批处理把吞吐从 35.92 提到 179.90 tok/s（5.01 倍，代价是 TTFT 和延迟上升），多 LoRA 混合批比串行快 1.50 倍，真实 QLoRA 让留出集 score 从 0.1409 升到 0.9778，全量 215 个测试通过、7 个 GPU 用例跳过。

---

## 2. 模型执行与数值对齐

**先讲人话：模型是怎么算的。** 文本先被 tokenizer 变成 token 编号，再查表变成一串向量。Transformer 的每一层主要做两件事：一是注意力，让每个 token 去“看”前面的 token 并汇总信息；二是前馈网络（MLP），对每个 token 的向量做非线性变换。很多层叠起来，最后用一个线性层把隐状态映射到词表大小，得到“下一个 token 的概率分布”，再从里面选一个 token。选法可以是每次都选概率最大的（greedy，结果确定），也可以按概率随机采样（temperature / top-p）。

**本项目里的模型长什么样。** 我没有直接调用 HF 的模型类来做前向，而是按 Qwen2.5 的结构用 PyTorch 手写了前向计算，包含四个关键部件：

- **RMSNorm**：每层开头对向量做归一化，让数值稳定，训练和推理都不容易爆。
- **RoPE（旋转位置编码）**：把位置信息用旋转的方式融进 Q 和 K 里，让注意力能感知 token 的先后顺序；每个 token 有自己的绝对位置 `position`。
- **GQA（分组查询注意力）**：Q 的头数多于 K/V 的头数，多个 Q 头共享同一组 K/V 头，KV 的显存占用因此变小；实现上 K/V 按 `num_heads // num_kv_heads` 这个比值复用。
- **SwiGLU**：前馈网络的一种激活结构，两个分支相乘，效果比普通 ReLU MLP 好。

**prefill 和 decode 怎么统一。** 一次前向可能同时在处理三种东西：新请求的整段 prompt（prefill）、被切块后还没读完的长 prompt 的下一段（chunked prefill）、以及正在逐 token 生成的请求（decode）。如果给每种情况写一套代码，会非常乱。所以我用一个 `ForwardBatch` 把所有 token 展平成一维：每个“运行中的序列”（run）记录自己在展平数组里的起点 `start`、本步包含的 token 数 `num_tokens`、每个 token 的位置 `positions`、KV 块表 `block_tables`、序列总长度 `seq_lens`、以及这个序列用的 adapter 槽位 `adapter_slot`。一次 forward 时，按这些信息构造出 `position_ids` 和一张带因果掩码的注意力 mask；mask 能同时表达 prefill（整段下三角）、chunked prefill（只看自己之前的历史和本块内的前面 token）和 decode（1 个 token 看全部历史）三种形状。这样调度器给什么 batch，模型就一次算完什么 batch。

**采样。** `sample_token` 支持 greedy（取概率最大的 token）、temperature（把 logits 除以温度：温度高分布更平、更随机，温度低更尖、更确定）和 top-p（只在累计概率达到 p 的最小 token 集合里采样），并且支持 seed，用来复现实验。greedy 用于对齐测试：只要数值完全一致，每一步选出的 token 必须完全一样。

**怎么证明“自己写的模型算对了”。** 分两层验证：

1. **tiny 随机 Qwen2 模型**：随机初始化一个很小的 Qwen2，和 HF `generate` 在 greedy 模式下逐 token 对比。用随机权重是因为它便宜、能跑很多组，而且出现的任何差异都一定是实现 bug 而不是精度巧合。专门覆盖了三种边界情况：`block_size=1`（每个 token 单独一块，最容易暴露块索引错误）、生成跨过多个块、以及空闲块碎片化后的分配与回收。
2. **真实模型**：用 `benchmarks/parity_check.py` 跑 3 个 prompt、每个生成 16 个 token，结果全部逐 token 一致。

**踩过的坑：repetition_penalty。** Qwen2.5 的 `generation_config` 默认带了 `repetition_penalty=1.1`，即使用 `generate()` 的 greedy 解码，HF 也会对重复出现过 token 的概率做惩罚；我的引擎没有这个惩罚，于是出现“模型明明对齐了，但两边输出不一样”的假不一致。验收脚本显式把这个参数设为 1.0 后，逐 token 完全对齐。这个坑的教训是：对比两个实现时，先确保超参数和配置完全一致，再怀疑代码。

> **口述背诵版：** 模型侧我按 Qwen2.5 的结构用 PyTorch 手写了 forward，包含 RMSNorm、RoPE、GQA 和 SwiGLU。为了同时支持 prefill、chunked prefill 和 decode，我用 token 展平的 ForwardBatch，每个序列带位置、块表、长度和 adapter 槽位，构造统一的因果 mask。采样支持 greedy、temperature、top-p 和 seed。正确性分两层：在 tiny 随机 Qwen2 上和 HF greedy 逐 token 对齐，覆盖 block_size=1、跨块和碎片化块表；真实模型用 3 个 prompt × 16 token 全部对齐。中间踩过 repetition_penalty 默认 1.1 导致的假不一致，把验收脚本显式设为 1.0 后才对齐。

---

## 3. 分页 KV Cache 与 BlockManager

**先讲人话：为什么需要缓存，为什么需要分页。** 生成第 N 个 token 时，模型要计算它和前面所有 token 的注意力；前面每个 token 都有 K 和 V。如果每一步都重算前面所有 token 的 K/V，计算量会随长度平方增长。因为因果注意力下前面 token 的 K/V 不再变化，所以把它们存下来，每步只算新 token 的 K/V、然后从缓存里读旧的，这就是 KV Cache。问题是每条请求的最终长度事先不知道：如果一上来就按最大长度 `max_seq_len` 给每条序列预留一段连续显存，短请求会浪费大量显存，长请求又可能和别的请求产生碎片，最后明明总空闲显存够、却没有一块足够大的连续空间。

**分页的类比。** 就像操作系统给进程分配内存：进程看到的是一段连续地址，物理内存却被切成固定大小的页，靠一张页表映射。LoRAServe 也把 KV 缓存切成固定大小的块（默认 `block_size=16`，即一个块放 16 个 token 的 K 和 V），由 `BlockManager` 统一管理空闲块和引用计数。

**BlockManager 管什么。**

- **物理布局**：所有块的 KV 放在一个大张量里，形状是 `[num_blocks, block_size, num_kv_heads, head_dim]`：第一维是物理块号，第二维是块内第几个 token，后两维是该 token 的 K/V 分量。默认 `num_gpu_blocks=1024`、`block_size=16`，也就是最多 16384 个 token 的 KV 槽位（实际可容纳序列数受 `max_model_len` 和 `max_num_seqs` 约束）。
- **逻辑块到物理块**：每条序列维护一个 `block_table`（块表），第 i 个逻辑块记录它落在哪块物理块上。序列的第 `pos` 个 token 落在逻辑块 `pos // block_size`、块内偏移 `pos % block_size`；写入时按这个规则查表写入。注意力计算时，按块表把需要的 K/V 汇集出来（物理上不连续，但计算时用块表索引），所以物理块可以打乱、可以按需分配。
- **按需分配、用完归还**：序列第一个 token 进来时才分配块；随着生成长度增加，块用完再分配下一个；序列结束或取消时 `free` 所有块。块不够时有一个前置检查：计算还没满足的 token 需要多少个新块，在真正修改任何状态之前先判断空闲块够不够；不够就直接报错返回，已分配的一并回滚，避免“改到一半失败”留下脏状态。测试里每个用例结束后会断言 `num_used_blocks == 0`，证明没有泄漏。
- **fork 与前缀共享**：`fork` 可以复制一份块表并让对应的物理块 `ref_count += 1`，这样两条序列可以共享同一段前缀的 KV；`ref_count` 归零时物理块才真正回收。这为将来做前缀缓存打好了基础，但要注意：项目里只实现了“块级 fork”，**并没有实现基于块哈希的自动 prefix caching**（也就是自动识别相同 system prompt 并复用 KV），这是要主动说明的边界。
- **块大小的权衡**：块越小，块表越长（每条序列要记更多块号），但内部碎片越少（一个序列最后一块最多浪费 `block_size-1` 个 token 的槽位）；块越大则块表短、内部碎片多。16 是一个折中。

**OOM 的语义。** 如果单条序列需要的块数超过 GPU 总块数，或者抢占也无法腾出足够块，就抛 `OutOfMemoryError`，后端把它映射成 HTTP 503，而不是让进程崩掉。

> **口述背诵版：** KV Cache 是 8GB 卡上的首要瓶颈：按最大长度预先给每条序列分配连续显存既浪费又容易产生碎片。我参考分页内存的思想把 KV 切成固定 16 个 token 的块，BlockManager 维护空闲块和每个块的 ref_count，每条序列用 block_table 把逻辑块映射到物理块，token 位置用 `pos // 16` 和 `pos % 16` 定位，注意力按块表读取；块按需分配、用完归还，fork 时复制块表并增加引用计数实现前缀共享，引用计数归零才回收。OOM 检查放在修改状态之前，失败就回滚，测试结束后断言占用块数为零。需要说明的是项目实现了块级 fork，但没有做基于块哈希的自动 prefix caching。

---

## 4. 连续批处理、chunked prefill 与抢占

**先讲人话：为什么吞吐能提升。** 单条请求做 decode 时，每生成 1 个 token 都要把整个模型的权重从显存读一遍，GPU 的计算单元大部分时间在等内存搬运，利用率很低。如果把多条请求的 decode 合并到一次前向里，模型权重只需读一次，却同时为 16 个 token 各算一步，算力利用率和显存带宽利用率都上去了，所以总吞吐能翻好几倍。传统做法叫静态批处理：凑一批请求，一起算到最慢的那条结束才换下一批；问题是先结束的请求占着位置空转、新请求也只能干等。**连续批处理**换成“每一个 step 都重新组 batch”：上一步谁完成了就移出，空出来的名额立刻从等待队列里补新请求。

**调度器 `Scheduler.schedule()` 的三阶段。** 引擎每一步（一次 `step()`）都会调用一次 `schedule()`，决定这一步到底算哪些 token、各算几个：

1. **Phase 1：decode。** running 集合里已经进入逐 token 生成阶段的序列，按优先级排序，每条在这一步生成 1 个 token。这一步优先级最高，保证“已经在生成的请求”不会被新来的长 prompt 饿死。
2. **Phase 2：chunked prefill。** running 里还有一些序列是“prompt 太长、上一轮只算了一部分”的，它们用本步剩余的 token 预算继续算下一段 chunk，直到 prompt 全部读完。
3. **Phase 3：准入 waiting。** 按 `(priority, arrival_time, seq_id)` 排序从等待队列里取新请求。因为一个请求的 prompt 可能很长，准入时要一次性判断“整段 prompt 需要多少块”（`full_blocks`），只有空闲块够、且本步 token 预算和 `max_num_seqs` 名额都允许，才把它放进 running；否则跳过它看下一个更小的请求（或者等下一步）。这里的两个预算参数是 `max_num_batched_tokens`（这一步最多算多少个 token）和 `max_num_seqs`（最多同时跑多少条序列）。

**chunked prefill 解决什么问题。** 假设新请求的 prompt 有 2000 个 token，如果一步内把它全部 prefill，这一步的前向会非常久，正在 decode 的其他请求都被卡住，尾延迟飙升。chunked prefill 把它切成多段，每段最多占多少 token 由剩余预算决定，与 decode 交错执行，单步时长可控；代价是这个长 prompt 自己要多等几步才能开始吐第一个 token，TTFT 变差。这就是“用长请求的 TTFT 换整体尾延迟”。

**显存不够时怎么办：抢占与重算。** 随着序列变长，KV 块可能不够用。这时调度器会从 running 里挑低优先级的序列“抢占”（preempt）：释放它占用的所有 KV 块、把它放回 waiting 队列、把它的 `num_computed_tokens` 清零。之后它能再次被准入时，需要从 prompt 开始重新 prefill（因为它已经生成的那部分 token 也可以拼回 prompt 一起重算），然后用重算出的 KV 继续生成。另一种方案叫 swap：把被抢占序列的 KV 拷到 CPU 内存，回来时再拷回 GPU。LoRAServe 选了重算，因为模型只有 0.5B，prefill 重算的代价小，实现也简单、不易出错；生产环境大模型或超长序列可能更适合 swap 或两者结合。如果一条序列本身需要的块就超过 GPU 全部块数，重算也救不了，直接抛 `OutOfMemoryError`，API 返回 503。

**为什么是 5.01 倍，代价是什么。** 结果数字：16 请求 × 32 token，串行 35.92 tok/s，连续批处理 179.90 tok/s。原因是 16 路 decode 合并进一次前向，权重只读一遍，GPU 利用率大幅提高。代价是：新请求的 prefill 要排在 decode 之后，且每个请求都要等其他请求一起算（共享 batch），所以 TTFT 从 29.01ms 升到 96.46ms、端到端延迟从 869.09ms 升到 2846ms。可以通过 `max_num_seqs`、`max_num_batched_tokens` 调小 batch 来换更低的延迟，这是吞吐和延迟的取舍。

**线程模型。** GPU 引擎不是线程安全地到处调用：`Engine` 只在它专属的一个线程里执行 `step()`；FastAPI 的请求线程/协程不直接调用 Engine，而是把命令（提交请求、取消、加载 adapter、取状态）放进 `EngineWorker` 的 `queue.Queue`，由引擎线程按顺序处理，结果再通过 future 或线程安全回调交回事件循环。这样避免了锁住整个 Engine，也保证了每一步调度状态一致。

> **口述背诵版：** 连续批处理是每个 step 重新组 batch，调度器分三阶段：先给 running 里正在 decode 的序列各生成 1 个 token；再用剩余 token 预算继续处理 running 里没读完的 chunked prefill；最后按 `(priority, arrival_time, seq_id)` 从 waiting 里准入新请求，预算受 `max_num_batched_tokens` 和 `max_num_seqs` 限制。KV 块不够时抢占低优先级序列：释放 KV、放回 waiting、`num_computed_tokens` 清零，之后重新 prefill；选重算而不是 swap，是因为 0.5B 重算便宜且实现简单。16 路 decode 合并进一次前向，权重只读一次，吞吐从 35.92 到 179.90 tok/s（5.01 倍），代价是 TTFT 29ms→96ms、延迟 869ms→2846ms；可以调小 batch 换低延迟。Engine 只在专属线程里执行 step，API 通过 EngineWorker 的队列提交命令。

---

## 5. 多 LoRA 与 Triton SGMV

**先讲人话：LoRA 是什么。** 全量微调要把模型的每个权重矩阵都更新一遍，比如一个 d×k 的大矩阵，参数量巨大，8GB 显存放不下训练状态。LoRA 的想法是：冻结原来的大权重 `W_base`，不直接改它，而是在旁边训练两个小矩阵 A 和 B，用它们的乘积来近似微调带来的增量 ΔW。因为秩 `rank` 远小于 d 和 k，A、B 很小，要训练的参数和优化器状态就少得多。数学上就是：

`W_eff = W_base + (alpha / rank) * B @ A`

其中 `scale = alpha / rank` 是一个缩放系数，`alpha` 控制增量影响的强度，`rank` 控制表达能力；推理时不用把 B@A 合并进 W_base，而是直接算 `base_out + scale * (x @ A^T) @ B^T`。这样 base 权重只存一份，多个 adapter 各自只存很小的 A、B，共享同一份 base。一个 base 模型可以给多个租户、多个版本提供不同的“微调人格”。QLoRA 则是在此基础上把冻结的 base 权重用 4bit NF4 量化加载，进一步降低显存占用，让 0.5B 模型能在 8GB 卡上训练。

**为什么不合并权重。** 最直观的做法是给每个 adapter 把 `W_base + delta` 合并成一个完整权重矩阵，但每来一个 adapter 就多一份完整的 0.5B 权重，显存要乘以 N，8GB 卡撑不住；所以本项目选择共享 base、在线计算 delta。

**加载与 AdapterPool（显存里的 adapter 槽位管理）。** 加载时只认 PEFT 的键名和 safetensors 文件，解析每个 LoRA 层的 `rank` 和 `alpha`，算出 `scale`；GPU 上有固定数量的槽位（默认 `max_loras=8`），把所有 adapter 的 A、B 放进固定 rank 的槽位里，rank 比槽位小的用零填充，这样 kernel 可以用固定 shape，不需要动态分支。`AdapterPool` 是一个状态机：CPU → LOADING → GPU_RESIDENT → EVICTING → CPU。CPU 侧用 `pin_memory`（锁页内存，H2D 拷贝更快），H2D/D2H 拷贝放在独立的 CUDA copy stream 上，用 event 和计算流同步，不阻塞计算流。每条序列在推理时 acquire 对应 adapter（引用计数 +1），结束时 release（-1）；`evict_idle()` 在空闲（`ref_count == 0`）的槽位里按 LRU 驱逐回 CPU；槽位满了就先驱逐空闲槽，还是装不下就抛 `AdapterPoolFullError`，API 映射成 503 `adapter_pool_full`。

**执行层：base 输出 + delta。** 线性层被包装成 `MultiLoRALinear`：先用 cuBLAS 算 base 输出 `x @ W_base^T`；再算 LoRA delta，只对带有 adapter 槽位的 token 计算，slot 为 -1 的 token（纯 base 请求）不参与 delta。delta 的参考实现是 PyTorch 循环：遍历每个 adapter 槽位，取出属于它的 token，算 `scale * (x @ A^T) @ B^T`，再用 `index_add_` 累加回 base 输出。

**Triton SGMV：为什么不能逐个 adapter 循环。** 一个 batch 里可能混着来自不同 adapter 的 token（比如 A 的 3 个 token、B 的 5 个 token、base 的 4 个 token）。如果逐个 adapter 循环计算，每个 adapter 的 token 子集都很小，会切出很多个小矩阵乘、很多次 kernel launch，GPU 利用率低，连续批处理的好处被抵消。SGMV 的思路是：先把 batch 里所有 token 按 `slot_id` 分组，启动一个 kernel，grid 是 `(segment, output_tile)`；每个 program 负责一个 adapter 分组的一段 token 和一个输出 tile，在 kernel 内部按分组偏移从对应槽位取 A、B 的重量，一次 kernel 就把所有 adapter 的 delta 都算完，再累加到 base_out。因为 rank 固定，A/B 的形状是固定的，kernel 不需要处理动态 rank。项目同时保留 PyTorch 参考实现（`--backend reference` 和单测使用），Triton 路径与参考实现对比验证。结果：4 条混合请求（a/b/base/a）全部 match，base 请求与基线一致、adapter 请求相对 base 确实有变化；吞吐 base 166.95、混合批 117.80、按 adapter 串行 78.64 tok/s，混合批是串行的 1.50 倍、是纯 base 的 0.71 倍，多出来的开销来自路由和额外的矩阵乘。

**精度问题要分清两类。** 第一类是合成 adapter 的测试：权重幅度取 0.05 时，fp16 下“把 B@A 合并进 base 再算”的参考结果和“在线算 LoRA delta”的引擎结果全部分叉；但换 fp32 后，两者的 logits 最大差只有 2.67e-5，说明不是算法错，而是 fp16 舍入把靠近 argmax 的 logits 推过了边界。把合成幅度降到更接近真实训练的 0.005 后，fp16 下逐 token 一致。第二类是真实训练出来的 adapter：parity 是 3/4（4 个 prompt 里有 3 个逐 token 一致，1 个分叉）。逐层排查发现前 16 个位置的 logits 完全一致，到第 17 个位置，fp16 下 top1 和 top2 的 logit 打平（都是 15.594，对应 token 102169 与 100751），极小误差让 argmax 选了另一个；fp32 下“合并权重”的 top1 与引擎在线计算的 top1 一致，`reference` 路径同样是 3/4，说明不是 Triton kernel 带来的额外误差，而是浮点平局。这个经验是：遇到 parity 不一致，要先用高精度和参考实现把“实现误差”和“浮点舍入并列”分开。

> **口述背诵版：** LoRA 冻结 base 权重，只训练两个低秩矩阵 A、B，`W_eff = W_base + (alpha/rank)·B·A`，推理时算 `base_out + scale·(x·A^T)·B^T`。多个 adapter 共享一份 base，每个 adapter 只占很小显存；AdapterPool 用固定数量槽位管理状态（CPU/GPU）、pin_memory、独立 copy stream、引用计数和 LRU 驱逐，槽位满返回 503。执行层先算 base GEMM，再用 Triton 写的 SGMV kernel 按 token 的 slot 分组，一次 kernel 算完所有 adapter 的 delta，避免逐 adapter 循环产生很多小 GEMM；同时保留 PyTorch 参考实现做单测和对比。结果 base 166.95、混合 117.80、串行 78.64 tok/s，混合比串行 1.50 倍、比纯 base 0.71 倍。真实 adapter parity 是 3/4，原因是 fp16 下 top1/top2 平局（都是 15.594），fp32 和参考实现都与引擎一致，不是 Triton 误差。

---

## 6. 一次请求的完整路径

**先讲人话：一个请求从进门到出门要过几道关。** 客户端带着 API Key 发来一段聊天消息，服务器要先确认“你是谁、有没有权限”，再确认“消息格式对不对、长度超没超”，然后决定“用哪个模型”，接着“先把配额扣住”，再把活交给 GPU 引擎，等它边算边把 token 吐回来；算完以后按实际用量“多退少补”，写一条账单，最后把响应封装成 OpenAI 兼容的格式返回，并带上一个 `x-request-id` 方便排查。

**非流式请求的步骤。**

1. **鉴权**：从 `Authorization: Bearer ls_xxx.yyy` 中取出 API Key，计算哈希后查 `api_keys` 表，确认 key 有效、没被吊销、所属租户状态正常，并且 key 的 scopes 里包含 `inference`。把结果封装成 `AuthContext(tenant_id, api_key_id, scopes)` 挂在 request 上。
2. **请求号**：中间件解析客户端传来的 `X-Request-Id`（如果没有就生成 uuid），写进 `request.state.request_id`，所有响应和错误都回写这个头；错误消息里也带 `request_id`，排障时先问请求号。
3. **解析与校验**：FastAPI 按 `ChatCompletionRequest` 校验 body（`model`、`messages`、`temperature`、`top_p`、`max_tokens`、`stop`、`seed`、`stream`、`stream_options`、`client_request_id` 等）。参数非法或类型不对会返回 OpenAI 风格错误信封 `{"error": {"message", "type", "code", "request_id"}}`，而不是裸露的 422。
4. **把消息变成 token**：用模型的 chat template 把 messages 拼成 prompt，再 tokenize 成 token id 列表；同时算 `prompt_len`。判断 `prompt_len <= max_model_len`（默认 4096），如果 prompt 本身超了就 400 `context_length_exceeded`。再看剩余空间：`effective_max = min(请求的 max_tokens 或默认 256, max_model_len - prompt_len)`，如果剩余空间小于等于 0 也报 400。
5. **确定模型和 adapter**：`model` 如果是 base 模型名，直接走 base；如果和某个已注册 adapter 的 `adapter_name` 匹配，就取出它的 `adapter_id`，并调用 `ensure_adapter` 把 LoRA 权重加载进 `AdapterPool`。懒加载放在这里（而不是启动时全加载），好处是新训练出的 adapter 不重启就能用；而且放在配额预扣之前，加载失败（比如槽位满 503）就不会白扣配额。租户只能解析到自己租户的 adapter。
6. **幂等检查**：如果请求带了 `client_request_id`，用 `IdempotencyStore.begin(tenant_id, client_request_id)` 原子地检查/占位：如果已经有完成的记录，直接把缓存的响应体、状态码、媒体类型原样返回并带上 `x-idempotent-replay: true`；如果同一个 id 正在处理中，返回 409 `request_in_progress`；否则写入 `in_progress` 记录并继续。
7. **配额预扣**：取出该租户的 `monthly_token_limit`、`rpm_limit`、`tpm_limit`，设 `reserve_tokens = prompt_len + effective_max`（预估这次最多会用多少），调用 Redis Lua 的 reserve 原子完成“RPM 滑动窗口检查、TPM 令牌桶检查、月度配额检查、记录并预扣”四件事。任何一项不满足：限流返回 429 `rate_limit_exceeded` 并带 `Retry-After: 1`，月度配额不足返回 429 `quota_exceeded`；同时撤销幂等占位。Redis 本身不可用返回 503，并记录日志。
8. **提交引擎**：生成一个执行号 `exec_id`（用于记账和预扣记录），调用 `engine_worker.submit(...)` 把 prompt token id、adapter_id、采样参数交给引擎线程，等待 future 返回 `GenerationResult`。期间请求线程不占用 GPU，引擎线程按第 4 节的调度循环运行。
9. **后处理并结算**：拿到生成结果后解码出文本，按 `finish_reason`（stop / length）组装响应 `chat.completion`，`usage` 里写 prompt_tokens、completion_tokens、total_tokens；然后调用统一的 `_record_usage`：用 `settle(exec_id, actual_tokens)` 把预扣金额调整为实际 token 数（多扣的退回、少扣的补上），并向 PostgreSQL 的 `usage_records` 写一条账单（request_id、tenant_id、adapter_id、model、token 数、耗时分解 queue_ms/prefill_ms/decode_ms/total_ms、状态等）。最后如果带 `client_request_id`，把响应 JSON 存进幂等记录。

**流式请求与非流式的差异。** 前面 1～8 步相同；不同在于第 8 步提交后拿到的是一个事件流，API 用 SSE 把结果边收边发、再做第 9 步的结算，具体见第 7 节。

**错误怎么统一。** 所有错误都走 `error_response`，响应体是 OpenAI 风格的 `error` 对象，HTTP 状态码按类别区分：400 参数/上下文问题，401 未鉴权或 key 无效，403 scope 不够（`insufficient_scope`），404 资源不存在（跨租户资源也返回 404，不泄露“存在但无权”），409 幂等请求进行中，429 限流/配额不足，502/503 引擎异常、显存不足（OOM）、adapter 池满、Redis 不可用等。

> **口述背诵版：** 一个非流式请求依次经过：Bearer Key 哈希鉴权与 scope 检查 → 生成 x-request-id → 校验 OpenAI 兼容 body → chat template 编码并检查上下文长度、计算有效 max_tokens → 按 model 解析 base 或 adapter 并懒加载到 AdapterPool → client_request_id 幂等占位（完成则回放，处理中 409）→ 按 prompt+max_tokens 预扣，Redis Lua 原子做 RPM/TPM/月度配额检查 → EngineWorker 提交给引擎线程 → 拿结果解码、组装响应 → settle 多退少补并写 usage_records、完善幂等记录。流式前面相同，只是把结果通过 SSE 推回并在结束时结算。所有错误都返回带 request_id 的统一 error 信封。

---

## 7. SSE 流式、stop 序列、取消与背压

**先讲人话：为什么流式，以及为什么要小心。** 大模型生成一个完整回答可能要几秒到十几秒，如果服务器一直等到全部生成完才返回，用户会以为程序卡死。SSE 让服务器每生成一小块文本就立刻发一条 `data: {...}` 推给客户端，体验上像打字机。但流式带来三个工程问题：一是怎么在 SSE 格式里保持和 OpenAI 兼容；二是用户说“停”或者断网时，GPU 不能还在白白算；三是如果客户端太慢、读不过来，服务器不能因此被阻塞或者丢数据。

**SSE 的格式。** 响应头 `Content-Type: text/event-stream`，并加上 `Cache-Control: no-cache`、`Connection: keep-alive`、`X-Accel-Buffering: no`（告诉 nginx 之类不要缓冲）。每条事件是 `data: <一行 JSON>\n\n`。JSON 的结构与 OpenAI 的 `chat.completion.chunk` 一致：有 `id`、`object`、`created`、`model`，`choices[0].delta` 里放新增内容（第一个 chunk 的 delta 是 `{"role":"assistant","content":""}`），最后有一个 `finish_reason` 为 `stop` 或 `length` 的结束 chunk；如果请求带 `stream_options: {"include_usage": true}`，再补一个 `include_choices=False`、只带 `usage` 的 chunk。整条流以 `data: [DONE]\n\n` 结束。如果中途引擎报错，会发一个 `data: {"error": {...}}\n\n`，再结束。

**解码细节：为什么每次解码整段前缀。** 某些 tokenizer 对单个 token 单独解码会丢掉空格或把半个字解错（比如 BPE 词的一部分单独 decode 得不到前面的空格），正确的做法是把目前已生成的所有 token id 一起 decode 成完整文本，再和上一次已经发出的文本比较，只发送新增的后缀；项目里记录 `emitted_text` 和 `generated_ids_all` 就是干这个的，如果遇到特殊 tokenizer 导致新旧文本不构成前缀关系，就回退到单独解码新 token。

**stop 序列怎么处理。** 用户可能传 `stop: ["\n\n", "END"]`，希望模型一说出这些字符串就停止，并且不要把 stop 字符串本身返回给用户。问题是 stop 可能跨多个 chunk：这一块末尾是 `"EN"`，下一块开头才是 `"D"`，如果第一块立刻发出去就已经收不回来了。`StopSequenceFilter` 的做法是：维护一个缓冲区，每次进来新文本后先完整扫描有没有出现任何 stop 序列；如果有，就截断到最早出现的 stop 之前并标记 `stopped = true`；如果没有，就检查缓冲区末尾有多长的后缀是某个 stop 序列的前缀（proper prefix），把这段“可能刚开始形成 stop”的后缀留在缓冲区里推迟发送，其余安全前缀立刻发出。流结束时如果没命中 stop，再 `flush()` 把缓冲区里的内容发完。命中 stop 后会调用 `handle.cancel("stop")` 通知引擎不必再生成，`finish_reason` 记为 `stop`，计费按实际生成 token 数而不是原始计划。

**取消的三种来源。** 第一种是 stop 序列命中，上面说了；第二种是客户端断开（SSE 的读循环每 0.25 秒检查一次 `request.is_disconnected()`），断开后调用 `handle.cancel("client_disconnect")`；第三种是客户端太慢导致的背压：`EngineWorker` 给每条流一个容量有限的队列（`stream_queue_size`），引擎线程往队列里放 token 事件，如果队列满了就判定为 `SlowClientError`，发一个错误事件给 API，API 取消该请求并结束流。不管哪种取消，底层都是设置一个 `cancel` 事件；引擎调度器在每个 step 边界检查它，一旦发现立刻丢弃这条序列、释放它的 KV 块，不再为它做后续计算。**取消是在 step 边界生效的，不是瞬间中断 GPU 当前 kernel**，这保证了引擎状态一致。

**断开之后谁负责收尾。** 客户端断开了，但 GPU 可能已经多算了几个 token，配额不能按 0 算、也不能按预扣算。API 里有一个“detached finalize”机制：断开或慢客户端时，生成一个后台任务（`asyncio.create_task`），继续把 worker 的剩余事件消费完（跳过 tokens 只统计 token 数，等 `done` 或 `error`），拿到实际生成数后照常调用 `_record_usage` 做结算和写账单，并把幂等记录 abort 掉或按状态处理。这样客户端走了，账还是对的，也不会留下一笔永远不结算的预扣。

> **口述背诵版：** 流式用 SSE，`data: <JSON>\n\n` 推送 `chat.completion.chunk`，首块带 role，末块带 finish_reason，可选 usage 块，最后 `data: [DONE]`；响应头禁缓存、关代理缓冲。解码时每次把已生成 token 全量 decode 再发新增后缀，避免单个 token 解码丢空格。stop 序列用 StopSequenceFilter：缓冲可能构成 stop 前缀的末尾部分，命中就截断、不发送 stop 本身，并 cancel 引擎。取消来自 stop 命中、客户端断开（每 0.25s 检测 is_disconnected）和慢客户端（有界队列满触发 SlowClientError）。取消通过 cancel 事件在调度器 step 边界生效，并释放 KV 块；断开后由后台 detached finalize 继续消费事件，按实际生成 token 结算配额和写账单，保证账目正确。

---

## 8. 鉴权、多租户与安全

**先讲人话：多租户就是“一栋楼里很多家住户”。** 每个租户是一个独立的客户（比如一家公司），有自己的 API Key、数据集、训练出来的 adapter、用量配额和账单。平台既要保证“租户 A 看不到、用不了租户 B 的东西”，也要保证“服务器不存明文密钥，就算数据库泄露也不能直接冒充用户”。

**API Key 设计。** 管理员用 CLI 为租户创建 Key：`key-create --tenant-id ... --scopes inference`，明文形式是 `ls_<prefix>.<secret>`，其中前缀用于快速定位，secret 是随机生成的高熵字符串；**明文只在创建时显示一次**，数据库里只保存 `sha256(f"{pepper}:{raw_key}")` 的哈希和一个前缀/显示用信息，pepper 来自环境变量。鉴权时读取 Authorization 头里的 Bearer key，算出哈希去 `api_keys` 表查，验证 key 状态为 ACTIVE、所属租户也处于 ACTIVE，并且 `scopes` 包含该接口需要的权限。每次鉴权命中会更新 `last_used_at`（节流更新，避免每个请求都写库）。

**三个 scope 的职责。**

- `inference`：调用 `/v1/chat/completions`、查询自己的 `/v1/usage` 等推理侧操作。
- `control`：数据集上传/列表、创建/取消训练任务、查看 adapter、激活/停用 adapter、手动评测、模型列表。
- `admin`：管理租户、配额、创建/吊销 Key、查看所有租户的审计、用量、训练任务等管理操作。

也就是说，一个只拿 `inference` key 的推理客户端没法上传数据集或启动训练；管理员 key 可以管理平台。每个路由用 `require_scope("...")` 依赖声明所需权限，缺权限返回 403 `insufficient_scope`。

**租户隔离怎么落地。**

- 所有业务表（datasets、adapters、training_jobs、eval_runs、usage_records、api_keys）都有 `tenant_id`，所有查询都带 `WHERE tenant_id = %s`；取不到或不属于该租户时统一返回 404，不区分“不存在”和“不是你的”，避免通过错误差异探测别人的资源 id。
- 唯一的全局名（比如 adapter_name）用 `UNIQUE (tenant_id, name)` 约束，不同租户可以取同名 adapter，互不影响；`get_active_adapter` 等跨租户查找也只在需要的场景（如 admin 或内部 worker）按 id 进行。
- 账单和配额也按 tenant 分开：Redis key 都以租户 id 或租户+月份隔离，`usage_records` 查询固定带 `tenant_id`。
- 管理端的租户停用会连带拒绝其 key 的鉴权（鉴权时查租户状态）。

**审计。** 关键管理动作会写入 `audit_events`（谁、在什么时间、对哪个租户做了什么操作、附加信息），管理员可以在 `/admin/audit` 或 CLI `audit` 查到，方便追溯配额调整、Key 吊销、adapter 激活等敏感操作。

**其它安全细节。** 演示客户端把 API Key 存在浏览器的 sessionStorage，页面关闭即清；服务端不落盘明文 Key；数据库和 Redis 的连接信息来自环境变量；`/readyz` 会暴露依赖健康但不泄露密钥；错误信息里不回显堆栈；`/metrics` 按内网部署假设暴露，生产应放在网关/内网后面。

> **口述背诵版：** 平台是多租户的：每个租户有自己的 API Key、配额、数据集、adapter、任务和账单。Key 是 `ls_prefix.secret` 的形式，明文只显示一次，库里只存加 pepper 的 SHA-256 哈希和前缀，鉴权时查询验证 key 和租户都是 ACTIVE，并按 scope 区分 inference、control、admin 三类权限。所有业务表带 tenant_id、查询强制按租户过滤，跨租户访问统一 404，adapter 名在租户内唯一；管理动作写 audit_events。这样既隔离数据，也不在库里保存可直接使用的密钥。

---

## 9. 配额、限流、幂等与对账

**先讲人话：为什么要在“还没开始算”的时候先扣配额。** 如果等生成完了再按实际 token 扣额度，那么 100 个请求同时进来时，它们看到的都是“还剩很多额度”，可能一起超支；等算完再拒绝已经晚了，GPU 白算了。所以正确顺序是“先按最大可能消耗预扣，算完按实际多退少补”。同时，“每分钟最多多少请求”“每分钟最多多少 token”这类限流用来防滥用，和月度总配额不是一回事。

**三档限制与预扣公式。**

- **RPM（requests per minute）**：租户每分钟最多请求数。用 Redis 有序集合保存最近 60 秒内请求的时间戳，新请求来先删掉 60 秒前的记录，如果集合大小已经达到限制就拒绝（429 `rate_limit_exceeded`）。
- **TPM（tokens per minute）**：租户每分钟最多消耗的 token 数，用令牌桶实现：桶容量是 `tpm_limit`，按时间以每分钟 `tpm_limit` 个 token 的速率补充，最多补满一桶；请求需要的 token 数超过桶里当前可用量就拒绝。预扣时直接用 `reserve_tokens` 从桶里扣。
- **月度配额**：租户每月最多 token 数。计数器存在 Redis，按租户和月份分 key。预扣时检查 `已用 + reserve_tokens <= monthly_limit`，不满足返回 429 `quota_exceeded`。
- 三者中任一项配置为 0 表示不启用该限制；默认租户是每月 1,000,000 token、RPM 60、TPM 60,000。
- **预扣量** = `prompt_len + effective_max`，也就是输入全部算上、输出按本次请求允许的最大 token 数算，这是最坏情况。请求成功结束后调用 settle 改成实际消耗：`实际 = prompt_tokens + completion_tokens`，多预扣的退回月度计数，少扣的补上。

**为什么要 Lua 原子。** 以上检查加写入（删旧窗口、计 RPM 数、读令牌桶、看月度、写回新值、写预扣记录）必须作为一个整体执行，否则并发时两个请求可能都读到“还剩 100 个额度”然后各自扣 80，导致超额。项目把这套逻辑写进 `_RESERVE_SCRIPT`，通过 `EVAL` 在 Redis 里一次性执行；结算用 `_SETTLE_SCRIPT`，也保证结算本身幂等——同一个 `request_id` settle 两次，第二次什么也不改，返回 0，配合一个 24 小时有效的 `settled` 标记实现去重。预扣记录本身有 1 小时 TTL，防进程异常后永远占着额度；超过 TTL 仍未结算的预扣由孤儿清理逻辑或对账处理。

**Redis 挂了怎么办：fail closed。** 限额和账单是钱相关的东西，Redis 不可用时不能“放行”让所有请求无限制通过，所以任何 Redis 错误都返回 503 `service_unavailable`，请求不进入引擎，同时把 `loraserve_redis_up` 指标降为 0 并在 readyz 体现。代价是 Redis 是可用性单点，但保证了不会超卖/漏账；需要更高可用时可以上 Redis 主从/哨兵。

**月度计数器丢了怎么恢复。** Redis 是缓存，PostgreSQL 是真相源。租户的月度计数 key 不存在时（Redis 重启或被淘汰），reserve 前会先从 `usage_records` 汇总该租户当月的实际用量，再加上当前还在进行中的预扣（`outstanding`），用 `SET NX` 写回计数器，避免多个并发请求同时重建时互相覆盖。项目还提供对账命令（`reconcile` / `usage --fix`）：先从数据库算出每个租户每月的实际总量，和 Redis 里快照值比较，修复模式会用 CAS 脚本在“比较后再写”的语义下把差值修掉，并处理已结算但计数未对上等漂移。对账之所以要小心，是因为修复期间可能还有新请求在预扣，所以用 CAS/差值方式而不是直接 SET 覆盖。

**幂等（client_request_id）。** 网络超时后客户端重试同一个请求很常见。客户端可以为请求带一个自己生成的 `client_request_id`。服务器在 Redis 用 `ls:idem:{tenant_id}:{client_request_id}` 记录状态：第一次请求写 `in_progress`（`SET NX`，TTL 24 小时）；同一 id 的并发请求看到 `in_progress` 返回 409 `request_in_progress`；请求成功后写 `done` 并缓存状态码、媒体类型和响应体（非流式是 JSON 字符串，流式缓存完整的 SSE 文本），之后的重复请求直接回放缓存内容并带 `x-idempotent-replay: true` 响应头；如果请求失败或中途异常，会 abort 删除记录，允许客户端用同一个 id 重试。要注意一个边界：当前实现按 `client_request_id` 直接回放，不校验重试的请求体是否与第一次完全相同，因此客户端需保证一个 id 只对应同一请求。

**账单写入。** 每次请求（包括失败、流式、断开）都会通过 `_record_usage` 做两件事：调用 Redis settle（如果有预扣）把配额按实际调整，然后向 PostgreSQL 的 `usage_records` 插一条记录，包含 request_id（唯一约束，重复写不会产生两条）、tenant_id、adapter_id（base 为 NULL）、model、prompt/completion/total tokens、是否流式、状态（completed/failed/cancelled）、耗时分解（排队、prefill、decode、总耗时）。`/v1/usage` 和 CLI `usage` 可以按日期、按 adapter、按租户汇总；即使 Redis 结算失败，也会记日志并尽量把数据库账单落下，供后续对账发现差异。

> **口述背诵版：** 计费链路是“先预扣、后结算、可对账”：预扣量=prompt + 本次允许的最大输出，在一个 Redis Lua 脚本里原子完成 RPM 滑动窗口、TPM 令牌桶、月度配额检查和预扣记录写入；请求结束后 settle 按实际 token 多退少补，同一 request_id 结算幂等；Redis 出错 fail-closed 返回 503。月度计数在缺失时从 Postgres usage_records 重建并叠加在途预扣，另有 reconcile 命令基于数据库真相源用 CAS 修漂移。幂等用 client_request_id 在 Redis 记录 in_progress/done，处理中重复请求 409，完成后回放响应并标记 x-idempotent-replay，失败则删除记录允许重试。每次请求无论成功失败流式断开都会落 usage_records，作为账单和重建依据。

---

## 10. 训练平台：数据集、任务队列、QLoRA 与评测门禁

**先讲人话：模型上线前需要“数据进来、训练出去、评测过关、按需加载”这一整套流程。** 一个租户手里有一批对话数据，想微调一个自己的小模型给客服或特定任务用。平台要提供：上传并校验数据集；提交训练任务并在后台排队执行；训练完在留出集上自动评测，只有分数达到门槛才允许激活上线；推理时能直接按 adapter 名字请求这个模型，而且不用重启服务。

**数据集。** `POST /v1/datasets` 接收 multipart 表单（name、format、file）上传 JSONL 文件。支持 `sft`（监督微调，每行是 messages 列表，包含 user/assistant 等角色的对话）、`dpo`（偏好对，每行有 prompt、chosen、rejected）、`tool_call`（带工具调用的对话）三种格式。后端会流式读取并限制大小（默认 50MB），逐行做 JSON 解析和格式校验，拒绝空文件、超限、格式不对的行并返回明确错误；通过后计算 sha256、行数、大小等元数据，把文件保存到租户隔离的数据目录（`datasets_dir/tenant_id/...`），在 `datasets` 表落一条记录供后续列表和训练引用。

**任务队列：为什么不用内存队列。** 训练任务要跑几十秒到几分钟，服务可能重启，也可能起多个 worker，所以队列状态必须持久化在 PostgreSQL 里。`training_jobs` 表记录 id、tenant_id、adapter_name、dataset_id、base_model、状态、hyperparams JSON、进度、错误信息、attempts、cancel_requested、heartbeat_at、result_adapter_id 等。

**领取任务的细节。** 训练 worker 循环调用 `claim_training_job`：先把心跳过期（超过 `training_lease_seconds`，默认 30 秒）的 RUNNING 任务恢复——如果它被请求取消就标成 CANCELLED，如果 attempts 已经达到 `max_training_attempts`（默认 3）就标成 FAILED，否则重新放回 QUEUED 等待重试；然后在一个事务里用 `SELECT ... WHERE status='QUEUED' ORDER BY created_at, id LIMIT 1 FOR UPDATE SKIP LOCKED` 选一条任务，把它改成 RUNNING、`attempts = attempts + 1`、写入心跳时间并提交。`FOR UPDATE SKIP LOCKED` 保证多个 worker 同时抢时不会拿到同一条任务：先锁住行的人拿到，其他人跳过这行去锁下一条，不会被阻塞。每次领取 attempts 加一，后续所有更新都带 `WHERE attempts = 当前attempt` 的条件，这就是 fencing：如果任务卡住超过租期，别的 worker 接手后 attempts 变大，旧 worker 的迟到写入会因为 attempts 不匹配而失效，不会覆盖新结果。

**一次训练尝试做什么。**

1. 为这次尝试建工作目录（`training_runs/<job_id>/attempt-<n>/`），把超参数和输出路径等写成 spec JSON。
2. 启动训练子进程：`python -m training.train_lora --spec ...`。训练过程写日志文件和进度文件，worker 轮询进度并更新 `training_jobs.progress`。同时每 `heartbeat_interval`（默认 10 秒）调用 `heartbeat_training_job(job_id, attempts)` 续租；如果续租失败（返回 false，说明任务已被别人接管）就杀掉子进程并退出，不再写任何结果。
3. 同时检查 `cancel_requested`：如果用户调用了取消接口，worker 杀掉子进程（连同子进程的子进程），将任务标为 CANCELLED。取消是协作式的：API 只改标志位，实际杀掉进程由正在运行的 worker 完成。
4. 训练成功后，启动评测子进程：`python -m training.evaluate_lora --spec ...`，对留出集算指标。
5. 把评测结果写入 `eval_runs`（adapter_id、dataset_path、metrics、passed），并据此更新 adapter 的状态：达到阈值 → ACTIVE，否则 REJECTED；更新 training_job 为 SUCCEEDED/FAILED，并写入 `result_adapter_id` 等。任何一步异常都会清理子进程、记错误：次数没用完就重新排队，次数用完就 FAILED。

**QLoRA 训练与评测具体做了什么。** 训练用 PEFT 的 LoRA：rank=8、alpha=16、dropout、学习率 2e-4、2 个 epoch、batch size 4、max_seq_len=512、seed=42；base 模型用 bitsandbytes 4bit NF4 量化加载（QLoRA），只训练 LoRA 参数。数据集按 seed 确定性地切成训练集和留出集（200 条里 160 条训练、40 条留出）。评测脚本在留出集上只对目标回答 token 计算 masked next-token loss，然后换算成 `score = exp(-eval_loss) = 1 / perplexity`——相当于“模型对正确回答的把握程度”，损失越低分越高，范围在 0～1；阈值默认 0.5，分数达到阈值即 passed。激活接口（`POST /v1/adapters/{id}/activate`）也会再检查最近一次评测必须 passed，没过门禁不能激活。demo 数据是用模板生成的 200 条合成电商客服工单（`training/build_demo_dataset.py`），这是演示用数据不是真实业务数据，面试时要主动说明。

**实际结果。** 80 步训练约 33 秒，train_loss 0.2597；留出集上 base 的 loss 1.9596、perplexity 7.0967、score 0.1409；训练后的 adapter loss 0.0225、perplexity 1.0227、score 0.9778，通过门禁。通过完整的 API 走一遍（上传数据集 → 创建任务 → worker 训练+评测 → 激活 adapter → 用 adapter 名推理），端到端约 71 秒，评测 score 0.9725，passed，之后 chat 请求按 adapter 名流式返回。

**推理时懒加载。** 训练出来的 adapter 落在磁盘目录里。默认不重启服务、不把所有 adapter 预加载到 GPU；当聊天请求的 `model` 匹配某个已激活 adapter 的名字时，先 `ensure_adapter`：如果槽位里有就直接用，没有就从 CPU/磁盘加载进空闲槽位，槽位不够就按 LRU 驱逐空闲的 adapter 回 CPU（有引用计数保护正在被请求使用的槽位）。`/v1/models` 会列出 base 模型和当前所有 ACTIVE adapter，让客户端知道能选哪些名字。

**Windows 上的一个坑：用 Popen 而不是 asyncio subprocess。** Windows 上 psycopg 的异步驱动要求 event loop 是 SelectorEventLoop，而 asyncio 的子进程功能在 Windows 上依赖 ProactorEventLoop，用 SelectorEventLoop 调 `asyncio.create_subprocess_exec` 会直接抛 `NotImplementedError`。所以 worker 用 `subprocess.Popen` 在 `asyncio.to_thread` 里启动子进程，用 `await asyncio.to_thread(proc.wait, timeout)` 轮询，避免阻塞事件循环；杀进程时 Windows 用 `taskkill /F /T /PID` 杀进程树，Linux/macOS 用 `os.killpg(..., SIGKILL)`。同一个 worker 代码因此能在 Windows 单测和 WSL2 GPU 环境跑。

> **口述背诵版：** 训练平台包括数据集上传校验、任务队列、QLoRA 训练和评测门禁。数据集支持 sft/dpo/tool_call 三种 JSONL 格式，限 50MB，校验后落盘并记录元数据。任务状态存 Postgres，worker 用 `FOR UPDATE SKIP LOCKED` 抢占最老的 QUEUED 任务，按 attempts 加一、租约 30 秒、10 秒心跳续租，所有写入带 expected_attempts 做 fencing；失败在 3 次内重排，超限失败；取消是 API 置标志、worker 轮询到后杀进程树。一次尝试里先跑 QLoRA 训练（4bit NF4，rank 8，160/40 划分），再跑留出集评测，score=exp(-masked loss)=1/perplexity，阈值 0.5，过了才把 adapter 置 ACTIVE，没过置 REJECTED，激活接口还会再校验最近评测 passed。推理时按 adapter 名懒加载进 AdapterPool。Windows 下因为 psycopg 的 SelectorEventLoop 不支持 asyncio 子进程，改用 Popen + to_thread + taskkill/killpg。真实跑下来训练约 33 秒，score 从 base 0.1409 升到 adapter 0.9778，端到端约 71 秒。

---

## 11. 可观测性、运维、测试与压测

**先讲人话：一个后端“能不能上线、出了问题怎么查”，靠的是指标、健康检查、日志、命令行工具和测试。** 面试时被问“你怎么知道系统现在正常、瓶颈在哪、坏了怎么修”，答案要具体到指标名和排障步骤。

**Prometheus 指标。** 项目里自己实现了一个轻量的文本格式指标登记模块 `metrics.py`（不依赖 prometheus_client，减少依赖），暴露 `/metrics` 给 Prometheus 抓取。指标大致分几类：

- HTTP 层：`loraserve_http_requests_total`（按 method、路由模板、状态码）和 `loraserve_http_request_duration_seconds` 直方图，用来算 QPS、错误率、P95 延迟。
- 推理层：`loraserve_inference_requests_total`、`loraserve_inference_tokens_total`，按租户之外的低基数字段统计，避免高基数标签把内存撑爆。
- 依赖健康：`loraserve_redis_up`、`loraserve_db_up`（0/1 gauge）。
- 引擎状态：`loraserve_engine_running_sequences`、`loraserve_engine_waiting_sequences`、`loraserve_engine_kv_blocks_used` / `loraserve_engine_kv_blocks_total`（周期从 EngineWorker.snapshot 更新），看调度压力、显存块是否接近用满、是否出现排队。
- 训练平台：`loraserve_training_jobs`（按状态计数）、`loraserve_training_worker_heartbeat_lag_seconds`（worker 心跳滞后，用来发现训练 worker 挂掉）。
- worker 内部：`loraserve_worker_requests_total`、`loraserve_worker_tokens_total` 等。

**健康检查。** `/healthz` 是进程存活探针（进程在就 200）；`/readyz` 是就绪探针，检查数据库可连、Redis 可连、引擎 worker 存活并能拿到 snapshot，任何一个不满足就返回 503——K8s/负载均衡据此决定是否把流量打进来。注意 `/readyz` 会在每次检查时做轻量依赖探测，而不是返回一个写死的常量。

**日志和请求追踪。** 每个请求有 `x-request-id`，错误响应体和日志里都带；关键路径（配额不可用、结算失败、账单写入失败、训练取消、丢失任务所有权等）都有带 request_id / job_id 的日志行；后台 detached finalize 这类异步收尾也有告警日志。

**命令行工具与演示界面。** `engine.server.cli` 提供一组运维命令：`ping` 探测 Postgres/Redis；`migrate` 应用 SQL 迁移；`tenants` / `tenant-create` 查看/创建租户；`keys` / `key-create` / `key-revoke` 管理 Key（明文只在创建时打印一次）；`quota-set` 调整租户配额；`usage` 查询用量（可按天、adapter、租户分组）；`jobs` 查看训练任务；`reconcile` 对账（快照比较，`--fix` 修复漂移）；`audit` 查看审计；另外还有启动服务的入口。平台有两个内置页面：`/admin/ui` 是管理运维面板（`admin.html`，只读展示租户、用量、任务等，方便演示和排查），`/client` 是演示客户端（`client.html`，提供聊天、数据集、训练、adapter、用量操作的完整前端）。

**测试分层与测试基础设施。**

- **引擎单测**：BlockManager 的分配/释放/fork/不足回滚/泄漏检查；Scheduler 的三阶段准入、抢占、chunked prefill；采样器 greedy/temperature/top-p/seed；用 tiny 随机 Qwen2 和 HF greedy 做逐 token 对齐（覆盖 block_size=1、跨块、碎片化块表）；适配器加载、多 LoRA 混合与参考实现对比。
- **后端 API 测试**：`tests/server` 用真实 PostgreSQL 测试库（`loraserve_test`）和真实 Redis（db 15），每个用例开始时清空表、flush Redis，所以测的是真实的 Lua 脚本、唯一约束、事务行为，而不是 mock。测试里用 FakeTokenizer、FakeWorker 控制引擎行为（正常返回、慢客户端、取消、异常），并把 FastAPI 的 lifespan 换成测试依赖；SSE 相关用例直接解析流事件，验证首块、token 拼接、stop 截断、usage 块、`[DONE]`、断开后结算等。数据库/Redis 不可达时相关测试会跳过而不是假装通过；GPU/Triton 的 7 个用例默认跳过，在 WSL2 有 GPU 的环境单独跑通。
- **训练 worker 测试**：`tests/test_worker.py` 用真实的 tiny 引擎验证 EngineWorker 的提交流、取消和慢客户端行为；`tests/test_m5.py` 用临时目录和模拟训练脚本/真实子进程验证租约、心跳丢失、取消、重试、attempts fencing、评测门禁和懒加载。慢客户端测试最初不稳定，修法是给足 KV 块（`max_model_len=256` 配 `num_gpu_blocks=128`）、把队列设成 1、消费速度明显慢于引擎，让 SlowClientError 稳定先发生。
- **测试规模**：全量 pytest 当前 215 passed、7 skipped（7 个 GPU/Triton skip）；`tests/server` 111 项；另有 `benchmarks/` 下的服务压测、LoRA 混合压测和精度对齐脚本（`benchmark_serving.py`、`lora_bench.py`、`lora_check.py`）。

**压测数字与解释。**

- `benchmark_serving.py`：16 条请求每条生成 32 个 token，分别以串行和连续批处理方式跑，取多次运行的结果。串行 14.253 秒、35.92 tok/s、TTFT 29.01ms、中位总延迟 869.09ms；连续批处理 2.846 秒、179.90 tok/s、TTFT 96.46ms、中位总延迟 2846ms（吞吐 5.01 倍）。
- `lora_bench.py`：base 166.95 tok/s，多 LoRA 混合批 117.80 tok/s，按 adapter 串行 78.64 tok/s；混合批是串行的 1.50 倍、是纯 base 的 0.71 倍。
- 与 HF `generate()` 的基线对比：HF 单请求约 36.82 tok/s、TTFT 37.30ms、峰值显存 970.91MB；自研引擎在连续批处理下大幅超过单请求基线，同时显存可控。
- 端到端 API 演示：训练约 0.765 分钟（全流程约 71 秒），非流式推理约 9.1 秒（62 prompt + 96 completion tokens），流式推理 6.3 秒产生 83 行 SSE。

> **口述背诵版：** 可观测性方面，我用自己写的轻量指标模块暴露 `/metrics`：HTTP 的请求数和延迟直方图、推理请求与 token 数、Redis/DB up、引擎 running/waiting 序列数和 KV 块使用量、训练任务状态与 worker 心跳滞后；`/healthz` 存活、`/readyz` 检查数据库/Redis/引擎 worker，不健康返回 503；每个请求有 x-request-id 贯穿错误和日志；运维有 CLI 管租户、Key、配额、用量、任务、对账、审计，另有只读 admin 面板和演示客户端。测试用真实 Postgres + Redis，覆盖 Lua 配额、租约、取消、门禁和 SSE，当前 215 passed、7 个 GPU 用例 skip。压测数字：16 请求 × 32 token，串行 35.92 → 连续批处理 179.90 tok/s（5.01×）；多 LoRA base 166.95 / 混合 117.80 / 串行 78.64 tok/s（1.50×，0.71×）。

---

## 12. 踩坑、边界与改进

**踩过的坑（面试讲这些比只背概念更真实）。**

1. **repetition_penalty 造成的假不一致**：HF 的 generation_config 默认 `repetition_penalty=1.1`，即使 greedy 也会惩罚重复出现的 token；我的引擎不惩罚，导致结果不一致。排查后把对照脚本显式设为 1.0，逐 token 完全对齐。教训：先对齐超参数和配置，再怀疑实现。
2. **fp16 平局被误认为实现错误**：真实训练出的 adapter 精度对齐是 3/4，逐层查发现前 16 个位置的 logits 完全一致；第 17 个位置 fp16 下 top1/top2 都是 15.594（token 102169 和 100751 打平），舍入误差让 argmax 选了不同的 token。用 fp32 验证时，合并权重参考和在线 LoRA 计算的 top1 一致，reference 后端也同样是 3/4，说明不是 Triton kernel 的额外误差。另一个合成 LoRA 测试里，幅度 0.05 时 fp16 全部分叉，但 fp32 最大差只有 2.67e-5，把幅度降到更接近真实训练的 0.005 后 fp16 一致。教训：区分“数值精度/平局”和“逻辑 bug”，用高精度和参考实现交叉验证。
3. **Windows 异步子进程不可用**：psycopg 在 Windows 强制使用 SelectorEventLoop，而 asyncio 子进程在 Windows 需要 ProactorEventLoop，调用会 `NotImplementedError`。改为 `subprocess.Popen` + `asyncio.to_thread` + `taskkill /F /T`（POSIX 用 `killpg`），并保证异常路径也清理子进程。
4. **慢客户端测试 flaky**：一开始测试时有时读到 SlowClientError、有时请求已经完成；还遇到过 KV 块不够导致引擎 OOM 错误覆盖了真正的错误。修法是给够块（`max_model_len=256`、`num_gpu_blocks=128`）、流队列设为 1、消费端 sleep 50ms 明显慢于引擎，保证慢客户端路径稳定触发；另外 SSE 的断开行为用 httpx ASGITransport 测不出来（它会缓冲整个响应），要用原始 ASGI 调用模拟断开。
5. **训练完的 adapter 不重启用不了**：最初 adapter 只在服务启动时加载，训练出来的新 adapter 必须重启才能用。改成在聊天请求解析出 active adapter 时 `ensure_adapter` 懒加载；并且把它放在配额预扣之前，这样如果池子满返回 503，请求还没扣配额；加载成功后再按正常流程预扣和推理。
6. **配额计数与 Redis 的关系**：计数器不能只放 Redis，因为 Redis 重启或淘汰会让已用 token 归零，出现“额度复活”超支；所以 Redis 缺失时要从 Postgres usage_records 重建，且重建成 `已用+在途预扣`，还要防止并发重建/flush 导致漂移，最终用 reconcile 命令对账。

**要主动说清的边界（避免被追问时显得不懂）。**

- 单机单卡、单进程引擎：没有张量并行/流水线并行、没有多 GPU 分布式；模型架构只针对 Qwen2 系列（RMSNorm、RoPE、GQA、SwiGLU），不是通用 Transformer 框架；只支持文本对话，没有多模态。
- 显存管理方面：实现了块级 `fork` 和引用计数，但**没有实现基于块哈希的自动前缀缓存（prefix caching）**；抢占策略是重算（recompute），**没有 swap 到 CPU**；KV Cache 是 fp16，没有做 KV 量化；没有投机解码（speculative decoding）、没有 CUDA Graph。
- 多 LoRA：槽位固定为 `max_loras=8`、固定 rank 槽位（小 rank 零填充），不是动态任意 rank；推理 base 用 fp16 常驻显存，没有在推理侧做 4bit 量化（4bit 只用于 QLoRA 训练）。
- 评测：用留出集 masked next-token loss 换算的 score = 1/perplexity 作为门禁，是代理指标，不是人工评估/业务指标；训练数据是合成模板数据（200 条电商客服工单），不是真实生产流量，面试要诚实说明。
- 幂等：按 client_request_id 返回缓存，不回放时校验请求体是否一致；幂等记录在 Redis，Redis 丢失后会失去已完成的幂等记录。
- 其他：`/metrics` 没有鉴权（假设内网）；admin UI 是只读视图；训练数据、adapter 文件和日志保存在本机文件系统，没有对象存储；没有 CI 流水线；Windows 上只能跑参考后端和测试，GPU/Triton 推理在 WSL2/Linux；训练任务用轮询加锁，不是 LISTEN/NOTIFY 或独立 MQ。
- SSE：慢客户端时直接结束流并后台结算，不会给浏览器发显式错误事件；stop 序列匹配是简单字符串匹配，不是 token 级。

**如果还有时间会怎么改进（按收益排序）。**

1. **推理侧前缀缓存**：对 block 做哈希索引，让共享 system prompt 的请求直接复用 KV 块，配合 LRU 驱逐；这是对多租户聊天场景最直接的吞吐优化，也可以和现在的 fork/引用计数结合。
2. **CUDA Graph 与更融合的 kernel**：decode 阶段每步 kernel launch 开销明显，用 CUDA Graph 捕获固定形状的 decode 步骤；把 attention 等热点换成 Triton kernel。
3. **显存压力策略完善**：swap + 重算混合（长序列/大模型用 swap，短序列用重算）；KV cache 量化；自动根据 `max_num_batched_tokens` 调整 chunk 大小，平衡 TTFT 与尾延迟。
4. **训练平台**：队列通知机制（Postgres LISTEN/NOTIFY 或 MQ）减少轮询延迟；多 GPU/多 worker 分布式训练；真实业务评测集与更合理的门禁（除了 loss，还可以做格式校验、业务规则/LLM-as-judge）。
5. **平台工程**：CI 里起 Postgres/Redis 跑全量测试并加一个 GPU job；请求级重试、API Key 轮换、erasure/过期；OpenTelemetry 链路追踪、日志聚合；把指标和告警面板（Grafana）补上；把 `/metrics` 放到鉴权后面。

**最后：如果面试官只问三句话，怎么答。**

- “这个项目做了什么？”——在 8GB 单卡上从零实现 LLM 推理引擎（分页 KV、连续批处理、chunked prefill、抢占重算）并支持多 LoRA 异构批处理，外面套了 FastAPI 多租户服务（配额、幂等、SSE、可观测性）和 QLoRA 训练评测门禁闭环。
- “效果怎么样？”——连续批处理 35.92 → 179.90 tok/s（5.01×，代价是 TTFT/延迟上升）；多 LoRA 混合 117.80 tok/s，比串行快 1.50×；真实 QLoRA 留出集 score 0.1409 → 0.9778；全量测试 215 passed、7 skipped。
- “难点是什么？”——KV Cache 分页与调度一致性、多 LoRA 在混合 batch 里的高效计算与数值对齐（fp16 平局）、多租户配额/幂等的原子性与对账、训练任务的租约/fencing/取消、Windows 异步子进程兼容性；以及一堆踩坑的排查过程。
