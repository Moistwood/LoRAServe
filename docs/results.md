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
