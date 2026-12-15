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
