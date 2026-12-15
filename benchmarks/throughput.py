"""M2 throughput acceptance: serial generation vs continuous batching.

Both modes drive the same ``Engine.step`` scheduler loop; the only difference
is whether requests are submitted one at a time (serial) or all at once
(continuous batching). Run on the local GPU:

    .venv/Scripts/python.exe benchmarks/throughput.py \
        --model Qwen/Qwen2.5-0.5B-Instruct \
        --num-requests 16 --max-new-tokens 32

The script prints per-mode wall time, output tokens/s and per-request latency
statistics, then PASS/FAIL for "batched output throughput > serial".
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


PROMPTS = [
    (
        "Explain the difference between paged attention and a contiguous KV cache "
        "in large language model serving, and why paging matters for GPU memory."
    ),
    (
        "请用通俗的语言解释什么是连续批处理，以及它为什么能提高大语言模型"
        "推理服务的吞吐量。请给出一个具体的例子。"
    ),
    (
        "Write a short Python function that merges two sorted lists into one sorted "
        "list, then explain its time complexity and any edge cases."
    ),
    (
        "给出一份面向初学者的学习计划：如何在三个月内掌握 Linux 网络编程和 "
        "高性能 HTTP 服务器开发，每周列出重点任务。"
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-gpu-blocks", type=int, default=512)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    return parser.parse_args()


def make_requests(prompt_ids_list, num_requests, max_new_tokens):
    from engine.types import Request, SamplingParams

    sampling = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    return [
        Request(prompt_ids=list(prompt_ids_list[i % len(prompt_ids_list)]), sampling_params=sampling)
        for i in range(num_requests)
    ]


def sync(device: str) -> None:
    if device == "cuda":
        import torch

        torch.cuda.synchronize()


def run_serial(engine, requests, device):
    """Submit and finish one request at a time; return metrics dict."""
    ttfts, latencies, outputs = [], [], 0
    start = time.perf_counter()
    for request in requests:
        request_start = time.perf_counter()
        sequence = engine.add_request(request)
        if sequence.status.value != "finished":
            first_token_at = None
            while sequence.status.value != "finished":
                engine.step()
                if first_token_at is None and sequence.generated_ids:
                    first_token_at = time.perf_counter()
            if first_token_at is not None:
                ttfts.append((first_token_at - request_start) * 1000.0)
        latencies.append((time.perf_counter() - request_start) * 1000.0)
        outputs += sequence.num_generated_tokens
    sync(device)
    elapsed = time.perf_counter() - start
    return summarize(elapsed, outputs, ttfts, latencies)


def run_batched(engine, requests, device):
    """Submit all requests up front and drive the scheduler loop once."""
    sequences = [engine.add_request(request) for request in requests]
    ttfts = {}
    start = time.perf_counter()
    while any(sequence.status.value != "finished" for sequence in sequences):
        engine.step()
        now = time.perf_counter()
        for sequence in sequences:
            if sequence.seq_id not in ttfts and sequence.generated_ids:
                ttfts[sequence.seq_id] = (now - start) * 1000.0
    sync(device)
    elapsed = time.perf_counter() - start
    outputs = sum(sequence.num_generated_tokens for sequence in sequences)
    return summarize(elapsed, outputs, list(ttfts.values()), [elapsed * 1000.0] * len(sequences))


def summarize(elapsed_seconds, output_tokens, ttfts_ms, latencies_ms):
    return {
        "wall_seconds": elapsed_seconds,
        "output_tokens": output_tokens,
        "output_tokens_per_s": output_tokens / elapsed_seconds if elapsed_seconds > 0 else 0.0,
        "median_ttft_ms": statistics.median(ttfts_ms) if ttfts_ms else None,
        "median_request_latency_ms": statistics.median(latencies_ms) if latencies_ms else None,
        "min_ttft_ms": min(ttfts_ms) if ttfts_ms else None,
        "max_ttft_ms": max(ttfts_ms) if ttfts_ms else None,
    }


def main() -> int:
    args = parse_args()
    if args.num_requests <= 0 or args.max_new_tokens <= 0:
        raise SystemExit("--num-requests and --max-new-tokens must be positive")

    import torch
    from transformers import AutoTokenizer

    from engine.config import EngineConfig
    from engine.engine import Engine
    from engine.model.runner import ModelRunner

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompt_ids_list = []
    for text in PROMPTS:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not ids:
            raise SystemExit("tokenizer produced an empty prompt")
        prompt_ids_list.append(ids)
    prompt_lengths = [min(len(ids), args.max_model_len) for ids in prompt_ids_list]
    prompt_ids_list = [ids[: args.max_model_len] for ids in prompt_ids_list]

    config = EngineConfig(
        model_name=args.model,
        block_size=args.block_size,
        num_gpu_blocks=args.num_gpu_blocks,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        dtype=args.dtype,
    )
    worst_request = max(prompt_lengths) + args.max_new_tokens
    worst_blocks_per_request = (worst_request + config.block_size - 1) // config.block_size
    if worst_blocks_per_request * args.num_requests > config.num_gpu_blocks:
        print(
            "WARNING: KV capacity may be too small for all requests; "
            "increase --num-gpu-blocks if the benchmark OOMs.",
            file=sys.stderr,
        )

    runner = ModelRunner(config)
    runner.load()
    engine = Engine(config, runner=runner)

    # Warmup: model kernels, allocator, lazy imports.
    warmup = make_requests(prompt_ids_list, 1, min(4, args.max_new_tokens))
    engine.generate(warmup[0])
    sync(device)

    requests = make_requests(prompt_ids_list, args.num_requests, args.max_new_tokens)
    serial = run_serial(engine, requests, device)
    requests = make_requests(prompt_ids_list, args.num_requests, args.max_new_tokens)
    batched = run_batched(engine, requests, device)

    speedup = (
        batched["output_tokens_per_s"] / serial["output_tokens_per_s"]
        if serial["output_tokens_per_s"] > 0
        else float("inf")
    )
    payload = {
        "model": args.model,
        "device": device,
        "dtype": args.dtype,
        "num_requests": args.num_requests,
        "max_new_tokens": args.max_new_tokens,
        "block_size": args.block_size,
        "num_gpu_blocks": args.num_gpu_blocks,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_num_seqs": args.max_num_seqs,
        "prompt_token_lengths": prompt_lengths,
        "serial": serial,
        "batched": batched,
        "throughput_speedup": speedup,
        "passed": batched["output_tokens_per_s"] > serial["output_tokens_per_s"],
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print("=== M2 throughput benchmark ===")
        print(
            f"model={args.model} device={device} dtype={args.dtype} "
            f"requests={args.num_requests} max_new_tokens={args.max_new_tokens}"
        )
        print(
            f"block_size={args.block_size} num_gpu_blocks={args.num_gpu_blocks} "
            f"max_num_batched_tokens={args.max_num_batched_tokens} "
            f"max_num_seqs={args.max_num_seqs}"
        )
        print(f"prompt token lengths: {prompt_lengths}")
        for name, result in (("serial", serial), ("batched", batched)):
            ttft = result["median_ttft_ms"]
            latency = result["median_request_latency_ms"]
            print(
                f"{name:8s} wall={result['wall_seconds']:.3f}s "
                f"output_tokens={result['output_tokens']} "
                f"throughput={result['output_tokens_per_s']:.2f} tok/s "
                f"median_ttft={ttft:.2f}ms median_request_latency={latency:.2f}ms"
                if ttft is not None and latency is not None
                else f"{name:8s} {result}"
            )
        print(f"output throughput speedup: {speedup:.2f}x")
        print("RESULT: " + ("PASS" if payload["passed"] else "FAIL"))

    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
