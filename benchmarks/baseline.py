"""M0 baseline: single-request HuggingFace generate on one GPU.

This measures a naive `model.generate` path (no continuous batching) so later
engine numbers on the same machine and model have a reference point.

Usage:
    python benchmarks/baseline.py --model Qwen/Qwen2.5-0.5B-Instruct \
        --max-new-tokens 128 --repeats 5

Requires: torch, transformers (install with `pip install -e ".[gpu]"`).
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from typing import Any

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_PROMPT = "请用三句话解释什么是 KV Cache，以及它为什么能节省显存。"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def generate_once(
    model: Any, tokenizer: Any, prompt: str, max_new_tokens: int, device: str
) -> dict[str, float | int]:
    """Run one greedy generation and return timing metrics."""
    import torch
    from transformers import TextIteratorStreamer

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    result: dict[str, Any] = {}

    def _run() -> None:
        try:
            with torch.no_grad():
                result["output"] = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    streamer=streamer,
                )
        except Exception as exc:  # make sure the consumer loop does not hang
            result["error"] = repr(exc)
            streamer.end()

    start = time.perf_counter()
    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    ttft: float | None = None
    for _ in streamer:
        if ttft is None:
            ttft = time.perf_counter() - start
    thread.join()
    total = time.perf_counter() - start

    if "error" in result:
        raise RuntimeError(result["error"])

    prompt_len = int(inputs.input_ids.shape[1])
    generated = int(result["output"].shape[1] - prompt_len)
    ttft = ttft if ttft is not None else total
    decode_time = max(total - ttft, 1e-9)

    metrics: dict[str, float | int] = {
        "ttft_ms": ttft * 1000.0,
        "total_ms": total * 1000.0,
        "generated_tokens": generated,
        "tokens_per_s": generated / decode_time,
    }
    if device == "cuda":
        torch.cuda.synchronize()
        metrics["peak_vram_mb"] = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return metrics


def main() -> None:
    args = parse_args()
    if args.repeats <= 0:
        raise SystemExit("--repeats must be positive")
    if args.max_new_tokens <= 0:
        raise SystemExit("--max-new-tokens must be positive")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.to(device)
    model.eval()

    if device == "cuda":
        print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"model: {args.model}")
    print(f"prompt: {args.prompt!r}")
    print(f"max_new_tokens: {args.max_new_tokens}")

    # Warmup: kernels, CUDA graph/caches, allocator.
    generate_once(model, tokenizer, args.prompt, min(8, args.max_new_tokens), device)

    runs: list[dict[str, float | int]] = []
    for i in range(args.repeats):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        metrics = generate_once(model, tokenizer, args.prompt, args.max_new_tokens, device)
        runs.append(metrics)
        print(f"run {i + 1}: {json.dumps(metrics, ensure_ascii=False)}")

    summary: dict[str, float] = {
        "median_ttft_ms": statistics.median(r["ttft_ms"] for r in runs),
        "median_total_ms": statistics.median(r["total_ms"] for r in runs),
        "median_tokens_per_s": statistics.median(r["tokens_per_s"] for r in runs),
    }
    if device == "cuda":
        summary["max_peak_vram_mb"] = max(r["peak_vram_mb"] for r in runs)
    print(f"summary: {json.dumps(summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
