"""Benchmark the Triton SGMV kernel against the PyTorch reference (CUDA only).

Representative LoRA shapes for Qwen2.5-0.5B:
hidden=896, intermediate=4864, attention heads=14, kv heads=2, head_dim=64.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from engine.kernels.sgmv import (
    HAS_TRITON,
    group_tokens_by_slot,
    prepare_sgmv_metadata,
    sgmv_lora,
)


MODULES = (
    ("q_proj", 896, 896),
    ("k_proj", 896, 128),
    ("v_proj", 896, 128),
    ("o_proj", 896, 896),
    ("gate_proj", 896, 4864),
    ("up_proj", 896, 4864),
    ("down_proj", 4864, 896),
)


def _dtype(name: str) -> torch.dtype:
    return {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }[name]


def _reference_fp32(
    x,
    base_out,
    a_pool,
    b_pool,
    segments,
    scales,
    *,
    rank: int,
):
    # Single-rounding reference for correctness checks.
    result = base_out.float().clone()
    for slot, index in segments:
        xg = x.index_select(0, index).float()
        a = a_pool[slot, :rank].float()
        b = b_pool[slot, :, :rank].float()
        delta = (xg @ a.t()) @ b.t()
        result.index_add_(0, index, delta * scales[slot])
    return result.to(base_out.dtype)


def _timing(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _reference(
    x,
    base_out,
    a_pool,
    b_pool,
    segments,
    scales,
    *,
    rank: int,
):
    result = base_out.clone()
    for slot, index in segments:
        xg = x.index_select(0, index)
        a = a_pool[slot, :rank]
        b = b_pool[slot, :, :rank]
        delta = (xg @ a.t()) @ b.t()
        result.index_add_(0, index, (delta * scales[slot]).to(result.dtype))
    return result


def _run_case(
    module: str,
    workload: str,
    tokens: int,
    in_features: int,
    out_features: int,
    *,
    rank: int,
    padded_rank: int,
    num_adapters: int,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
) -> tuple[float, float, float]:
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(tokens, in_features, generator=gen, device=device, dtype=dtype)
    base = torch.randn(tokens, out_features, generator=gen, device=device, dtype=dtype)
    a_pool = (
        torch.randn(
            num_adapters, padded_rank, in_features, generator=gen, device=device, dtype=dtype
        )
        / in_features**0.5
    )
    b_pool = (
        torch.randn(
            num_adapters, out_features, padded_rank, generator=gen, device=device, dtype=dtype
        )
        / rank**0.5
    )
    scales = torch.linspace(0.5, 1.5, num_adapters, device=device, dtype=torch.float32)

    slot_ids = [i % num_adapters for i in range(tokens)]
    token_indices, seg_offsets, seg_ids = group_tokens_by_slot(slot_ids)
    segments = []
    for seg_i, slot in enumerate(seg_ids):
        local = token_indices[seg_offsets[seg_i]:seg_offsets[seg_i + 1]]
        segments.append(
            (slot, torch.tensor(local, dtype=torch.long, device=device))
        )

    token_idx, offsets, slot_ids, max_seg_len = prepare_sgmv_metadata(
        token_indices, seg_offsets, seg_ids, device
    )

    ref = _reference_fp32(
        x, base, a_pool, b_pool, segments, scales, rank=rank
    )
    out = sgmv_lora(
        x,
        base,
        a_pool,
        b_pool,
        token_idx,
        offsets,
        slot_ids,
        scales,
        rank=rank,
        max_seg_len=max_seg_len,
    )
    tolerance = {torch.float32: 1e-4, torch.float16: 5e-3, torch.bfloat16: 5e-2}[dtype]
    torch.testing.assert_close(out, ref, atol=tolerance, rtol=tolerance)

    torch_ms = _timing(
        lambda: _reference(x, base, a_pool, b_pool, segments, scales, rank=rank),
        warmup,
        iters,
    )
    triton_ms = _timing(
        lambda: sgmv_lora(
            x,
            base,
            a_pool,
            b_pool,
            token_idx,
            offsets,
            slot_ids,
            scales,
            rank=rank,
            max_seg_len=max_seg_len,
        ),
        warmup,
        iters,
    )
    return torch_ms, triton_ms, triton_ms


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", default="fp16")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--padded-rank", type=int, default=16)
    parser.add_argument("--adapters", type=int, default=4)
    parser.add_argument("--prefill-tokens", type=int, default=256)
    parser.add_argument("--decode-tokens", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    if not HAS_TRITON:
        print("Triton is not available; run this benchmark in the WSL2 environment")
        return 2
    if not torch.cuda.is_available():
        print("CUDA is not available")
        return 2

    dtype = _dtype(args.dtype)
    print(f"device={torch.cuda.get_device_name(0)} dtype={dtype} rank={args.rank} "
          f"padded_rank={args.padded_rank} adapters={args.adapters} "
          f"warmup={args.warmup} iters={args.iters}")
    print(f"{'module':<10} {'workload':<8} {'T':>5} {'Pytorch(ms)':>12} "
          f"{'Triton(ms)':>11} {'speedup':>8}")

    failures = 0
    for module, in_features, out_features in MODULES:
        for workload, tokens in (("prefill", args.prefill_tokens), ("decode", args.decode_tokens)):
            try:
                torch_ms, triton_ms, _ = _run_case(
                    module,
                    workload,
                    tokens,
                    in_features,
                    out_features,
                    rank=args.rank,
                    padded_rank=args.padded_rank,
                    num_adapters=args.adapters,
                    dtype=dtype,
                    warmup=args.warmup,
                    iters=args.iters,
                )
            except AssertionError as exc:
                failures += 1
                print(f"{module:<10} {workload:<8} {tokens:>5}  MISMATCH: {exc}")
                continue
            print(
                f"{module:<10} {workload:<8} {tokens:>5} {torch_ms:>12.4f} "
                f"{triton_ms:>11.4f} {torch_ms / triton_ms:>7.2f}x"
            )
    print("RESULT:", "PASS" if failures == 0 else f"FAIL ({failures} mismatches)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
