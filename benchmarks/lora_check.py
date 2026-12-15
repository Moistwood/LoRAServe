"""M3 acceptance: multi-LoRA engine parity and throughput on a real model.

Loads a real Qwen2.5 model, generates two deterministic PEFT-format LoRA
adapters (or uses ``--adapter-a`` / ``--adapter-b`` directories), then:

1. Sends a mixed batch of A / B / base-only requests through ``Engine`` and
   checks greedy token-for-token parity against HuggingFace ``generate`` with
   the LoRA deltas merged into the reference weights.
2. Benchmarks continuous batching with alternating adapters and compares it
   with (a) a base-only batch of the same size and (b) a per-adapter serial
   baseline that first runs every adapter-A request to completion, then every
   adapter-B request (same request workload, no mixed-adapter batching).

Run on the WSL2 GPU environment:

    python benchmarks/lora_check.py --model /mnt/d/models/Qwen2.5-0.5B-Instruct

Exit code is non-zero unless every parity check passes and the expected
backend was actually selected.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROMPTS = [
    "Explain what KV cache paging is in one paragraph.",
    "请用三句话解释 LoRA 微调的原理。",
    "Write a Python function that returns the nth Fibonacci number.",
    "List three differences between prefill and decode in LLM inference.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--backend", choices=("triton", "reference"), default="triton")
    parser.add_argument("--adapter-a", default=None, help="optional real PEFT adapter dir")
    parser.add_argument("--adapter-b", default=None, help="optional real PEFT adapter dir")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--seed-a", type=int, default=101)
    parser.add_argument("--seed-b", type=int, default=202)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--bench-max-new-tokens", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-gpu-blocks", type=int, default=512)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--skip-throughput", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def write_synthetic_adapter(
    directory: Path, config, *, rank: int, alpha: float, seed: int, weight_scale: float = 0.005
) -> None:
    """Write a deterministic PEFT-format LoRA adapter matching a Qwen2 model.

    ``weight_scale=0.005`` puts the LoRA delta at a realistic fraction of the
    base weights; much larger random deltas push fp16 weights into a chaotic
    regime where merged-weight reference rounding dominates token parity.
    """
    import torch
    from safetensors.torch import save_file

    hidden = int(config.hidden_size)
    intermediate = int(config.intermediate_size)
    num_heads = int(config.num_attention_heads)
    num_kv_heads = int(getattr(config, "num_key_value_heads", None) or num_heads)
    head_dim = int(getattr(config, "head_dim", None) or hidden // num_heads)
    kv_dim = num_kv_heads * head_dim
    shapes = (
        ("self_attn.q_proj", hidden, hidden),
        ("self_attn.k_proj", hidden, kv_dim),
        ("self_attn.v_proj", hidden, kv_dim),
        ("self_attn.o_proj", hidden, hidden),
        ("mlp.gate_proj", hidden, intermediate),
        ("mlp.up_proj", hidden, intermediate),
        ("mlp.down_proj", intermediate, hidden),
    )
    generator = torch.Generator().manual_seed(seed)
    state = {}
    for layer in range(int(config.num_hidden_layers)):
        for leaf, in_features, out_features in shapes:
            module_name = f"model.layers.{layer}.{leaf}"
            a = torch.randn(rank, in_features, generator=generator) * weight_scale
            b = torch.randn(out_features, rank, generator=generator) * weight_scale
            state[f"base_model.model.{module_name}.lora_A.weight"] = a.contiguous()
            state[f"base_model.model.{module_name}.lora_B.weight"] = b.contiguous()
    directory.mkdir(parents=True, exist_ok=True)
    save_file(state, str(directory / "adapter_model.safetensors"))
    adapter_config = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "target_modules": [leaf.split(".")[-1] for leaf, _, _ in shapes],
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
    }
    (directory / "adapter_config.json").write_text(
        json.dumps(adapter_config, indent=2), encoding="utf-8"
    )


def hf_greedy(model, prompt_ids, max_new_tokens, pad_token_id):
    import torch

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            # Qwen2.5's generation_config sets repetition_penalty=1.1 even in
            # greedy mode; the engine is pure argmax.
            repetition_penalty=1.0,
            pad_token_id=pad_token_id,
        )
    return output[0, len(prompt_ids):].tolist()


def apply_adapter_delta(ref_model, adapter, sign: int = 1) -> None:
    for module_name, (a, b) in adapter.weights.items():
        weight = ref_model.get_submodule(module_name).weight
        delta = (adapter.scale * (b.float() @ a.float())).to(
            device=weight.device, dtype=weight.dtype
        )
        weight.data.add_(delta if sign > 0 else -delta)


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


def build_bench_plan(prompt_ids_list, *, num_requests, adapter_ids):
    """Deterministic workload: request i uses prompt i and adapter i % len(adapters)."""
    return [
        (
            list(prompt_ids_list[index % len(prompt_ids_list)]),
            adapter_ids[index % len(adapter_ids)],
        )
        for index in range(num_requests)
    ]


def group_plan_by_adapter(plan):
    """Split a workload into per-adapter groups ordered by first appearance."""
    order = []
    groups = {}
    for prompt_ids, adapter_id in plan:
        if adapter_id not in groups:
            groups[adapter_id] = []
            order.append(adapter_id)
        groups[adapter_id].append((prompt_ids, adapter_id))
    return [(adapter_id, groups[adapter_id]) for adapter_id in order]


def _run_plan_raw(engine, plan, *, max_new_tokens, device):
    import torch

    from engine.types import Request, SamplingParams

    sampling = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    sequences = [
        engine.add_request(
            Request(prompt_ids=list(prompt_ids), sampling_params=sampling, adapter_id=adapter_id)
        )
        for prompt_ids, adapter_id in plan
    ]
    ttfts = {}
    start = time.perf_counter()
    while any(sequence.status.value != "finished" for sequence in sequences):
        engine.step()
        now = time.perf_counter()
        for sequence in sequences:
            if sequence.seq_id not in ttfts and sequence.generated_ids:
                ttfts[sequence.seq_id] = (now - start) * 1000.0
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    outputs = sum(sequence.num_generated_tokens for sequence in sequences)
    latencies = [elapsed * 1000.0] * len(sequences)
    return elapsed, outputs, list(ttfts.values()), latencies


def run_plan(engine, plan, *, max_new_tokens, device):
    elapsed, outputs, ttfts, latencies = _run_plan_raw(
        engine, plan, max_new_tokens=max_new_tokens, device=device
    )
    return summarize(elapsed, outputs, ttfts, latencies)


def run_batched(engine, prompt_ids_list, *, num_requests, max_new_tokens, adapter_ids, device):
    plan = build_bench_plan(
        prompt_ids_list, num_requests=num_requests, adapter_ids=adapter_ids
    )
    return run_plan(engine, plan, max_new_tokens=max_new_tokens, device=device)


def run_serial_per_adapter(engine, plan, *, max_new_tokens, device):
    """Baseline: run every adapter's batch to completion one adapter at a time.

    The same request workload is executed, but requests for adapter A and
    adapter B are never batched together; wall time and output tokens add up
    across the per-adapter runs. TTFT is measured from each group's start.
    """
    groups = group_plan_by_adapter(plan)
    elapsed = 0.0
    outputs = 0
    ttfts = []
    latencies = []
    for _adapter_id, subplan in groups:
        run_elapsed, run_outputs, run_ttfts, _ = _run_plan_raw(
            engine, subplan, max_new_tokens=max_new_tokens, device=device
        )
        elapsed += run_elapsed
        outputs += run_outputs
        ttfts.extend(run_ttfts)
        latencies.extend([run_elapsed * 1000.0] * len(subplan))
    return summarize(elapsed, outputs, ttfts, latencies)


def drive(engine, sequences, max_steps: int = 500) -> None:
    for _ in range(max_steps):
        if all(sequence.status.value == "finished" for sequence in sequences):
            return
        engine.step()
    raise SystemExit("engine did not finish within max_steps")


def main() -> int:
    args = parse_args()
    if args.max_new_tokens <= 0 or args.num_requests <= 0 or args.bench_max_new_tokens <= 0:
        raise SystemExit("--max-new-tokens, --num-requests and --bench-max-new-tokens must be positive")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from engine.cache.adapter_pool import AdapterPool
    from engine.config import EngineConfig
    from engine.engine import Engine
    from engine.model.lora import load_lora_adapter
    from engine.model.runner import ModelRunner
    from engine.types import Request, SamplingParams

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.backend == "triton" and device != "cuda":
        raise SystemExit("RESULT: FAIL (--backend triton requires CUDA)")
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model.to(device)
    model.eval()
    if device == "cuda":
        print(f"device: {torch.cuda.get_device_name(0)}")
    ref_model = copy.deepcopy(model)
    ref_model.eval()

    prompt_ids_list = []
    for text in PROMPTS:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not ids:
            raise SystemExit("tokenizer produced an empty prompt")
        prompt_ids_list.append(ids)

    temp_dir = None
    if args.adapter_a is None or args.adapter_b is None:
        temp_dir = tempfile.TemporaryDirectory(prefix="loraserve-adapters-")
        root = Path(temp_dir.name)
        if args.adapter_a is None:
            write_synthetic_adapter(
                root / "a", model.config, rank=args.rank, alpha=args.alpha, seed=args.seed_a
            )
            args.adapter_a = str(root / "a")
        if args.adapter_b is None:
            write_synthetic_adapter(
                root / "b", model.config, rank=args.rank, alpha=args.alpha, seed=args.seed_b
            )
            args.adapter_b = str(root / "b")

    config = EngineConfig(
        model_name=args.model,
        block_size=args.block_size,
        num_gpu_blocks=args.num_gpu_blocks,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        dtype="float16" if device == "cuda" else "float32",
        max_loras=2,
    )
    runner = ModelRunner(config)
    runner.load(model=model, tokenizer=tokenizer, device=device)
    pool = AdapterPool(2, device=device, dtype=dtype)
    engine = Engine(
        config,
        runner=runner,
        adapter_pool=pool,
        use_triton=(args.backend == "triton"),
    )
    expected_backend = "triton" if args.backend == "triton" else "reference"
    if runner.lora_backend != expected_backend:
        raise SystemExit(
            f"RESULT: FAIL (requested {expected_backend}, runner selected {runner.lora_backend})"
        )
    engine.load_adapter(args.adapter_a, adapter_id="a")
    engine.load_adapter(args.adapter_b, adapter_id="b")
    print(f"lora_backend: {runner.lora_backend}, pool rank: {pool.rank}, slots: {pool.num_gpu_slots}")

    # Mixed-batch parity: adapter A, adapter B, base-only, adapter A.
    adapter_ids = ["a", "b", None, "a"]
    sequences = [
        engine.add_request(
            Request(
                prompt_ids=list(prompt_ids_list[index]),
                sampling_params=SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens),
                adapter_id=adapter_ids[index],
            )
        )
        for index in range(len(PROMPTS))
    ]
    slots = [sequence.adapter_slot for sequence in sequences]
    if (slots[2] != -1) or any(slot < 0 for slot in (slots[0], slots[1], slots[3])):
        raise SystemExit(f"RESULT: FAIL (unexpected adapter slots: {slots})")
    drive(engine, sequences)
    if engine.block_manager.num_used_blocks != 0:
        raise SystemExit("RESULT: FAIL (KV blocks leaked after parity batch)")
    if any(slot.ref_count != 0 for slot in pool.slots):
        raise SystemExit("RESULT: FAIL (adapter slots still pinned after parity batch)")

    adapters = {
        "a": load_lora_adapter(args.adapter_a, adapter_id="a"),
        "b": load_lora_adapter(args.adapter_b, adapter_id="b"),
    }
    base_ref = [hf_greedy(ref_model, prompt_ids, args.max_new_tokens, pad_token_id) for prompt_ids in prompt_ids_list]
    reference = {}
    for adapter_id in ("a", "b"):
        apply_adapter_delta(ref_model, adapters[adapter_id], sign=1)
        for index, prompt_ids in enumerate(prompt_ids_list):
            if adapter_ids[index] == adapter_id:
                reference[index] = hf_greedy(ref_model, prompt_ids, args.max_new_tokens, pad_token_id)
        apply_adapter_delta(ref_model, adapters[adapter_id], sign=-1)
    for index, adapter_id in enumerate(adapter_ids):
        if adapter_id is None:
            reference[index] = base_ref[index]

    parity = []
    for index, sequence in enumerate(sequences):
        engine_tokens = sequence.generated_ids
        ref_tokens = reference[index]
        matched = engine_tokens == ref_tokens
        changed = ref_tokens != base_ref[index] if adapter_ids[index] is not None else None
        parity.append(
            {
                "prompt_index": index,
                "adapter_id": adapter_ids[index],
                "slot": slots[index],
                "hf": ref_tokens,
                "engine": engine_tokens,
                "match": matched,
                "differs_from_base": changed,
            }
        )
        print(
            f"prompt[{index}] adapter={adapter_ids[index]} slot={slots[index]} "
            f"match={matched} differs_from_base={changed}"
        )
        if not matched:
            print(f"  hf    : {ref_tokens}")
            print(f"  engine: {engine_tokens}")
    all_matched = all(item["match"] for item in parity)
    adapter_changed = any(item["differs_from_base"] for item in parity if item["adapter_id"] is not None)
    print(f"parity: {sum(item['match'] for item in parity)}/{len(parity)} matched")
    if not adapter_changed:
        print("WARNING: generated tokens did not differ from base on these prompts", file=sys.stderr)

    payload = {
        "model": args.model,
        "device": device,
        "dtype": "float16" if device == "cuda" else "float32",
        "lora_backend": runner.lora_backend,
        "rank": pool.rank,
        "max_new_tokens": args.max_new_tokens,
        "parity": parity,
        "all_matched": all_matched,
        "adapter_changed_outputs": adapter_changed,
    }

    if not args.skip_throughput:
        # Warm up kernels (Triton compilation / allocator) on an adapter request.
        engine.generate(
            Request(
                prompt_ids=list(prompt_ids_list[0]),
                sampling_params=SamplingParams(temperature=0.0, max_tokens=min(4, args.max_new_tokens)),
                adapter_id="a",
            )
        )
        if device == "cuda":
            torch.cuda.synchronize()
        base_metrics = run_batched(
            engine,
            prompt_ids_list,
            num_requests=args.num_requests,
            max_new_tokens=args.bench_max_new_tokens,
            adapter_ids=[None],
            device=device,
        )
        workload = build_bench_plan(
            prompt_ids_list, num_requests=args.num_requests, adapter_ids=["a", "b"]
        )
        lora_metrics = run_plan(
            engine, workload, max_new_tokens=args.bench_max_new_tokens, device=device
        )
        serial_metrics = run_serial_per_adapter(
            engine, workload, max_new_tokens=args.bench_max_new_tokens, device=device
        )
        if any(slot.ref_count != 0 for slot in pool.slots):
            raise SystemExit("RESULT: FAIL (adapter slots still pinned after benchmark)")
        if engine.block_manager.num_used_blocks != 0:
            raise SystemExit("RESULT: FAIL (KV blocks leaked after benchmark)")
        ratio = (
            lora_metrics["output_tokens_per_s"] / base_metrics["output_tokens_per_s"]
            if base_metrics["output_tokens_per_s"] > 0
            else 0.0
        )
        mixed_vs_serial = (
            lora_metrics["output_tokens_per_s"] / serial_metrics["output_tokens_per_s"]
            if serial_metrics["output_tokens_per_s"] > 0
            else 0.0
        )
        payload["throughput"] = {
            "num_requests": args.num_requests,
            "max_new_tokens": args.bench_max_new_tokens,
            "adapter_pattern": ["a", "b"],
            "base": base_metrics,
            "lora": lora_metrics,
            "lora_serial_per_adapter": serial_metrics,
            "lora_vs_base_throughput_ratio": ratio,
            "lora_mixed_vs_serial_throughput_ratio": mixed_vs_serial,
        }
        print(
            f"\nthroughput (num_requests={args.num_requests}, max_new_tokens={args.bench_max_new_tokens}):"
        )
        print(
            "  base : {:.3f} s, {:.2f} tok/s, median TTFT {:.2f} ms".format(
                base_metrics["wall_seconds"],
                base_metrics["output_tokens_per_s"],
                base_metrics["median_ttft_ms"] or 0.0,
            )
        )
        print(
            "  lora mixed (A/B in one continuous batch): {:.3f} s, {:.2f} tok/s, "
            "median TTFT {:.2f} ms".format(
                lora_metrics["wall_seconds"],
                lora_metrics["output_tokens_per_s"],
                lora_metrics["median_ttft_ms"] or 0.0,
            )
        )
        print(
            "  lora serial (all A, then all B): {:.3f} s, {:.2f} tok/s, "
            "median TTFT {:.2f} ms".format(
                serial_metrics["wall_seconds"],
                serial_metrics["output_tokens_per_s"],
                serial_metrics["median_ttft_ms"] or 0.0,
            )
        )
        print(
            f"  lora mixed vs serial: {mixed_vs_serial:.2f}x; lora mixed vs base: {ratio:.2f}x"
        )

    payload["passed"] = all_matched and runner.lora_backend == expected_backend
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    print("RESULT:", "PASS" if payload["passed"] else "FAIL")
    if temp_dir is not None:
        temp_dir.cleanup()
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
