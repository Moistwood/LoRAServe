"""M1 acceptance: greedy parity between the paged engine and HuggingFace generate.

Loads a real Qwen2.5 model once, then for several prompts compares the engine's
greedy output token-for-token against `model.generate(do_sample=False)`.

Usage:
    python benchmarks/parity_check.py --model Qwen/Qwen2.5-0.5B-Instruct \
        --max-new-tokens 16

Exit code is non-zero if any prompt mismatches.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.config import EngineConfig
from engine.engine import Engine
from engine.model.runner import ModelRunner
from engine.types import Request, SamplingParams

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPTS = [
    "请用三句话解释什么是 KV Cache。",
    "Write a Python function that returns the nth Fibonacci number.",
    "LoRA 微调相比全量微调的优势是什么？请分点说明。",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_new_tokens <= 0:
        raise SystemExit("--max-new-tokens must be positive")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model.to(device)
    model.eval()
    if device == "cuda":
        print(f"device: {torch.cuda.get_device_name(0)}")

    config = EngineConfig(
        model_name=args.model,
        block_size=16,
        num_gpu_blocks=1024,
        max_model_len=2048,
        dtype="float16" if device == "cuda" else "float32",
    )
    runner = ModelRunner(config)
    runner.load(model=model, tokenizer=tokenizer, device=device)
    engine = Engine(config, runner=runner)

    all_ok = True
    for prompt in PROMPTS:
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = inputs.input_ids
        prompt_ids = input_ids[0].tolist()

        start = time.perf_counter()
        with torch.no_grad():
            hf_out = model.generate(
                input_ids=input_ids.to(device),
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                # Qwen2.5's generation_config sets repetition_penalty=1.1, which
                # generate() applies even in greedy mode. The engine implements
                # pure argmax, so disable it for a like-for-like comparison.
                repetition_penalty=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )
        hf_tokens = hf_out[0, len(prompt_ids):].tolist()

        begin = time.perf_counter()
        sequence = engine.generate(
            Request(
                prompt_ids=prompt_ids,
                sampling_params=SamplingParams(
                    temperature=0.0, max_tokens=args.max_new_tokens
                ),
            )
        )
        engine_tokens = sequence.generated_ids

        ok = hf_tokens == engine_tokens
        all_ok &= ok
        print(
            f"\nprompt: {prompt!r}\n"
            f"prompt_tokens: {len(prompt_ids)}\n"
            f"hf:     {hf_tokens}\n"
            f"engine: {engine_tokens}\n"
            f"match:  {ok}  "
            f"(hf {time.perf_counter() - start:.2f}s, engine {time.perf_counter() - begin:.2f}s)"
        )

    print("\nRESULT:", "PASS" if all_ok else "FAIL")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
