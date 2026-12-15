"""Adapter evaluation entry point (M5).

Usage (normally launched by ``engine.server.training_worker``)::

    python -m training.evaluate_lora --spec /path/to/eval_spec.json

The spec JSON carries ``adapter_dir``, ``base_model``, ``dataset_path``,
``output_path`` and ``threshold``. A deterministic held-out split of the
dataset is scored with the masked next-token loss of the target turns:

    score = exp(-eval_loss) = 1 / perplexity

The adapter passes when ``score >= threshold``. The result JSON written to
``output_path`` has the shape::

    {"score": 0.42, "passed": false,
     "metrics": {"eval_loss": 0.86, "perplexity": 2.37, "score": 0.42, ...}}

Heavy dependencies are imported lazily; the score/format helpers are pure.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from training.dataset import (
    detect_format,
    dpo_fields,
    load_jsonl,
    sft_prompt_and_target,
    split_train_eval,
)


def encode_for_loss(
    prompt_ids: list[int],
    target_ids: list[int],
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    """Concatenate prompt/target and mask prompt positions with -100."""
    if not target_ids:
        raise ValueError("sample has an empty target")
    if len(target_ids) >= max_seq_len:
        target_ids = target_ids[:max_seq_len]
        prompt_ids = []
    else:
        prompt_ids = prompt_ids[: max_seq_len - len(target_ids)]
    return prompt_ids + target_ids, [-100] * len(prompt_ids) + target_ids


def compute_score(eval_loss: float) -> float:
    """Map the held-out loss to a bounded score: ``1 / perplexity``."""
    import math

    return float(math.exp(-float(eval_loss)))


def _build_examples(
    samples: list[dict[str, Any]],
    fmt: str,
    tokenizer: Any,
    max_seq_len: int,
) -> list[tuple[list[int], list[int]]]:
    eos = tokenizer.eos_token_id
    examples: list[tuple[list[int], list[int]]] = []
    for sample in samples:
        if fmt == "dpo":
            prompt, target = dpo_fields(sample)[:2]
        else:
            prompt, target = sft_prompt_and_target(sample, tokenizer)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
        if eos is not None:
            target_ids = target_ids + [eos]
        if not target_ids:
            continue
        examples.append(encode_for_loss(prompt_ids, target_ids, max_seq_len))
    if not examples:
        raise ValueError("no evaluable samples in the held-out split")
    return examples


def evaluate(
    *,
    adapter_dir: str,
    base_model: str,
    dataset_path: str,
    threshold: float,
    max_seq_len: int = 1024,
    seed: int = 0,
    eval_fraction: float = 0.2,
) -> dict[str, Any]:
    """Score an adapter on the held-out split of a dataset."""
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    samples = load_jsonl(dataset_path)
    fmt = detect_format(samples)
    _, eval_samples = split_train_eval(
        samples, seed=seed, eval_fraction=eval_fraction
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=dtype, trust_remote_code=True
    )
    adapter = Path(adapter_dir)
    if (adapter / "adapter_config.json").exists():
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    examples = _build_examples(eval_samples, fmt, tokenizer, max_seq_len)
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for input_ids, labels in examples:
            ids = torch.tensor([input_ids], dtype=torch.long, device=device)
            label_tensor = torch.tensor([labels], dtype=torch.long, device=device)
            outputs = model(input_ids=ids, labels=label_tensor)
            loss = outputs.loss
            if loss is not None and torch.isfinite(loss):
                n_targets = sum(1 for label in labels if label != -100)
                total_loss += float(loss.item()) * n_targets
                total_tokens += n_targets
    if total_tokens == 0:
        raise ValueError("evaluation produced no target tokens")
    mean_loss = total_loss / total_tokens
    score = compute_score(mean_loss)
    return {
        "score": score,
        "passed": bool(score >= threshold),
        "metrics": {
            "eval_loss": mean_loss,
            "perplexity": float(1.0 / score) if score > 0 else None,
            "score": score,
            "threshold": float(threshold),
            "held_out_samples": len(examples),
            "train_split_samples": len(samples) - len(eval_samples),
            "format": fmt,
            "max_seq_len": int(max_seq_len),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Adapter evaluation entry point")
    parser.add_argument("--spec", required=True, help="path to the eval spec JSON")
    args = parser.parse_args(argv)
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    result = evaluate(
        adapter_dir=spec["adapter_dir"],
        base_model=spec["base_model"],
        dataset_path=spec["dataset_path"],
        threshold=float(spec.get("threshold", 0.5)),
        max_seq_len=int(spec.get("max_seq_len", 1024)),
        seed=int(spec.get("seed", 0)),
    )
    output_path = Path(spec["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(output_path)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())
