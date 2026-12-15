"""QLoRA training entry point (M5).

Usage (normally launched by ``engine.server.training_worker``)::

    python -m training.train_lora --spec /path/to/spec.json

The spec JSON carries ``dataset_path``, ``output_dir``, ``base_model``,
``adapter_name`` and ``hyperparams`` (rank, lora_alpha, lora_dropout, epochs,
learning_rate, batch_size, max_seq_len, seed). Training is QLoRA when CUDA and
bitsandbytes are available, otherwise LoRA in float16/float32 on CPU/GPU.

Heavy dependencies (torch, transformers, peft, datasets) are imported lazily so
the rest of the platform works without a GPU stack installed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from training.dataset import (
    detect_format,
    load_jsonl,
    sft_prompt_and_target,
    split_train_eval,
)


def _write_progress(path: str | None, value: float) -> None:
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps({"progress": max(0.0, min(1.0, float(value)))}))
    tmp.replace(target)


def _encode_supervised(
    tokenizer: Any,
    prompt: str,
    target: str,
    max_seq_len: int,
) -> dict[str, list[int]]:
    """Tokenize a prompt/target pair and mask prompt tokens in the labels."""
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
    eos = tokenizer.eos_token_id
    if eos is not None:
        target_ids = target_ids + [eos]
    if not target_ids:
        target_ids = [tokenizer.bos_token_id or 0]
    input_ids = (prompt_ids + target_ids)[:max_seq_len]
    labels = ([-100] * len(prompt_ids) + target_ids)[:max_seq_len]
    if not any(label != -100 for label in labels):
        # Truncation cut off the whole target: keep at least one target token.
        keep = min(len(prompt_ids), max(0, max_seq_len - 1))
        input_ids = prompt_ids[:keep] + target_ids[:1]
        labels = [-100] * keep + target_ids[:1]
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def build_training_dataset(
    samples: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
):
    """Assemble a torch Dataset of tokenized supervised examples."""
    import torch

    encoded = []
    for sample in samples:
        prompt, target = sft_prompt_and_target(sample, tokenizer)
        encoded.append(_encode_supervised(tokenizer, prompt, target, max_seq_len))

    class _Dataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(encoded)

        def __getitem__(self, index: int) -> dict[str, list[int]]:
            return encoded[index]

    return _Dataset()


def _load_base_model(base_model: str):
    """Load the base model + tokenizer, using 4-bit QLoRA on CUDA if possible."""
    import os

    # Transformers 5.x may try to pull fused rotary kernels from the HF Hub;
    # disable that so offline/local checkpoints work on the pure torch path.
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if torch.cuda.is_available():
        try:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            kwargs["device_map"] = "auto"
            tokenizer.padding_side = "right"
        except Exception:  # noqa: BLE001 - fall back to fp16 LoRA without bitsandbytes
            kwargs["torch_dtype"] = dtype
    else:
        kwargs["torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    if "device_map" not in kwargs:
        model = model.to("cpu")
    model.config.use_cache = False
    return model, tokenizer


def _train_sft(spec: dict[str, Any], samples: list[dict[str, Any]]) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        DataCollatorForSeq2Seq,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    hyper = spec.get("hyperparams", {})
    base_model = spec["base_model"]
    max_seq_len = int(hyper.get("max_seq_len", 1024))
    progress_path = spec.get("progress_path")
    model, tokenizer = _load_base_model(base_model)
    if torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=int(hyper.get("rank", 8)),
        lora_alpha=int(hyper.get("lora_alpha", 16)),
        lora_dropout=float(hyper.get("lora_dropout", 0.05)),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    dataset = build_training_dataset(samples, tokenizer, max_seq_len)

    class _ProgressCallback(TrainerCallback):
        def _report(self, state) -> None:
            total = max(1, int(state.max_steps or 1))
            step = int(state.global_step or 0)
            _write_progress(progress_path, min(0.99, step / total))

        def on_train_begin(self, args, state, control, **kwargs):
            _write_progress(progress_path, 0.0)

        def on_step_end(self, args, state, control, **kwargs):
            self._report(state)

        def on_epoch_end(self, args, state, control, **kwargs):
            self._report(state)

    output_dir = Path(spec["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir / ".trainer"),
        num_train_epochs=float(hyper.get("epochs", 1.0)),
        per_device_train_batch_size=int(hyper.get("batch_size", 1)),
        learning_rate=float(hyper.get("learning_rate", 2e-4)),
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        seed=int(hyper.get("seed", 0)),
        data_seed=int(hyper.get("seed", 0)),
        gradient_accumulation_steps=1,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        fp16=bool(torch.cuda.is_available()),
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, padding=True, label_pad_token_id=-100
        ),
        callbacks=[_ProgressCallback()],
    )
    result = trainer.train()
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    train_loss = float(getattr(result, "training_loss", 0.0) or 0.0)
    minutes = float(getattr(result, "metrics", {}).get("train_runtime", 0.0) or 0.0) / 60.0
    return {
        "train_loss": train_loss,
        "train_runtime_minutes": round(minutes, 3),
        "samples": len(samples),
        "steps": int(trainer.state.global_step or 0),
    }


def _train_dpo(spec: dict[str, Any], samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Preference optimization with TRL's DPO trainer (optional dependency)."""
    try:
        from datasets import Dataset
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "DPO training requires the 'datasets' and 'trl' packages"
        ) from exc
    hyper = spec.get("hyperparams", {})
    output_dir = Path(spec["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    from training.dataset import dpo_fields

    rows = []
    for sample in samples:
        prompt, chosen, rejected = dpo_fields(sample)
        rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    dataset = Dataset.from_list(rows)
    model, tokenizer = _load_base_model(spec["base_model"])
    args = DPOConfig(
        output_dir=str(output_dir / ".trainer"),
        num_train_epochs=float(hyper.get("epochs", 1.0)),
        per_device_train_batch_size=int(hyper.get("batch_size", 1)),
        learning_rate=float(hyper.get("learning_rate", 5e-5)),
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        seed=int(hyper.get("seed", 0)),
        max_length=int(hyper.get("max_seq_len", 1024)),
    )
    trainer = DPOTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    result = trainer.train()
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return {
        "train_loss": float(getattr(result, "training_loss", 0.0) or 0.0),
        "samples": len(samples),
        "steps": int(trainer.state.global_step or 0),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QLoRA/LoRA training entry point")
    parser.add_argument("--spec", required=True, help="path to the job spec JSON")
    args = parser.parse_args(argv)
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    samples = load_jsonl(spec["dataset_path"])
    fmt = detect_format(samples)
    progress_path = spec.get("progress_path")
    _write_progress(progress_path, 0.0)
    # Hold out the same eval split that ``training.evaluate_lora`` will score,
    # so the reported score is measured on examples the adapter never trained on.
    hyperparams = spec.get("hyperparams", {})
    train_samples, _ = split_train_eval(
        samples,
        seed=int(hyperparams.get("seed", 0)),
        eval_fraction=float(hyperparams.get("eval_fraction", 0.2)),
    )
    if fmt == "dpo":
        metrics = _train_dpo(spec, train_samples)
    else:
        metrics = _train_sft(spec, train_samples)
    metrics["format"] = fmt
    metrics["held_out_samples"] = len(samples) - len(train_samples)
    metrics["base_model"] = spec["base_model"]
    output_dir = Path(spec["output_dir"])
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    _write_progress(progress_path, 1.0)
    print(json.dumps(metrics))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())
