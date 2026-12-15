"""Pure dataset helpers shared by training and evaluation scripts (M5).

These functions have no torch/PEFT dependency so they can be unit tested in a
plain Python environment.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a validated dataset file (see ``engine.server.datasets``)."""
    samples: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                sample = json.loads(line)
                if not isinstance(sample, dict):
                    raise ValueError("dataset sample must be a JSON object")
                samples.append(sample)
    if not samples:
        raise ValueError(f"dataset {path} contains no samples")
    return samples


def detect_format(samples: list[dict[str, Any]]) -> str:
    """Infer the sample format from the shape of the first sample."""
    first = samples[0]
    if all(key in first for key in ("prompt", "chosen", "rejected")):
        return "dpo"
    if "messages" in first:
        return "tool_call" if "tools" in first else "sft"
    raise ValueError("unrecognized dataset sample shape")


def _plain_chat(messages: list[dict[str, Any]]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


def render_chat(
    messages: list[dict[str, Any]],
    tokenizer: Any = None,
    tools: list[Any] | None = None,
) -> str:
    """Render chat messages, preferring the model's chat template."""
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        try:
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
            if tools:
                kwargs["tools"] = tools
            return tokenizer.apply_chat_template(messages, **kwargs)
        except Exception:  # noqa: BLE001, S110 - fall back to a plain rendering
            pass
    return _plain_chat(messages)


def sft_prompt_and_target(
    sample: dict[str, Any],
    tokenizer: Any = None,
) -> tuple[str, str]:
    """Split an SFT/tool_call sample into prompt text and assistant target.

    The target is the final assistant message; the prompt renders everything
    before that message with the generation prompt.
    """
    messages = sample.get("messages")
    if not isinstance(messages, list):
        raise TypeError("sample has no messages")
    target_index = None
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "assistant":
            target_index = index
            break
    if target_index is None:
        raise ValueError("sample has no assistant message")
    target = str(messages[target_index]["content"])
    prefix = messages[:target_index]
    tools = sample.get("tools")
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        try:
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if tools:
                kwargs["tools"] = tools
            prompt = tokenizer.apply_chat_template(prefix, **kwargs)
        except Exception:  # noqa: BLE001
            prompt = render_chat(prefix, tokenizer) + "\nassistant: "
    else:
        prompt = render_chat(prefix, tokenizer) + "\nassistant: "
    return prompt, target


def dpo_fields(sample: dict[str, Any]) -> tuple[str, str, str]:
    """Return ``(prompt, chosen, rejected)`` for a preference sample."""
    return (
        str(sample["prompt"]),
        str(sample["chosen"]),
        str(sample["rejected"]),
    )


def split_train_eval(
    samples: list[dict[str, Any]],
    *,
    seed: int = 0,
    eval_fraction: float = 0.2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically hold out ``eval_fraction`` of samples for evaluation.

    There is always at least one training sample and (for multi-sample
    datasets) at least one evaluation sample.
    """
    if not samples:
        raise ValueError("cannot split an empty dataset")
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) == 1:
        return shuffled, list(shuffled)
    n_eval = max(1, round(len(shuffled) * eval_fraction))
    n_eval = min(n_eval, len(shuffled) - 1)
    return shuffled[n_eval:], shuffled[:n_eval]
