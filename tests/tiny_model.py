"""Tiny randomly initialized Qwen2 model for M1 correctness tests (CPU-friendly)."""

from __future__ import annotations

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM


def make_tiny_model(
    seed: int = 0,
    *,
    num_layers: int = 2,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    vocab_size: int = 128,
    max_position_embeddings: int = 256,
    eos_token_id: int | None = None,
) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=max_position_embeddings,
        eos_token_id=eos_token_id,
    )
    # Eager attention uses the same additive-mask path for both the engine and
    # the HF generate reference, keeping greedy parity deterministic.
    config._attn_implementation = "eager"
    model = Qwen2ForCausalLM(config)
    model.eval()
    return model
