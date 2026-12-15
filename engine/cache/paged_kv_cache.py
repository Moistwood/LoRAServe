"""Paged KV cache adapter for the M1 reference engine.

The engine owns one flat KV buffer of shape::

    [num_layers, 2, num_blocks * block_size, num_kv_heads, head_dim]

A sequence's ``block_table`` maps logical token positions to physical blocks; its
linear slice inside the buffer is ``block_table[pos // block_size] * block_size
+ pos % block_size``.

``PagedKVCache`` is a :class:`transformers.cache_utils.Cache` subclass used for a
single forward step of a single sequence. On every layer's ``update`` call it

1. writes the new key/value states into their paged slots, and
2. gathers the whole prefix (including the new tokens) back into a contiguous
   ``[1, num_kv_heads, kv_len, head_dim]`` tensor for the HuggingFace attention
   implementation.

Gathering the prefix keeps the attention math identical to the HuggingFace
reference path, so M1 can verify token-for-token greedy parity before M3 swaps
in the Triton paged-attention kernel.
"""

from __future__ import annotations

from typing import Iterable

import torch
from transformers.cache_utils import Cache, DummyLayer


class PagedKVCache(Cache):
    """Per-step cache view over a paged KV buffer.

    Args:
        kv_buffer: tensor ``[num_layers, 2, num_slots, num_kv_heads, head_dim]``.
        block_table: logical-block -> physical-block ids for one sequence.
        block_size: tokens per physical block.
        num_layers: number of decoder layers (one entry per layer in the base
            ``Cache.layers`` list, so ``len(cache)`` matches the model).
        start_pos: position of the first token processed in this step
            (i.e. the number of tokens cached before this step).
        num_tokens: number of tokens processed in this step.
    """

    def __init__(
        self,
        kv_buffer: torch.Tensor,
        block_table: list[int],
        block_size: int,
        num_layers: int,
        start_pos: int,
        num_tokens: int,
    ) -> None:
        if kv_buffer.ndim != 5 or kv_buffer.shape[1] != 2:
            raise ValueError(
                "kv_buffer must have shape [num_layers, 2, num_slots, kv_heads, head_dim]"
            )
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if num_layers <= 0 or kv_buffer.shape[0] != num_layers:
            raise ValueError("num_layers does not match kv_buffer.shape[0]")
        if start_pos < 0:
            raise ValueError("start_pos must be non-negative")
        if num_tokens <= 0:
            raise ValueError("num_tokens must be positive")

        end_pos = start_pos + num_tokens
        needed_blocks = (end_pos + block_size - 1) // block_size
        if len(block_table) < needed_blocks:
            raise ValueError(
                f"block_table has {len(block_table)} blocks, need {needed_blocks} "
                f"for {end_pos} tokens (block_size={block_size})"
            )

        # ``Cache.__init__`` requires either layers or a replicate class. We use
        # one DummyLayer per decoder layer so that base helpers relying on
        # ``len(cache)`` keep working; ``update`` below overrides the actual
        # storage path.
        super().__init__(layers=[DummyLayer() for _ in range(num_layers)])

        self.kv_buffer = kv_buffer
        self.block_table = [int(b) for b in block_table]
        self.block_size = block_size
        self.num_layers = num_layers
        self.start_pos = start_pos
        self.num_tokens = num_tokens
        self.end_pos = end_pos
        self.kv_length = end_pos
        self.num_slots = int(kv_buffer.shape[2])

        self._write_slots = self._slots_for(range(start_pos, end_pos))
        self._gather_slots = self._slots_for(range(end_pos))
        self._num_updates = 0

    # ----------------------------------------------------------------- layout
    def _slots_for(self, positions: Iterable[int]) -> torch.Tensor:
        slots = []
        for pos in positions:
            block_id = self.block_table[pos // self.block_size]
            if block_id < 0:
                raise ValueError(f"negative physical block id: {block_id}")
            slot = block_id * self.block_size + (pos % self.block_size)
            if slot >= self.num_slots or slot < 0:
                raise ValueError(
                    f"slot {slot} for position {pos} is out of range "
                    f"(num_slots={self.num_slots})"
                )
            slots.append(slot)
        return torch.tensor(slots, dtype=torch.long, device=self.kv_buffer.device)

    def slot_ids(self) -> list[int]:
        """Physical slots of all positions in ``[0, end_pos)`` (debug/tests)."""
        return [int(s) for s in self._gather_slots.tolist()]

    # ---------------------------------------------------------------- Cache API
    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Tokens cached before this step (or after it, once updated)."""
        return self.kv_length if self._num_updates > 0 else self.start_pos

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        """Return ``(kv_length, kv_offset)`` for HuggingFace mask builders.

        The reference engine builds its mask explicitly, but keeping this method
        accurate makes the cache compatible with ``create_causal_mask`` should a
        later path rely on it.
        """
        return self.start_pos + query_length, 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError(f"layer_idx {layer_idx} out of range")
        if key_states.shape[0] != 1 or value_states.shape[0] != 1:
            raise ValueError("PagedKVCache (M1) supports batch size 1 only")
        if key_states.shape[2] != self.num_tokens or value_states.shape[2] != self.num_tokens:
            raise ValueError(
                f"expected {self.num_tokens} new tokens, got "
                f"{key_states.shape[2]} (k) / {value_states.shape[2]} (v)"
            )

        # key/value states: [1, kv_heads, num_tokens, head_dim]
        # paged slots:      [num_slots, kv_heads, head_dim]
        k_src = key_states[0].transpose(0, 1).to(self.kv_buffer.dtype)
        v_src = value_states[0].transpose(0, 1).to(self.kv_buffer.dtype)
        self.kv_buffer[layer_idx, 0].index_copy_(0, self._write_slots, k_src)
        self.kv_buffer[layer_idx, 1].index_copy_(0, self._write_slots, v_src)

        gathered_k = self.kv_buffer[layer_idx, 0].index_select(0, self._gather_slots)
        gathered_v = self.kv_buffer[layer_idx, 1].index_select(0, self._gather_slots)
        # [kv_len, kv_heads, head_dim] -> [1, kv_heads, kv_len, head_dim]
        key_out = gathered_k.unsqueeze(0).transpose(1, 2)
        value_out = gathered_v.unsqueeze(0).transpose(1, 2)

        self._num_updates += 1
        return key_out, value_out
