"""Batched paged KV-cache adapter (M2).

One forward step may contain multiple sequence runs with different start
positions and different numbers of new tokens (decode runs have 1 token,
chunked-prefill runs may have many). HuggingFace attention expects a dense
batch, so queries are left-padded to ``max_query_len``:

- padded query rows are ignored when writing new K/V into the paged buffer;
- each sequence's full prefix is gathered back into a dense
  ``[batch, num_kv_heads, max_kv_len, head_dim]`` tensor, zero-padded on the
  right to ``max_kv_len``;
- the runner supplies an explicit additive 4-D mask that hides both right
  padding and future positions (see ``build_batched_causal_mask``).

The writes and gathers use the sequence's real block table, so KV memory stays
paged while the attention math remains the HuggingFace reference path. M3 will
replace this gather-and-dense-attention path with Triton kernels.
"""

from __future__ import annotations

from typing import Iterable

import torch
from transformers.cache_utils import Cache, DummyLayer


class BatchedPagedKVCache(Cache):
    """Per-step paged cache view over several sequences at once."""

    def __init__(
        self,
        kv_buffer: torch.Tensor,
        block_tables: list[list[int]],
        block_size: int,
        num_layers: int,
        start_positions: list[int],
        num_tokens: list[int],
    ) -> None:
        if kv_buffer.ndim != 5 or kv_buffer.shape[1] != 2:
            raise ValueError(
                "kv_buffer must have shape [num_layers, 2, num_slots, kv_heads, head_dim]"
            )
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if num_layers <= 0 or kv_buffer.shape[0] != num_layers:
            raise ValueError("num_layers does not match kv_buffer.shape[0]")
        batch_size = len(num_tokens)
        if batch_size == 0:
            raise ValueError("batch must contain at least one sequence")
        if len(block_tables) != batch_size or len(start_positions) != batch_size:
            raise ValueError("block_tables/start_positions/num_tokens length mismatch")

        self.kv_buffer = kv_buffer
        self.block_size = block_size
        self.num_layers = num_layers
        self._batch_size = batch_size
        self.num_slots = int(kv_buffer.shape[2])

        self.q_lens = [int(n) for n in num_tokens]
        if any(n <= 0 for n in self.q_lens):
            raise ValueError("num_tokens must be positive for every sequence")
        self.start_positions = [int(s) for s in start_positions]
        if any(s < 0 for s in self.start_positions):
            raise ValueError("start_positions must be non-negative")
        self.end_positions = [
            start + length
            for start, length in zip(self.start_positions, self.q_lens)
        ]
        self.max_query_len = max(self.q_lens)
        self.pad_lens = [self.max_query_len - length for length in self.q_lens]
        self.max_kv_len = max(self.end_positions)

        self.block_tables = [list(int(b) for b in table) for table in block_tables]
        for batch_index, table in enumerate(self.block_tables):
            needed = (self.end_positions[batch_index] + block_size - 1) // block_size
            if len(table) < needed:
                raise ValueError(
                    f"block_table for sequence {batch_index} has {len(table)} blocks, "
                    f"need {needed} for {self.end_positions[batch_index]} tokens "
                    f"(block_size={block_size})"
                )

        super().__init__(layers=[DummyLayer() for _ in range(num_layers)])

        self._write_slots = [
            self._slots_for(self.block_tables[b], range(self.start_positions[b], self.end_positions[b]))
            for b in range(batch_size)
        ]
        self._gather_slots = [
            self._slots_for(self.block_tables[b], range(self.end_positions[b]))
            for b in range(batch_size)
        ]
        self._num_updates = 0

    # ----------------------------------------------------------------- layout
    def _slots_for(self, block_table: list[int], positions: Iterable[int]) -> torch.Tensor:
        slots = []
        for pos in positions:
            block_id = block_table[pos // self.block_size]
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

    def slot_ids(self, batch_index: int) -> list[int]:
        """Physical slots of all positions in ``[0, end_pos)`` for one sequence."""
        return [int(s) for s in self._gather_slots[batch_index].tolist()]

    # ---------------------------------------------------------------- Cache API
    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self._num_updates > 0:
            return max(self.end_positions)
        return max(self.start_positions)

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        return self.max_kv_len, 0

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
        if key_states.ndim != 4 or value_states.ndim != 4:
            raise ValueError("key/value states must be 4-D [batch, heads, seq, dim]")
        if key_states.shape[0] != self._batch_size or value_states.shape[0] != self._batch_size:
            raise ValueError("batch size does not match cache batch size")
        if key_states.shape[2] != self.max_query_len or value_states.shape[2] != self.max_query_len:
            raise ValueError(
                f"expected {self.max_query_len} query positions, got "
                f"{key_states.shape[2]} (k) / {value_states.shape[2]} (v)"
            )
        if key_states.shape[1] != value_states.shape[1]:
            raise ValueError("key/value head counts differ")

        kv_heads = int(key_states.shape[1])
        head_dim = int(key_states.shape[3])
        dtype = self.kv_buffer.dtype
        device = self.kv_buffer.device
        key_out = torch.zeros(
            (self._batch_size, kv_heads, self.max_kv_len, head_dim),
            dtype=dtype,
            device=device,
        )
        value_out = torch.zeros_like(key_out)

        for b in range(self._batch_size):
            pad = self.pad_lens[b]
            end = self.end_positions[b]
            # Keep only the real (non-padded) query positions for this sequence.
            k_src = key_states[b, :, pad:, :].transpose(0, 1).to(dtype)
            v_src = value_states[b, :, pad:, :].transpose(0, 1).to(dtype)
            self.kv_buffer[layer_idx, 0].index_copy_(0, self._write_slots[b], k_src)
            self.kv_buffer[layer_idx, 1].index_copy_(0, self._write_slots[b], v_src)

            gathered_k = self.kv_buffer[layer_idx, 0].index_select(0, self._gather_slots[b])
            gathered_v = self.kv_buffer[layer_idx, 1].index_select(0, self._gather_slots[b])
            # [end, kv_heads, head_dim] -> [kv_heads, end, head_dim]
            key_out[b, :, :end, :] = gathered_k.transpose(0, 1)
            value_out[b, :, :end, :] = gathered_v.transpose(0, 1)

        self._num_updates += 1
        return key_out, value_out
