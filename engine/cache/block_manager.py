"""Paged KV-cache block manager.

This module only tracks physical block ids and reference counts. The actual
KV tensors live in the model runner / KV cache buffer and are indexed by the
linear slot returned from :meth:`BlockManager.slot_for`.

A block may be shared by multiple sequences through :meth:`fork` (used for
prefix sharing / copy-on-write later). The block is returned to the free pool
only when its reference count drops to zero.
"""

from __future__ import annotations

from collections import deque


class OutOfMemoryError(RuntimeError):
    """Raised when no KV blocks are available."""


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int = 16) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free: deque[int] = deque(range(num_blocks))
        self._ref_counts: list[int] = [0] * num_blocks
        self._num_free = num_blocks

    # ------------------------------------------------------------------ stats
    @property
    def num_free_blocks(self) -> int:
        return self._num_free

    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - self._num_free

    def _check_block(self, block_id: int) -> None:
        if not 0 <= block_id < self.num_blocks:
            raise ValueError(f"block id out of range: {block_id}")
        if self._ref_counts[block_id] == 0:
            raise ValueError(f"block {block_id} is not allocated")

    # --------------------------------------------------------------- allocate
    def can_allocate(self, num_blocks: int) -> bool:
        if num_blocks < 0:
            raise ValueError("num_blocks must be non-negative")
        return self._num_free >= num_blocks

    def allocate(self) -> int:
        """Allocate one physical block with ref_count = 1."""
        if self._num_free == 0:
            raise OutOfMemoryError(
                f"out of KV blocks: all {self.num_blocks} blocks are in use"
            )
        block_id = self._free.popleft()
        self._ref_counts[block_id] = 1
        self._num_free -= 1
        return block_id

    def allocate_blocks(self, num_blocks: int) -> list[int]:
        """Allocate ``num_blocks`` blocks atomically.

        If not enough blocks are free, nothing is allocated and
        :class:`OutOfMemoryError` is raised.
        """
        if num_blocks < 0:
            raise ValueError("num_blocks must be non-negative")
        if num_blocks > self._num_free:
            raise OutOfMemoryError(
                f"requested {num_blocks} KV blocks, only {self._num_free} free"
            )
        return [self.allocate() for _ in range(num_blocks)]

    # ------------------------------------------------------------------- free
    def free(self, block_id: int) -> None:
        """Release one reference; the block is recycled when ref_count hits 0."""
        self._check_block(block_id)
        self._ref_counts[block_id] -= 1
        if self._ref_counts[block_id] == 0:
            self._free.append(block_id)
            self._num_free += 1

    def free_blocks(self, block_ids: list[int]) -> None:
        """Release one reference to each block, validating all ids first."""
        ids = list(block_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate block ids in free_blocks")
        for block_id in ids:
            self._check_block(block_id)
        for block_id in ids:
            self.free(block_id)

    # ------------------------------------------------------------------- fork
    def fork(self, block_id: int) -> int:
        """Add one reference to an allocated block (copy-on-write sharing)."""
        self._check_block(block_id)
        self._ref_counts[block_id] += 1
        return block_id

    def fork_blocks(self, block_ids: list[int]) -> list[int]:
        """Add one reference to each block, validating all ids first."""
        ids = list(block_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate block ids in fork_blocks")
        for block_id in ids:
            self._check_block(block_id)
        for block_id in ids:
            self._ref_counts[block_id] += 1
        return ids

    # ------------------------------------------------------------------ query
    def ref_count(self, block_id: int) -> int:
        if not 0 <= block_id < self.num_blocks:
            raise ValueError(f"block id out of range: {block_id}")
        return self._ref_counts[block_id]

    def is_allocated(self, block_id: int) -> bool:
        if not 0 <= block_id < self.num_blocks:
            raise ValueError(f"block id out of range: {block_id}")
        return self._ref_counts[block_id] > 0

    def slot_for(self, block_id: int, offset: int) -> int:
        """Linear KV slot for a token inside an allocated block."""
        self._check_block(block_id)
        if not 0 <= offset < self.block_size:
            raise IndexError(
                f"offset {offset} out of range for block_size {self.block_size}"
            )
        return block_id * self.block_size + offset

    def num_blocks_for_tokens(self, num_tokens: int) -> int:
        if num_tokens < 0:
            raise ValueError("num_tokens must be non-negative")
        return (num_tokens + self.block_size - 1) // self.block_size

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"BlockManager(num_blocks={self.num_blocks}, "
            f"block_size={self.block_size}, free={self._num_free})"
        )
