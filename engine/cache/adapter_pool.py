"""LoRA adapter memory pool (M3).

Contract
--------
- GPU slots hold fixed-rank adapter weights indexed by slot id.
- Cold adapters are kept in CPU pinned memory and loaded on demand.
- A slot with ``ref_count > 0`` is pinned by an in-flight batch and must not
  be evicted.
- H2D / D2H copies run on a dedicated CUDA stream and are synchronized with
  the compute stream through events.

The GPU copy logic is intentionally left for M3; this module only sketches
the state machine so callers can depend on stable names.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class AdapterState(Enum):
    CPU = "cpu"
    LOADING = "loading"
    GPU_RESIDENT = "gpu_resident"
    EVICTING = "evicting"


@dataclass
class AdapterSlot:
    slot_id: int
    adapter_id: str | None = None
    state: AdapterState = AdapterState.CPU
    ref_count: int = 0


class AdapterPool:
    def __init__(self, num_gpu_slots: int) -> None:
        if num_gpu_slots <= 0:
            raise ValueError("num_gpu_slots must be positive")
        self.num_gpu_slots = num_gpu_slots
        self.slots: list[AdapterSlot] = [AdapterSlot(i) for i in range(num_gpu_slots)]

    def register(self, adapter_id: str) -> None:
        """Register adapter metadata and load its CPU copy."""
        raise NotImplementedError("AdapterPool.register is planned for M3")

    def acquire(self, adapter_id: str) -> int:
        """Pin the adapter for the next batch and return its GPU slot id."""
        raise NotImplementedError("AdapterPool.acquire is planned for M3")

    def release(self, adapter_id: str) -> None:
        """Drop a batch reference; idle slots become eviction candidates."""
        raise NotImplementedError("AdapterPool.release is planned for M3")

    def evict_idle(self) -> int:
        """Evict LRU idle GPU slots to CPU pinned memory; returns count evicted."""
        raise NotImplementedError("AdapterPool.evict_idle is planned for M3")
