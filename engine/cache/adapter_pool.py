"""LoRA adapter memory pool (M3).

Contract
--------
- GPU slots hold fixed-rank adapter weights indexed by slot id.
- Cold adapters are kept in CPU pinned memory and loaded on demand.
- A slot with ``ref_count > 0`` is pinned by an in-flight batch and must not
  be evicted.
- H2D / D2H copies run on a dedicated CUDA stream and are synchronized with
  the compute stream through events.

Layout
------
For every module name in a pool, two dense tensors are allocated on the
device::

    A_pool: [num_gpu_slots, rank, in_features]
    B_pool: [num_gpu_slots, out_features, rank]

Slot ``s`` holds that adapter's ``A`` / ``B`` for the module.  Slots that
were never filled (for example an adapter that does not target that module)
stay zero, so they contribute a zero delta.

States of an adapter are observed through :meth:`AdapterPool.status`:
``CPU -> LOADING -> GPU_RESIDENT -> EVICTING -> CPU``.  ``prefetch`` starts
an asynchronous H2D load; ``acquire`` waits for completion and pins the slot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

try:  # torch is optional at import time so pure-Python tooling can import this module
    import torch
except ImportError:  # pragma: no cover - exercised only in torch-less environments
    torch = None  # type: ignore[assignment]


class AdapterState(Enum):
    CPU = "cpu"
    LOADING = "loading"
    GPU_RESIDENT = "gpu_resident"
    EVICTING = "evicting"


class AdapterPoolError(RuntimeError):
    """Base error for invalid adapter-pool operations."""


class AdapterPoolFullError(AdapterPoolError):
    """Raised when every GPU slot is pinned by an in-flight batch."""


class AdapterNotFoundError(AdapterPoolError):
    """Raised when an adapter id was never registered."""


class DuplicateAdapterError(AdapterPoolError):
    """Raised when registering an adapter id that already exists."""


@dataclass
class AdapterSlot:
    slot_id: int
    adapter_id: str | None = None
    state: AdapterState = AdapterState.CPU
    ref_count: int = 0
    last_used: int = 0
    event: Any = field(default=None, repr=False, compare=False)


@dataclass
class _AdapterRecord:
    adapter_id: str
    rank: int
    alpha: float
    scale: float
    # module name -> (A [rank, in], B [out, rank]) on CPU (pinned when CUDA)
    weights: dict[str, tuple[Any, Any]]


class AdapterPool:
    def __init__(
        self,
        num_gpu_slots: int,
        *,
        rank: int | None = None,
        device: str | Any = "cpu",
        dtype: Any | None = None,
    ) -> None:
        if num_gpu_slots <= 0:
            raise ValueError("num_gpu_slots must be positive")
        if rank is not None:
            if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
                raise ValueError(f"rank must be a positive int, got {rank!r}")
        if torch is None:
            raise ImportError("AdapterPool requires PyTorch to be installed")
        if dtype is not None and not dtype.is_floating_point:
            raise ValueError(f"dtype must be floating point, got {dtype!r}")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("AdapterPool requested CUDA but CUDA is not available")
        self.num_gpu_slots = num_gpu_slots
        self.rank: int | None = rank
        self.dtype: Any | None = dtype
        self.slots: list[AdapterSlot] = [AdapterSlot(i) for i in range(num_gpu_slots)]
        self._adapters: dict[str, _AdapterRecord] = {}
        self._module_shapes: dict[str, tuple[int, int]] = {}
        self._gpu_a: dict[str, Any] = {}
        self._gpu_b: dict[str, Any] = {}
        self._tick = 0
        self._copy_stream = (
            torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        )
        self._scale_cache: Any = None
        self._scales_dirty = True

    # ------------------------------------------------------------------ helpers
    def has_adapter(self, adapter_id: str) -> bool:
        """Return whether ``adapter_id`` has registered weights in the pool."""
        return adapter_id in self._adapters

    @property
    def use_pinned_memory(self) -> bool:
        return self.device.type == "cuda"

    @property
    def module_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._module_shapes))

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def _find_slot(self, adapter_id: str) -> AdapterSlot | None:
        for slot in self.slots:
            if slot.adapter_id == adapter_id:
                return slot
        return None

    def _record(self, adapter_id: str) -> _AdapterRecord:
        record = self._adapters.get(adapter_id)
        if record is None:
            raise AdapterNotFoundError(f"adapter {adapter_id!r} is not registered")
        return record

    def _copy_to_cpu(self, tensor: Any, dtype: Any) -> Any:
        # Always clone: .to("cpu") is a no-op for an already-CPU tensor, and the
        # pool must own its copy so caller mutations cannot alter registered weights.
        out = tensor.detach().to(device="cpu", dtype=dtype).contiguous().clone()
        if self.use_pinned_memory:
            try:
                out = out.pin_memory()
            except RuntimeError:  # pragma: no cover - driver without pinned support
                pass
        return out

    def _allocate_slot(self) -> AdapterSlot:
        for slot in self.slots:
            if slot.adapter_id is None and slot.state == AdapterState.CPU:
                return slot
        idle = [
            slot
            for slot in self.slots
            if slot.state == AdapterState.GPU_RESIDENT and slot.ref_count == 0
        ]
        if idle:
            victim = min(idle, key=lambda slot: slot.last_used)
            self._evict_slot(victim)
            return victim
        raise AdapterPoolFullError(
            "all GPU slots are pinned by in-flight batches; cannot load another adapter"
        )

    def _start_load(self, record: _AdapterRecord) -> AdapterSlot:
        slot = self._allocate_slot()
        slot.adapter_id = record.adapter_id
        slot.state = AdapterState.LOADING
        slot.ref_count = 0
        slot.event = None
        self._scales_dirty = True

        if self._copy_stream is not None:
            event = torch.cuda.Event()
            with torch.cuda.stream(self._copy_stream):
                for module_name, (cpu_a, cpu_b) in record.weights.items():
                    self._gpu_a[module_name][slot.slot_id].copy_(cpu_a, non_blocking=True)
                    self._gpu_b[module_name][slot.slot_id].copy_(cpu_b, non_blocking=True)
                event.record(self._copy_stream)
            slot.event = event
        else:
            for module_name, (cpu_a, cpu_b) in record.weights.items():
                self._gpu_a[module_name][slot.slot_id].copy_(cpu_a)
                self._gpu_b[module_name][slot.slot_id].copy_(cpu_b)
        return slot

    def _wait_for_load(self, slot: AdapterSlot) -> None:
        if slot.state != AdapterState.LOADING:
            return
        if slot.event is not None:
            slot.event.synchronize()
            torch.cuda.current_stream(self.device).wait_event(slot.event)
        slot.event = None
        slot.state = AdapterState.GPU_RESIDENT

    def _evict_slot(self, slot: AdapterSlot) -> None:
        if slot.adapter_id is None:
            slot.state = AdapterState.CPU
            return
        if slot.state != AdapterState.GPU_RESIDENT:
            raise AdapterPoolError(
                f"cannot evict slot {slot.slot_id} in state {slot.state.value}"
            )
        if slot.ref_count > 0:
            raise AdapterPoolError(f"slot {slot.slot_id} is pinned by in-flight batches")
        record = self._record(slot.adapter_id)
        slot.state = AdapterState.EVICTING
        if self._copy_stream is not None:
            event = torch.cuda.Event()
            with torch.cuda.stream(self._copy_stream):
                for module_name, (cpu_a, cpu_b) in record.weights.items():
                    cpu_a.copy_(self._gpu_a[module_name][slot.slot_id], non_blocking=True)
                    cpu_b.copy_(self._gpu_b[module_name][slot.slot_id], non_blocking=True)
                event.record(self._copy_stream)
            event.synchronize()
            torch.cuda.current_stream(self.device).wait_event(event)
        slot.adapter_id = None
        slot.state = AdapterState.CPU
        slot.ref_count = 0
        slot.last_used = 0
        slot.event = None
        self._scales_dirty = True

    # ------------------------------------------------------------------- public
    def register(
        self,
        adapter_id: str,
        weights: Mapping[str, tuple[Any, Any]],
        *,
        rank: int,
        alpha: float,
    ) -> None:
        """Register adapter weights and keep a CPU (pinned on CUDA) copy.

        ``weights`` maps a model module name (for example
        ``model.layers.0.self_attn.q_proj``) to ``(A, B)`` with shapes
        ``[rank, in_features]`` and ``[out_features, rank]``.
        """
        if not isinstance(adapter_id, str) or not adapter_id.strip():
            raise ValueError("adapter_id must be a non-empty string")
        if adapter_id in self._adapters:
            raise DuplicateAdapterError(f"adapter {adapter_id!r} is already registered")
        if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
            raise ValueError(f"rank must be a positive int, got {rank!r}")
        if self.rank is not None and rank != self.rank:
            raise ValueError(f"adapter rank {rank} does not match pool rank {self.rank}")
        if (
            not isinstance(alpha, (int, float))
            or isinstance(alpha, bool)
            or not math.isfinite(float(alpha))
            or alpha <= 0
        ):
            raise ValueError(f"alpha must be a positive finite number, got {alpha!r}")
        if not weights:
            raise ValueError("weights must contain at least one module")

        first = next(iter(weights.values()))
        if not isinstance(first, (tuple, list)) or len(first) != 2:
            raise ValueError("weights values must be (A, B) pairs")
        if self.dtype is None:
            target_dtype = first[0].dtype
            if not target_dtype.is_floating_point:
                raise ValueError(f"weights must be floating point, got {target_dtype!r}")
        else:
            target_dtype = self.dtype

        prepared: dict[str, tuple[Any, Any]] = {}
        new_shapes: dict[str, tuple[int, int]] = {}
        for module_name, pair in weights.items():
            if not isinstance(module_name, str) or not module_name:
                raise ValueError(f"invalid module name {module_name!r}")
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"weights for {module_name!r} must be an (A, B) pair")
            a, b = pair
            if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
                raise ValueError(f"weights for {module_name!r} must be torch tensors")
            if a.ndim != 2 or b.ndim != 2:
                raise ValueError(
                    f"weights for {module_name!r} must be 2-D (got A {tuple(a.shape)}, "
                    f"B {tuple(b.shape)})"
                )
            if not a.dtype.is_floating_point or not b.dtype.is_floating_point:
                raise ValueError(f"weights for {module_name!r} must be floating point")
            if a.shape[0] != rank or b.shape[1] != rank:
                raise ValueError(
                    f"weights for {module_name!r} do not match rank {rank}: "
                    f"A {tuple(a.shape)}, B {tuple(b.shape)}"
                )
            shape = (int(a.shape[1]), int(b.shape[0]))
            known = self._module_shapes.get(module_name)
            if known is not None and known != shape:
                raise ValueError(
                    f"module {module_name!r} shape mismatch: expected (in, out)={known}, "
                    f"got {shape}"
                )
            new_shapes[module_name] = shape
            prepared[module_name] = (
                self._copy_to_cpu(a, target_dtype),
                self._copy_to_cpu(b, target_dtype),
            )

        # Validation passed: commit the registration atomically.
        if self.rank is None:
            self.rank = rank
        if self.dtype is None:
            self.dtype = target_dtype
        for module_name, (in_features, out_features) in new_shapes.items():
            if module_name in self._module_shapes:
                continue
            self._module_shapes[module_name] = (in_features, out_features)
            self._gpu_a[module_name] = torch.zeros(
                (self.num_gpu_slots, rank, in_features),
                device=self.device,
                dtype=self.dtype,
            )
            self._gpu_b[module_name] = torch.zeros(
                (self.num_gpu_slots, out_features, rank),
                device=self.device,
                dtype=self.dtype,
            )
        self._adapters[adapter_id] = _AdapterRecord(
            adapter_id=adapter_id, rank=rank, alpha=float(alpha), scale=float(alpha) / rank,
            weights=prepared,
        )

    def prefetch(self, adapter_id: str) -> int:
        """Start an asynchronous H2D copy if needed and return its slot id.

        The adapter is not pinned; a subsequent :meth:`acquire` waits for the
        copy and takes the reference.
        """
        record = self._record(adapter_id)
        slot = self._find_slot(adapter_id)
        if slot is not None:
            if slot.state == AdapterState.EVICTING:  # pragma: no cover - transient
                raise AdapterPoolError(f"adapter {adapter_id!r} is being evicted")
            return slot.slot_id
        return self._start_load(record).slot_id

    def acquire(self, adapter_id: str) -> int:
        """Pin the adapter for the next batch and return its GPU slot id."""
        record = self._record(adapter_id)
        slot = self._find_slot(adapter_id)
        if slot is None:
            slot = self._start_load(record)
        elif slot.state == AdapterState.LOADING:
            pass
        elif slot.state != AdapterState.GPU_RESIDENT:
            raise AdapterPoolError(
                f"adapter {adapter_id!r} cannot be acquired in state {slot.state.value}"
            )
        if slot.state == AdapterState.LOADING:
            self._wait_for_load(slot)
        slot.last_used = self._next_tick()
        slot.ref_count += 1
        return slot.slot_id

    def release(self, adapter_id: str) -> None:
        """Drop a batch reference; idle slots become eviction candidates."""
        self._record(adapter_id)
        slot = self._find_slot(adapter_id)
        if slot is None or slot.state != AdapterState.GPU_RESIDENT:
            raise AdapterPoolError(f"adapter {adapter_id!r} is not GPU resident")
        if slot.ref_count <= 0:
            raise AdapterPoolError(f"adapter {adapter_id!r} has no in-flight references")
        slot.ref_count -= 1
        slot.last_used = self._next_tick()

    def evict_idle(self) -> int:
        """Evict all LRU idle GPU slots to CPU pinned memory; returns count evicted."""
        idle = [
            slot
            for slot in self.slots
            if slot.state == AdapterState.GPU_RESIDENT and slot.ref_count == 0
        ]
        idle.sort(key=lambda slot: slot.last_used)
        for slot in idle:
            self._evict_slot(slot)
        return len(idle)

    def status(self, adapter_id: str) -> AdapterState:
        """Return the current state of a registered adapter."""
        self._record(adapter_id)
        slot = self._find_slot(adapter_id)
        return slot.state if slot is not None else AdapterState.CPU

    def slot_of(self, adapter_id: str) -> int | None:
        self._record(adapter_id)
        slot = self._find_slot(adapter_id)
        return slot.slot_id if slot is not None else None

    def scale_of(self, adapter_id: str) -> float:
        return self._record(adapter_id).scale

    def get_cpu_weights(self, adapter_id: str) -> dict[str, tuple[Any, Any]]:
        """Expose the CPU copies (read-only; used by the reference forward)."""
        return dict(self._record(adapter_id).weights)

    def slot_weights(self, slot_id: int, module_name: str) -> tuple[Any, Any]:
        """Return views ``(A, B)`` of a resident slot for ``module_name``."""
        if not 0 <= slot_id < self.num_gpu_slots:
            raise AdapterPoolError(f"invalid slot id {slot_id}")
        slot = self.slots[slot_id]
        if slot.state != AdapterState.GPU_RESIDENT:
            raise AdapterPoolError(
                f"slot {slot_id} is not GPU resident (state {slot.state.value})"
            )
        if module_name not in self._gpu_a:
            raise AdapterPoolError(f"module {module_name!r} is not part of this pool")
        return (
            self._gpu_a[module_name][slot_id],
            self._gpu_b[module_name][slot_id],
        )

    def slot_scale(self, slot_id: int) -> float:
        if not 0 <= slot_id < self.num_gpu_slots:
            raise AdapterPoolError(f"invalid slot id {slot_id}")
        slot = self.slots[slot_id]
        if slot.adapter_id is None:
            raise AdapterPoolError(f"slot {slot_id} is empty")
        return self._record(slot.adapter_id).scale

    def module_pools(self, module_name: str) -> tuple[Any, Any]:
        """Return the dense ``(A_pool, B_pool)`` tensors for ``module_name``.

        ``A_pool`` is ``[num_gpu_slots, rank, in_features]`` and ``B_pool`` is
        ``[num_gpu_slots, out_features, rank]``; both live on the pool device.
        """
        if module_name not in self._gpu_a:
            raise AdapterPoolError(f"module {module_name!r} is not part of this pool")
        return self._gpu_a[module_name], self._gpu_b[module_name]

    def slot_scales(self) -> Any:
        """Return cached per-slot scales as a float32 tensor on the pool device.

        Empty slots carry scale 0.  The cache is rebuilt lazily whenever a slot
        changes adapter (load or eviction), so kernel callers can pass it
        without rebuilding a host list per module invocation.
        """
        if self._scales_dirty or self._scale_cache is None:
            scales = torch.zeros(
                self.num_gpu_slots, dtype=torch.float32, device=self.device
            )
            for slot in self.slots:
                if slot.adapter_id is not None:
                    scales[slot.slot_id] = self._record(slot.adapter_id).scale
            self._scale_cache = scales
            self._scales_dirty = False
        return self._scale_cache
