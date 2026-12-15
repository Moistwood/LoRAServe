"""LoRA adapter loading and pure-PyTorch multi-LoRA reference path (M3).

This module is the correctness reference for the later Triton SGMV kernel:
it computes the same math with PyTorch indexing, grouped by adapter slot.
It also provides a PEFT-compatible loader and a thin ``nn.Linear`` wrapper so
a real Qwen2 model can be exercised with mixed-adapter batches on CPU/CUDA
before the kernel is available.

Adapter artifacts are expected to be PEFT style: a directory containing
``adapter_config.json`` and ``adapter_model.safetensors``.  Keys such as
``base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight`` are
canonicalised to the Hugging Face module name
``model.layers.0.self_attn.q_proj``.
"""

from __future__ import annotations

import json
import math
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from safetensors.torch import load_file

from engine.cache.adapter_pool import AdapterPool
from engine.kernels.sgmv import group_tokens_by_slot, prepare_sgmv_metadata, sgmv_lora

_PEFT_PREFIX = "base_model.model."
_LORA_KEY_RE = re.compile(r"^(?P<module>.+)\.lora_(?P<which>[AB])(?:\.[^.]+)?\.weight$")


@dataclass(frozen=True)
class LoRAAdapter:
    """Loaded LoRA adapter (CPU tensors, PEFT-compatible module names)."""

    adapter_id: str
    rank: int
    alpha: float
    target_modules: tuple[str, ...]
    weights: dict[str, tuple[Any, Any]]

    @property
    def scale(self) -> float:
        return self.alpha / self.rank


def _parse_lora_key(key: str) -> tuple[str, str] | None:
    candidate = key[len(_PEFT_PREFIX):] if key.startswith(_PEFT_PREFIX) else key
    match = _LORA_KEY_RE.match(candidate)
    if match is None:
        if ".lora_" in key:
            raise ValueError(f"unsupported LoRA weight key: {key!r}")
        return None
    return match.group("module"), match.group("which")


def _read_adapter_config(config_path: Path) -> dict[str, Any]:
    try:
        text = config_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(f"adapter config not found: {config_path}") from None
    try:
        config = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid adapter config JSON: {config_path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"adapter config must be a JSON object: {config_path}")
    return config


def _config_rank_alpha(config: dict[str, Any]) -> tuple[int, float]:
    rank = config.get("r", config.get("rank"))
    alpha = config.get("lora_alpha", config.get("alpha"))
    if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
        raise ValueError(f"adapter config 'r'/'rank' must be a positive int, got {rank!r}")
    if (
        not isinstance(alpha, (int, float))
        or isinstance(alpha, bool)
        or not math.isfinite(float(alpha))
        or float(alpha) <= 0
    ):
        raise ValueError(
            f"adapter config 'lora_alpha'/'alpha' must be positive, got {alpha!r}"
        )
    return rank, float(alpha)


def load_lora_adapter(
    path: str | Path,
    *,
    adapter_id: str | None = None,
    dtype: torch.dtype | None = None,
) -> LoRAAdapter:
    """Load a PEFT-format LoRA adapter directory.

    Only ``adapter_model.safetensors`` is supported (no pickle files).
    Non-LoRA tensors in the file are ignored; unmatched ``.lora_*`` keys are
    rejected so format drift fails loudly.
    """
    directory = Path(path)
    if not directory.exists():
        raise FileNotFoundError(f"adapter directory not found: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"adapter path is not a directory: {directory}")

    config = _read_adapter_config(directory / "adapter_config.json")
    rank, alpha = _config_rank_alpha(config)

    weights_path = directory / "adapter_model.safetensors"
    if not weights_path.exists():
        bin_path = directory / "adapter_model.bin"
        if bin_path.exists():
            raise ValueError(
                f"only safetensors adapters are supported; found pickle fallback {bin_path}"
            )
        raise FileNotFoundError(f"adapter weights not found: {weights_path}")

    state = load_file(str(weights_path), device="cpu")
    grouped: dict[str, dict[str, Any]] = {}
    for key, tensor in state.items():
        parsed = _parse_lora_key(key)
        if parsed is None:
            continue
        module_name, which = parsed
        grouped.setdefault(module_name, {})[which] = tensor

    if not grouped:
        raise ValueError(f"no LoRA tensors found in {weights_path}")

    weights: dict[str, tuple[Any, Any]] = {}
    for module_name, tensors in grouped.items():
        if "A" not in tensors or "B" not in tensors:
            missing = "B" if "A" in tensors else "A"
            raise ValueError(
                f"module {module_name!r} is missing lora_{missing}.weight in {weights_path}"
            )
        a = tensors["A"]
        b = tensors["B"]
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(
                f"module {module_name!r} must have 2-D LoRA weights, got A {tuple(a.shape)} "
                f"B {tuple(b.shape)}"
            )
        if a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(
                f"module {module_name!r} rank mismatch: config r={rank}, "
                f"A {tuple(a.shape)}, B {tuple(b.shape)}"
            )
        if dtype is not None:
            a = a.to(dtype=dtype)
            b = b.to(dtype=dtype)
        weights[module_name] = (a.contiguous(), b.contiguous())

    raw_targets = config.get("target_modules")
    if isinstance(raw_targets, str):
        target_modules = (raw_targets,)
    elif isinstance(raw_targets, (list, tuple)):
        target_modules = tuple(str(item) for item in raw_targets)
    else:
        target_modules = ()

    return LoRAAdapter(
        adapter_id=adapter_id if adapter_id is not None else directory.name,
        rank=rank,
        alpha=alpha,
        target_modules=target_modules,
        weights=weights,
    )


@dataclass(frozen=True)
class LoRAPlan:
    """Per-forward LoRA routing metadata shared by every wrapped layer.

    Token positions in ``token_indices`` are original flattened ``[batch, seq]``
    positions, ordered by adapter slot segment.  The prepared device tensors are
    cached per device so all LoRA layers in one forward pass reuse one H2D copy.
    """

    token_count: int
    token_indices: tuple[int, ...]
    seg_offsets: tuple[int, ...]
    seg_ids: tuple[int, ...]
    max_seg_len: int
    _metadata: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = field(
        default_factory=dict, compare=False, repr=False
    )

    @property
    def has_active(self) -> bool:
        return bool(self.token_indices)

    def metadata(self, device: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        key = str(device)
        cached = self._metadata.get(key)
        if cached is None:
            cached = prepare_sgmv_metadata(
                self.token_indices, self.seg_offsets, self.seg_ids, device
            )
            self._metadata[key] = cached
        return cached


def build_lora_plan(slot_ids: Sequence[int] | torch.Tensor | LoRAPlan) -> LoRAPlan:
    """Group per-token adapter slots once for a whole forward pass."""
    if isinstance(slot_ids, LoRAPlan):
        return slot_ids
    if isinstance(slot_ids, torch.Tensor):
        slots = [int(slot) for slot in slot_ids.reshape(-1).tolist()]
    else:
        slots = list(slot_ids)
    for slot in slots:
        if not isinstance(slot, int) or isinstance(slot, bool) or slot < -1:
            raise ValueError(f"slot id must be an int >= -1, got {slot!r}")

    active_indices = [idx for idx, slot in enumerate(slots) if slot >= 0]
    if not active_indices:
        return LoRAPlan(
            token_count=len(slots),
            token_indices=(),
            seg_offsets=(0,),
            seg_ids=(),
            max_seg_len=0,
        )
    active_slots = [slots[idx] for idx in active_indices]
    local_indices, seg_offsets, seg_ids = group_tokens_by_slot(active_slots)
    grouped_indices = tuple(active_indices[local] for local in local_indices)
    max_seg_len = max(
        seg_offsets[i + 1] - seg_offsets[i] for i in range(len(seg_ids))
    )
    return LoRAPlan(
        token_count=len(slots),
        token_indices=grouped_indices,
        seg_offsets=tuple(seg_offsets),
        seg_ids=tuple(seg_ids),
        max_seg_len=max_seg_len,
    )


def multi_lora_linear(
    x: torch.Tensor,
    base_out: torch.Tensor,
    pool: AdapterPool,
    module_name: str,
    slot_ids: Sequence[int] | torch.Tensor | LoRAPlan,
    *,
    use_triton: bool = False,
) -> torch.Tensor:
    """Multi-LoRA linear: ``base_out + scale * (x @ A.T) @ B.T``.

    ``x`` is ``[T, in]``, ``base_out`` is ``[T, out]`` and ``slot_ids`` has
    one entry per token (or is a pre-grouped :class:`LoRAPlan`).  ``-1`` means
    "base model only" and is skipped; non-negative ids are adapter slots in
    ``pool``.  Token order is preserved in the output.

    By default the pure-PyTorch reference path runs; with ``use_triton=True``
    the optional CUDA SGMV kernel in :mod:`engine.kernels.sgmv` is used, with
    routing metadata prepared once per forward pass.
    """
    if x.ndim != 2 or base_out.ndim != 2:
        raise ValueError("x and base_out must be 2-D")
    if x.shape[0] != base_out.shape[0]:
        raise ValueError(f"token count mismatch: x has {x.shape[0]}, base_out {base_out.shape[0]}")
    if x.dtype != base_out.dtype:
        raise ValueError(f"dtype mismatch: x {x.dtype}, base_out {base_out.dtype}")
    plan = build_lora_plan(slot_ids)
    if plan.token_count != x.shape[0]:
        raise ValueError(
            f"slot_ids length {plan.token_count} does not match token count {x.shape[0]}"
        )
    if x.shape[0] == 0 or not plan.has_active:
        return base_out.clone()

    if use_triton:
        if x.device.type != "cuda":
            raise RuntimeError("use_triton=True requires CUDA tensors")
        token_idx, offsets, seg_ids, max_seg_len = plan.metadata(x.device)
        a_pool, b_pool = pool.module_pools(module_name)
        return sgmv_lora(
            x,
            base_out,
            a_pool,
            b_pool,
            token_idx,
            offsets,
            seg_ids,
            pool.slot_scales(),
            rank=pool.rank,
            inplace=False,
            max_seg_len=max_seg_len,
        )

    result = base_out.clone()
    for seg_i, slot in enumerate(plan.seg_ids):
        start = plan.seg_offsets[seg_i]
        end = plan.seg_offsets[seg_i + 1]
        index = torch.tensor(plan.token_indices[start:end], dtype=torch.long, device=x.device)
        a, b = pool.slot_weights(slot, module_name)
        a = a.to(device=x.device, dtype=x.dtype)
        b = b.to(device=x.device, dtype=x.dtype)
        x_group = x.index_select(0, index)
        delta = (x_group @ a.t()) @ b.t()
        scale = pool.slot_scale(slot)
        result.index_add_(0, index, (delta * scale).to(dtype=result.dtype))
    return result


_ACTIVE_LORA_PLAN: ContextVar[LoRAPlan | None] = ContextVar(
    "loraserve_active_lora_plan", default=None
)


@contextmanager
def lora_slot_context(slot_ids: Sequence[int] | torch.Tensor | LoRAPlan | None):
    """Bind per-token adapter slots for wrapped ``MultiLoRALinear`` layers.

    ``slot_ids`` follows flattened ``[batch, seq]`` row-major token order;
    use ``-1`` for padding or base-model tokens.  The grouping/metadata work is
    done once here for the whole forward pass.
    """
    plan = None if slot_ids is None else build_lora_plan(slot_ids)
    token = _ACTIVE_LORA_PLAN.set(plan)
    try:
        yield
    finally:
        _ACTIVE_LORA_PLAN.reset(token)


class MultiLoRALinear(nn.Module):
    """Wrap a Hugging Face ``nn.Linear`` with the reference multi-LoRA delta."""

    def __init__(
        self,
        base_layer: nn.Linear,
        pool: AdapterPool,
        module_name: str,
        *,
        use_triton: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"MultiLoRALinear expects nn.Linear, got {type(base_layer).__name__}")
        self.base_layer = base_layer
        self.pool = pool
        self.module_name = module_name
        self.use_triton = use_triton

    @property
    def in_features(self) -> int:
        return self.base_layer.in_features

    @property
    def out_features(self) -> int:
        return self.base_layer.out_features

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_layer.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base_layer(x)
        plan = _ACTIVE_LORA_PLAN.get()
        if plan is None:
            return base
        token_count = x.numel() // x.shape[-1] if x.numel() > 0 else 0
        if token_count != plan.token_count:
            raise ValueError(
                f"module {self.module_name!r} saw {token_count} tokens but slot context "
                f"has {plan.token_count} entries"
            )
        x_2d = x.reshape(token_count, x.shape[-1])
        base_2d = base.reshape(token_count, base.shape[-1])
        out = multi_lora_linear(
            x_2d,
            base_2d,
            self.pool,
            self.module_name,
            plan,
            use_triton=self.use_triton,
        )
        return out.reshape(base.shape)


def install_lora_adapters(
    model: nn.Module,
    pool: AdapterPool,
    *,
    use_triton: bool = False,
    skip_existing: bool = False,
) -> list[str]:
    """Replace targeted ``nn.Linear`` modules of ``model`` with wrappers.

    Module names come from the pool (canonical HF names such as
    ``model.layers.0.self_attn.q_proj``).  The replacement is validated before
    any module is mutated, so a failed call leaves the model untouched.
    ``use_triton=True`` routes every wrapped layer through the CUDA SGMV
    kernel.  With ``skip_existing=True`` modules already wrapped with the same
    pool are kept (their backend flag is updated) instead of raising, which
    lets new adapters add newly targeted modules incrementally.
    """
    module_names = pool.module_names
    if not module_names:
        raise ValueError("adapter pool has no registered modules")
    replacements: list[tuple[str, nn.Module, str, str, nn.Linear]] = []
    existing: list[MultiLoRALinear] = []
    for module_name in module_names:
        try:
            module = model.get_submodule(module_name)
        except AttributeError:
            raise ValueError(f"model has no module {module_name!r}") from None
        if isinstance(module, MultiLoRALinear):
            if not skip_existing:
                raise ValueError(f"module {module_name!r} is already wrapped")
            if module.pool is not pool:
                raise ValueError(
                    f"module {module_name!r} is already wrapped with a different adapter pool"
                )
            existing.append(module)
            continue
        if not isinstance(module, nn.Linear):
            raise TypeError(
                f"module {module_name!r} must be nn.Linear, got {type(module).__name__}"
            )
        parent_path, _, attr = module_name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        replacements.append((module_name, parent, attr, module_name, module))
    for wrapper in existing:
        wrapper.use_triton = use_triton
    for _, parent, attr, module_name, module in replacements:
        setattr(
            parent,
            attr,
            MultiLoRALinear(module, pool, module_name, use_triton=use_triton),
        )
    return list(module_names)
