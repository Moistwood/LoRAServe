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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from safetensors.torch import load_file

from engine.cache.adapter_pool import AdapterPool
from engine.kernels.sgmv import group_tokens_by_slot, sgmv_lora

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


def multi_lora_linear(
    x: torch.Tensor,
    base_out: torch.Tensor,
    pool: AdapterPool,
    module_name: str,
    slot_ids: Sequence[int],
    *,
    use_triton: bool = False,
) -> torch.Tensor:
    """Multi-LoRA linear: ``base_out + scale * (x @ A.T) @ B.T``.

    ``x`` is ``[T, in]``, ``base_out`` is ``[T, out]`` and ``slot_ids`` has
    one entry per token.  ``-1`` means "base model only" and is skipped;
    non-negative ids are adapter slots in ``pool``.  Token order is preserved
    in the output; tokens are grouped internally by slot through
    :func:`group_tokens_by_slot`.

    By default the pure-PyTorch reference path runs; with ``use_triton=True``
    the optional CUDA SGMV kernel in :mod:`engine.kernels.sgmv` is used.
    """
    if x.ndim != 2 or base_out.ndim != 2:
        raise ValueError("x and base_out must be 2-D")
    if x.shape[0] != base_out.shape[0]:
        raise ValueError(f"token count mismatch: x has {x.shape[0]}, base_out {base_out.shape[0]}")
    if x.dtype != base_out.dtype:
        raise ValueError(f"dtype mismatch: x {x.dtype}, base_out {base_out.dtype}")
    if len(slot_ids) != x.shape[0]:
        raise ValueError(
            f"slot_ids length {len(slot_ids)} does not match token count {x.shape[0]}"
        )
    for slot in slot_ids:
        if not isinstance(slot, int) or isinstance(slot, bool) or slot < -1:
            raise ValueError(f"slot id must be an int >= -1, got {slot!r}")

    if x.shape[0] == 0:
        return base_out.clone()

    active_indices = [idx for idx, slot in enumerate(slot_ids) if slot >= 0]
    if not active_indices:
        return base_out.clone()
    active_slots = [int(slot_ids[idx]) for idx in active_indices]
    token_indices, seg_offsets, seg_ids = group_tokens_by_slot(active_slots)

    if use_triton:
        if x.device.type != "cuda":
            raise RuntimeError("use_triton=True requires CUDA tensors")
        original_indices = [active_indices[local] for local in token_indices]
        a_pool, b_pool = pool.module_pools(module_name)
        return sgmv_lora(
            x,
            base_out,
            a_pool,
            b_pool,
            original_indices,
            seg_offsets,
            seg_ids,
            pool.slot_scales(),
            rank=pool.rank,
            inplace=False,
        )

    result = base_out.clone()
    for seg_i, slot in enumerate(seg_ids):
        local_group = token_indices[seg_offsets[seg_i]:seg_offsets[seg_i + 1]]
        original_indices = [active_indices[local] for local in local_group]
        index = torch.tensor(original_indices, dtype=torch.long, device=x.device)
        a, b = pool.slot_weights(slot, module_name)
        a = a.to(device=x.device, dtype=x.dtype)
        b = b.to(device=x.device, dtype=x.dtype)
        x_group = x.index_select(0, index)
        delta = (x_group @ a.t()) @ b.t()
        scale = pool.slot_scale(slot)
        result.index_add_(0, index, (delta * scale).to(dtype=result.dtype))
    return result


_ACTIVE_SLOT_IDS: ContextVar[tuple[int, ...] | None] = ContextVar(
    "loraserve_active_slot_ids", default=None
)


@contextmanager
def lora_slot_context(slot_ids: Sequence[int] | torch.Tensor | None):
    """Bind per-token adapter slots for wrapped ``MultiLoRALinear`` layers.

    ``slot_ids`` follows flattened ``[batch, seq]`` row-major token order;
    use ``-1`` for padding or base-model tokens.
    """
    if slot_ids is None:
        value: tuple[int, ...] | None = None
    elif isinstance(slot_ids, torch.Tensor):
        value = tuple(int(slot) for slot in slot_ids.reshape(-1).tolist())
    else:
        value = tuple(int(slot) for slot in slot_ids)
    token = _ACTIVE_SLOT_IDS.set(value)
    try:
        yield
    finally:
        _ACTIVE_SLOT_IDS.reset(token)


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
        slots = _ACTIVE_SLOT_IDS.get()
        if slots is None or len(slots) == 0:
            return base
        token_count = x.numel() // x.shape[-1] if x.numel() > 0 else 0
        if token_count != len(slots):
            raise ValueError(
                f"module {self.module_name!r} saw {token_count} tokens but slot context "
                f"has {len(slots)} entries"
            )
        x_2d = x.reshape(token_count, x.shape[-1])
        base_2d = base.reshape(token_count, base.shape[-1])
        out = multi_lora_linear(
            x_2d,
            base_2d,
            self.pool,
            self.module_name,
            slots,
            use_triton=self.use_triton,
        )
        return out.reshape(base.shape)


def install_lora_adapters(
    model: nn.Module, pool: AdapterPool, *, use_triton: bool = False
) -> list[str]:
    """Replace targeted ``nn.Linear`` modules of ``model`` with wrappers.

    Module names come from the pool (canonical HF names such as
    ``model.layers.0.self_attn.q_proj``).  The replacement is validated before
    any module is mutated, so a failed call leaves the model untouched.
    ``use_triton=True`` routes every wrapped layer through the CUDA SGMV
    kernel.
    """
    module_names = pool.module_names
    if not module_names:
        raise ValueError("adapter pool has no registered modules")
    replacements: list[tuple[str, nn.Module, str, str, nn.Linear]] = []
    for module_name in module_names:
        try:
            module = model.get_submodule(module_name)
        except AttributeError:
            raise ValueError(f"model has no module {module_name!r}") from None
        if isinstance(module, MultiLoRALinear):
            raise ValueError(f"module {module_name!r} is already wrapped")
        if not isinstance(module, nn.Linear):
            raise TypeError(
                f"module {module_name!r} must be nn.Linear, got {type(module).__name__}"
            )
        parent_path, _, attr = module_name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        replacements.append((module_name, parent, attr, module_name, module))
    for _, parent, attr, module_name, module in replacements:
        setattr(
            parent,
            attr,
            MultiLoRALinear(module, pool, module_name, use_triton=use_triton),
        )
    return list(module_names)
