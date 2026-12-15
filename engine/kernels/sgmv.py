"""Segmented gather matrix-vector (SGMV) helpers for multi-LoRA batching.

For a token ``t`` whose adapter slot is ``s = slot_ids[t]``:

    delta[t, o] = scale[s] * (x[t] @ A[s].T) @ B[s].T

where ``A[s]`` is ``[rank, in]`` and ``B[s]`` is ``[out, rank]``.

``group_tokens_by_slot`` and the metadata it returns are pure Python so they
can be unit-tested without a GPU.  The Triton kernel path is optional: the
module imports cleanly on machines without Triton/CUDA and only raises when
``sgmv_lora`` is actually called.
"""

from __future__ import annotations

from typing import Sequence

try:
    import torch
except ImportError:  # pragma: no cover - torch-less tooling
    torch = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - Windows reference environment
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def group_tokens_by_slot(
    slot_ids: list[int],
) -> tuple[list[int], list[int], list[int]]:
    """Group token indices by adapter slot.

    Returns ``(token_indices, seg_offsets, seg_ids)``:

    - ``token_indices``: permutation of token positions, grouped by slot with
      the order inside each group preserved;
    - ``seg_offsets``: length ``len(seg_ids) + 1``; segment ``i`` occupies
      ``token_indices[seg_offsets[i]:seg_offsets[i + 1]]``;
    - ``seg_ids``: adapter slot ids in ascending order.

    Example: ``[1, 0, 1, 2, 0]`` -> token_indices ``[1, 4, 0, 2, 3]``,
    seg_offsets ``[0, 2, 4, 5]``, seg_ids ``[0, 1, 2]``.
    """
    groups: dict[int, list[int]] = {}
    for token_idx, slot in enumerate(slot_ids):
        if not isinstance(slot, int) or slot < 0:
            raise ValueError(f"adapter slot must be a non-negative int, got {slot!r}")
        groups.setdefault(slot, []).append(token_idx)

    seg_ids = sorted(groups)
    token_indices: list[int] = []
    seg_offsets = [0]
    for slot in seg_ids:
        token_indices.extend(groups[slot])
        seg_offsets.append(len(token_indices))
    return token_indices, seg_offsets, seg_ids


if HAS_TRITON:

    @triton.jit
    def _sgmv_lora_kernel(
        x_ptr,
        out_ptr,
        a_ptr,
        b_ptr,
        token_idx_ptr,
        seg_offsets_ptr,
        seg_ids_ptr,
        scales_ptr,
        IN: tl.constexpr,
        OUT: tl.constexpr,
        RANK,
        stride_x_t,
        stride_x_in,
        stride_out_t,
        stride_out_out,
        stride_a_slot,
        stride_a_rank,
        stride_a_in,
        stride_b_slot,
        stride_b_out,
        stride_b_rank,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        """One program handles a token block of one segment and all N tiles.

        The temporary ``x @ A_s.T`` is computed once per token block and
        reused across output tiles; ``out_ptr`` holds the base output on
        entry and is updated in place at the original token positions.
        """
        seg = tl.program_id(0)
        block = tl.program_id(1)
        seg_start = tl.load(seg_offsets_ptr + seg)
        seg_end = tl.load(seg_offsets_ptr + seg + 1)
        block_start = seg_start + block * BLOCK_M
        if block_start >= seg_end:
            return

        rows = block_start + tl.arange(0, BLOCK_M)
        row_mask = rows < seg_end
        slot = tl.load(seg_ids_ptr + seg)
        scale = tl.load(scales_ptr + slot)
        tok_idx = tl.load(token_idx_ptr + rows, mask=row_mask, other=0)

        r_offsets = tl.arange(0, BLOCK_R)
        r_mask = r_offsets < RANK
        k_offsets = tl.arange(0, BLOCK_K)

        tmp = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        for k_start in range(0, IN, BLOCK_K):
            k = k_start + k_offsets
            k_mask = k < IN
            x_ptrs = x_ptr + tok_idx[:, None] * stride_x_t + k[None, :] * stride_x_in
            x_tile = tl.load(
                x_ptrs, mask=row_mask[:, None] & k_mask[None, :], other=0.0
            )
            a_ptrs = (
                a_ptr
                + slot * stride_a_slot
                + r_offsets[:, None] * stride_a_rank
                + k[None, :] * stride_a_in
            )
            a_tile = tl.load(
                a_ptrs, mask=r_mask[:, None] & k_mask[None, :], other=0.0
            )
            if USE_IEEE:
                tmp = tl.dot(x_tile, tl.trans(a_tile), tmp, input_precision="ieee")
            else:
                tmp = tl.dot(x_tile, tl.trans(a_tile), tmp)

        tmp = tmp.to(x_ptr.dtype.element_ty)
        n_offsets = tl.arange(0, BLOCK_N)
        for n_start in range(0, OUT, BLOCK_N):
            n = n_start + n_offsets
            n_mask = n < OUT
            b_ptrs = (
                b_ptr
                + slot * stride_b_slot
                + n[:, None] * stride_b_out
                + r_offsets[None, :] * stride_b_rank
            )
            b_tile = tl.load(
                b_ptrs, mask=n_mask[:, None] & r_mask[None, :], other=0.0
            )
            if USE_IEEE:
                delta = tl.dot(tmp, tl.trans(b_tile), input_precision="ieee")
            else:
                delta = tl.dot(tmp, tl.trans(b_tile))
            out_ptrs = (
                out_ptr + tok_idx[:, None] * stride_out_t + n[None, :] * stride_out_out
            )
            store_mask = row_mask[:, None] & n_mask[None, :]
            base = tl.load(out_ptrs, mask=store_mask, other=0.0)
            new = base.to(tl.float32) + delta * scale
            tl.store(out_ptrs, new.to(out_ptr.dtype.element_ty), mask=store_mask)


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length()


def prepare_sgmv_metadata(
    token_indices: Sequence[int],
    seg_offsets: Sequence[int],
    seg_ids: Sequence[int],
    device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Convert SGMV metadata to int32 CUDA tensors once per forward pass.

    Returns ``(token_idx, offsets, slot_ids, max_seg_len)``.  The tensors can be
    passed straight to :func:`sgmv_lora` together with ``max_seg_len`` to avoid
    per-call host-to-device copies and a grid-size device sync.
    """
    if torch is None:
        raise ImportError("prepare_sgmv_metadata requires PyTorch to be installed")
    token_list = [int(index) for index in token_indices]
    offsets_list = [int(value) for value in seg_offsets]
    ids_list = [int(value) for value in seg_ids]
    if len(offsets_list) != len(ids_list) + 1:
        raise ValueError(
            f"seg_offsets length {len(offsets_list)} must be len(seg_ids)+1 "
            f"({len(ids_list) + 1})"
        )
    if len(token_list) != (offsets_list[-1] if offsets_list else 0):
        raise ValueError(
            f"token_indices length {len(token_list)} does not match "
            f"seg_offsets[-1] ({offsets_list[-1] if offsets_list else 0})"
        )
    if any(b < a for a, b in zip(offsets_list, offsets_list[1:])):
        raise ValueError("seg_offsets must be non-decreasing")
    token_idx = torch.as_tensor(token_list, dtype=torch.int32, device=device)
    offsets = torch.as_tensor(offsets_list, dtype=torch.int32, device=device)
    slot_ids = torch.as_tensor(ids_list, dtype=torch.int32, device=device)
    max_seg_len = (
        max(b - a for a, b in zip(offsets_list, offsets_list[1:]))
        if token_list
        else 0
    )
    return token_idx, offsets, slot_ids, max_seg_len


def sgmv_lora(
    x,
    base_out,
    a_pool,
    b_pool,
    token_indices,
    seg_offsets,
    seg_ids,
    slot_scales,
    *,
    rank: int | None = None,
    inplace: bool = False,
    block_m: int = 32,
    block_n: int = 64,
    block_k: int = 64,
    max_seg_len: int | None = None,
):
    """Apply segmented LoRA deltas to ``base_out`` with a Triton kernel.

    ``x`` is ``[T, in]`` and ``base_out`` is ``[T, out]`` in original token
    order.  ``a_pool`` is ``[num_slots, rank_padded, in]``, ``b_pool`` is
    ``[num_slots, out, rank_padded]`` and ``slot_scales`` is a float tensor
    ``[num_slots]``.  ``token_indices``/``seg_offsets``/``seg_ids`` are the
    metadata from :func:`group_tokens_by_slot` (possibly restricted to a
    subset of tokens, e.g. excluding base-only tokens).  Only the rows listed
    in ``token_indices`` are modified; returns a new tensor unless
    ``inplace=True``.  All tensor arguments must be CUDA tensors of the same
    floating dtype.

    For hot paths, ``token_indices``/``seg_offsets``/``seg_ids`` may be
    pre-converted int32 CUDA tensors (see :func:`prepare_sgmv_metadata`);
    pass ``max_seg_len`` as well to avoid a device sync.
    """
    if torch is None:
        raise ImportError("sgmv_lora requires PyTorch to be installed")
    if not HAS_TRITON:
        raise RuntimeError(
            "sgmv_lora requires Triton (and a CUDA GPU); use the PyTorch reference path"
        )
    if x.ndim != 2 or base_out.ndim != 2:
        raise ValueError("x and base_out must be 2-D")
    if x.shape[0] != base_out.shape[0]:
        raise ValueError(
            f"token count mismatch: x has {x.shape[0]}, base_out {base_out.shape[0]}"
        )
    if x.dtype != base_out.dtype:
        raise ValueError(f"dtype mismatch: x {x.dtype}, base_out {base_out.dtype}")
    if not x.dtype.is_floating_point:
        raise ValueError(f"x must be floating point, got {x.dtype}")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported dtype for SGMV kernel: {x.dtype}")
    if not (x.is_cuda and base_out.is_cuda):
        raise RuntimeError("sgmv_lora requires CUDA tensors")
    if x.device != base_out.device:
        raise ValueError("x and base_out must be on the same device")

    if a_pool.ndim != 3 or b_pool.ndim != 3:
        raise ValueError("a_pool and b_pool must be 3-D")
    if a_pool.shape[0] != b_pool.shape[0]:
        raise ValueError(
            f"slot count mismatch: a_pool {a_pool.shape[0]}, b_pool {b_pool.shape[0]}"
        )
    if a_pool.shape[1] != b_pool.shape[2]:
        raise ValueError(
            f"padded rank mismatch: a_pool {a_pool.shape[1]}, b_pool {b_pool.shape[2]}"
        )
    if a_pool.shape[2] != x.shape[1]:
        raise ValueError(
            f"in_features mismatch: x {x.shape[1]}, a_pool {a_pool.shape[2]}"
        )
    if b_pool.shape[1] != base_out.shape[1]:
        raise ValueError(
            f"out_features mismatch: base_out {base_out.shape[1]}, b_pool {b_pool.shape[1]}"
        )
    for name, tensor in (
        ("a_pool", a_pool),
        ("b_pool", b_pool),
        ("slot_scales", slot_scales),
    ):
        if not tensor.is_cuda or tensor.device != x.device:
            raise ValueError(f"{name} must be a CUDA tensor on the same device as x")
    if a_pool.dtype != x.dtype or b_pool.dtype != x.dtype:
        raise ValueError(
            f"dtype mismatch: x {x.dtype}, a_pool {a_pool.dtype}, b_pool {b_pool.dtype}"
        )
    if not slot_scales.is_floating_point or slot_scales.ndim != 1:
        raise ValueError("slot_scales must be a 1-D floating point tensor")
    if slot_scales.shape[0] != a_pool.shape[0]:
        raise ValueError(
            f"slot_scales length {slot_scales.shape[0]} != slot count {a_pool.shape[0]}"
        )

    tensor_metadata = any(
        isinstance(value, torch.Tensor)
        for value in (token_indices, seg_offsets, seg_ids)
    )
    if tensor_metadata:
        if not all(
            isinstance(value, torch.Tensor)
            for value in (token_indices, seg_offsets, seg_ids)
        ):
            raise ValueError(
                "token_indices/seg_offsets/seg_ids must be all tensors or all sequences"
            )
        token_idx = token_indices
        offsets = seg_offsets
        slot_ids = seg_ids
        for name, tensor in (
            ("token_indices", token_idx),
            ("seg_offsets", offsets),
            ("seg_ids", slot_ids),
        ):
            if tensor.ndim != 1:
                raise ValueError(f"{name} must be 1-D")
            if tensor.device != x.device:
                raise ValueError(f"{name} must be on the same device as x")
        if token_idx.numel() == 0:
            has_tokens = False
            num_segments = 0
            resolved_max_seg_len = 0
        else:
            has_tokens = True
            num_segments = int(slot_ids.numel())
            if num_segments == 0:
                raise ValueError("seg_ids must not be empty when tokens are active")
            if max_seg_len is None:
                resolved_max_seg_len = int(
                    (offsets[1:] - offsets[:-1]).max().item()
                )
            else:
                resolved_max_seg_len = int(max_seg_len)
        token_idx = token_idx.to(dtype=torch.int32).contiguous()
        offsets = offsets.to(dtype=torch.int32).contiguous()
        slot_ids = slot_ids.to(dtype=torch.int32).contiguous()
    else:
        if len(seg_offsets) != len(seg_ids) + 1:
            raise ValueError(
                f"seg_offsets length {len(seg_offsets)} must be len(seg_ids)+1 "
                f"({len(seg_ids) + 1})"
            )
        if len(token_indices) != (seg_offsets[-1] if len(seg_offsets) else 0):
            raise ValueError(
                f"token_indices length {len(token_indices)} does not match "
                f"seg_offsets[-1] ({seg_offsets[-1] if seg_offsets else 0})"
            )
        if any(b < a for a, b in zip(seg_offsets, seg_offsets[1:])):
            raise ValueError("seg_offsets must be non-decreasing")
        token_count = int(x.shape[0])
        for index in token_indices:
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or not 0 <= index < token_count
            ):
                raise ValueError(
                    f"token index {index!r} out of range for {token_count} tokens"
                )
        has_tokens = len(token_indices) > 0
        num_segments = len(seg_ids)
        if has_tokens and num_segments == 0:
            raise ValueError("seg_ids must not be empty when tokens are active")
        resolved_max_seg_len = (
            max(b - a for a, b in zip(seg_offsets, seg_offsets[1:]))
            if has_tokens
            else 0
        )
        token_idx = None
        offsets = None
        slot_ids = None

    padded_rank = int(a_pool.shape[1])
    actual_rank = padded_rank if rank is None else int(rank)
    if not 1 <= actual_rank <= padded_rank:
        raise ValueError(f"rank must be in [1, {padded_rank}], got {actual_rank}")
    if block_m <= 0 or block_n <= 0 or block_k <= 0:
        raise ValueError("block_m/block_n/block_k must be positive")

    result = base_out if inplace else base_out.clone()
    if not has_tokens:
        return result

    if not tensor_metadata:
        token_idx = torch.as_tensor(
            list(token_indices), dtype=torch.int32, device=x.device
        )
        offsets = torch.as_tensor(
            list(seg_offsets), dtype=torch.int32, device=x.device
        )
        slot_ids = torch.as_tensor(
            list(seg_ids), dtype=torch.int32, device=x.device
        )
    scales = slot_scales.to(dtype=torch.float32).contiguous()
    a_contig = a_pool.contiguous()
    b_contig = b_pool.contiguous()
    out = result.contiguous() if not inplace else result
    if inplace and not result.is_contiguous():
        raise ValueError("inplace=True requires base_out to be contiguous")

    grid = (num_segments, triton.cdiv(resolved_max_seg_len, block_m))
    block_r = max(16, _next_power_of_2(actual_rank))
    _sgmv_lora_kernel[grid](
        x,
        out,
        a_contig,
        b_contig,
        token_idx,
        offsets,
        slot_ids,
        scales,
        IN=x.shape[1],
        OUT=base_out.shape[1],
        RANK=actual_rank,
        stride_x_t=x.stride(0),
        stride_x_in=x.stride(1),
        stride_out_t=out.stride(0),
        stride_out_out=out.stride(1),
        stride_a_slot=a_contig.stride(0),
        stride_a_rank=a_contig.stride(1),
        stride_a_in=a_contig.stride(2),
        stride_b_slot=b_contig.stride(0),
        stride_b_out=b_contig.stride(1),
        stride_b_rank=b_contig.stride(2),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        USE_IEEE=(x.dtype == torch.float32),
    )
    return out
