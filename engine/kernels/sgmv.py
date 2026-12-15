"""Segmented gather matrix-vector (SGMV) helpers for multi-LoRA batching.

For a token ``t`` whose adapter slot is ``s = slot_ids[t]``:

    delta[t, o] = scale * (x[t] @ A[s].T) @ B[s].T

where ``A[s]`` is ``[rank, in]`` and ``B[s]`` is ``[out, rank]``.

The Triton kernel (M3) consumes tokens grouped by adapter slot. Grouping and
the resulting metadata are implemented here and are pure Python so they can
be unit-tested without a GPU.
"""

from __future__ import annotations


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


# TODO(M3): Triton SGMV kernel: input x [T, in], base_out [T, out],
# A_pool/B_pool indexed by slot, seg_offsets, seg_ids, scale.
