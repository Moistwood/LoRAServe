"""Triton SGMV kernel tests (CUDA + Triton required, skipped elsewhere)."""

import unittest

try:
    import torch

    from engine.cache.adapter_pool import AdapterPool
    from engine.kernels.sgmv import (
        HAS_TRITON,
        group_tokens_by_slot,
        prepare_sgmv_metadata,
        sgmv_lora,
    )
    from engine.model.lora import multi_lora_linear

    HAS_DEPS = True
except ImportError:  # pragma: no cover
    HAS_DEPS = False

HAS_GPU_TRITON = HAS_DEPS and HAS_TRITON and torch.cuda.is_available()


def _reference(
    x,
    base_out,
    a_pool,
    b_pool,
    token_indices,
    seg_offsets,
    seg_ids,
    scales,
    *,
    rank,
):
    """Pure-PyTorch reference using only the first ``rank`` columns.

    Accumulates the LoRA delta and the add into ``base_out`` in float32,
    rounding once at the end (same precision model as the fused kernel).
    """
    result = base_out.float().clone()
    for seg_i, slot in enumerate(seg_ids):
        local = token_indices[seg_offsets[seg_i]:seg_offsets[seg_i + 1]]
        index = torch.tensor(local, dtype=torch.long, device=x.device)
        a = a_pool[slot, :rank].float()
        b = b_pool[slot, :, :rank].float()
        delta = (x.index_select(0, index).float() @ a.t()) @ b.t()
        result.index_add_(0, index, delta * scales[slot])
    return result.to(base_out.dtype)


def _make_case(
    tokens,
    in_features,
    out_features,
    rank,
    padded_rank,
    num_slots,
    dtype,
    *,
    seed=0,
    garbage_padding=True,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, in_features, generator=gen, device="cuda", dtype=dtype)
    base = torch.randn(tokens, out_features, generator=gen, device="cuda", dtype=dtype)
    # Scale like LoRA adapters (A ~ 1/sqrt(in), B ~ 1/sqrt(rank)) so outputs
    # stay O(1) and absolute tolerances are meaningful.
    a_pool = (
        torch.randn(
            num_slots, padded_rank, in_features, generator=gen, device="cuda", dtype=dtype
        )
        / in_features**0.5
    )
    b_pool = (
        torch.randn(
            num_slots, out_features, padded_rank, generator=gen, device="cuda", dtype=dtype
        )
        / rank**0.5
    )
    if garbage_padding and padded_rank > rank:
        # If the kernel forgets to mask the padded rank, results explode.
        a_pool[:, rank:, :] = 1000.0
        b_pool[:, :, rank:] = 1000.0
    scales = torch.linspace(0.5, 1.5, num_slots, device="cuda", dtype=torch.float32)
    return x, base, a_pool, b_pool, scales


@unittest.skipUnless(HAS_GPU_TRITON, "Triton and CUDA are required")
class TestSGMVTritonKernel(unittest.TestCase):
    def test_mixed_segments_all_supported_dtypes(self):
        tolerances = {
            torch.float32: (1e-4, 1e-4),
            torch.float16: (5e-3, 5e-3),
            torch.bfloat16: (5e-2, 5e-2),
        }
        slots = [0, -1, 1, 2, 0, 1, -1, 2, 2] * 4 + [1]
        active = [i for i, slot in enumerate(slots) if slot >= 0]
        active_slots = [slots[i] for i in active]
        local_indices, seg_offsets, seg_ids = group_tokens_by_slot(active_slots)
        token_indices = [active[local] for local in local_indices]
        for dtype, (atol, rtol) in tolerances.items():
            with self.subTest(dtype=dtype):
                x, base, a_pool, b_pool, scales = _make_case(
                    len(slots), 128, 96, rank=8, padded_rank=16, num_slots=3, dtype=dtype
                )
                base_before = base.clone()
                out = sgmv_lora(
                    x,
                    base,
                    a_pool,
                    b_pool,
                    token_indices,
                    seg_offsets,
                    seg_ids,
                    scales,
                    rank=8,
                )
                ref = _reference(
                    x,
                    base_before,
                    a_pool,
                    b_pool,
                    token_indices,
                    seg_offsets,
                    seg_ids,
                    scales,
                    rank=8,
                )
                self.assertTrue(torch.equal(base, base_before))
                torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)
                inactive = [i for i in range(len(slots)) if i not in set(token_indices)]
                self.assertTrue(torch.equal(out[inactive], base_before[inactive]))

    def test_inplace_with_non_default_block_sizes(self):
        slots = [1, 0, 1, -1, 0, 1, 0, -1] * 8 + [1, 0, 1, 0, 1, 0]
        active = [i for i, slot in enumerate(slots) if slot >= 0]
        local_indices, seg_offsets, seg_ids = group_tokens_by_slot(
            [slots[i] for i in active]
        )
        token_indices = [active[local] for local in local_indices]
        x, base, a_pool, b_pool, scales = _make_case(
            len(slots), 80, 80, rank=4, padded_rank=16, num_slots=2, dtype=torch.float16
        )
        base_before = base.clone()
        ref = _reference(
            x,
            base_before,
            a_pool,
            b_pool,
            token_indices,
            seg_offsets,
            seg_ids,
            scales,
            rank=4,
        )
        out = sgmv_lora(
            x,
            base,
            a_pool,
            b_pool,
            token_indices,
            seg_offsets,
            seg_ids,
            scales,
            rank=4,
            inplace=True,
            block_m=32,
            block_n=64,
            block_k=32,
        )
        self.assertIs(out, base)
        torch.testing.assert_close(out, ref, atol=5e-3, rtol=5e-3)

    def test_many_one_token_segments(self):
        slots = list(range(8))
        local_indices, seg_offsets, seg_ids = group_tokens_by_slot(slots)
        x, base, a_pool, b_pool, scales = _make_case(
            8, 64, 64, rank=8, padded_rank=16, num_slots=8, dtype=torch.float16
        )
        base_before = base.clone()
        out = sgmv_lora(
            x,
            base,
            a_pool,
            b_pool,
            local_indices,
            seg_offsets,
            seg_ids,
            scales,
            rank=8,
        )
        ref = _reference(
            x,
            base_before,
            a_pool,
            b_pool,
            local_indices,
            seg_offsets,
            seg_ids,
            scales,
            rank=8,
        )
        torch.testing.assert_close(out, ref, atol=5e-3, rtol=5e-3)

    def test_empty_tokens_and_validation(self):
        x, base, a_pool, b_pool, scales = _make_case(
            4, 64, 64, rank=8, padded_rank=16, num_slots=2, dtype=torch.float16
        )
        out = sgmv_lora(x, base, a_pool, b_pool, [], [0], [], scales, rank=8)
        self.assertIsNot(out, base)
        self.assertTrue(torch.equal(out, base))

        with self.assertRaises(ValueError):
            sgmv_lora(x, base, a_pool, b_pool, [0, 1], [0, 2], [], scales, rank=8)
        with self.assertRaises(ValueError):
            sgmv_lora(
                x, base, a_pool, b_pool, [0, 4], [0, 1, 2], [0, 1], scales, rank=8
            )
        with self.assertRaises(ValueError):
            sgmv_lora(
                x, base, a_pool, b_pool, [0, 1], [0, 2], [0], scales, rank=32
            )
        with self.assertRaises(RuntimeError):
            sgmv_lora(
                x.cpu(),
                base.cpu(),
                a_pool.cpu(),
                b_pool.cpu(),
                [0],
                [0, 1],
                [0],
                scales.cpu(),
                rank=8,
            )

    def test_prepared_tensor_metadata_matches_lists(self):
        slots = [0, -1, 1, 0, 1, 1]
        active = [i for i, slot in enumerate(slots) if slot >= 0]
        local_indices, seg_offsets, seg_ids = group_tokens_by_slot(
            [slots[i] for i in active]
        )
        token_indices = [active[local] for local in local_indices]
        x, base, a_pool, b_pool, scales = _make_case(
            len(slots), 64, 64, rank=8, padded_rank=16, num_slots=2, dtype=torch.float16
        )
        out_lists = sgmv_lora(
            x,
            base,
            a_pool,
            b_pool,
            token_indices,
            seg_offsets,
            seg_ids,
            scales,
            rank=8,
        )
        token_t, offsets_t, ids_t, max_seg_len = prepare_sgmv_metadata(
            token_indices, seg_offsets, seg_ids, x.device
        )
        out_tensors = sgmv_lora(
            x,
            base,
            a_pool,
            b_pool,
            token_t,
            offsets_t,
            ids_t,
            scales,
            rank=8,
            max_seg_len=max_seg_len,
        )
        self.assertTrue(torch.equal(out_lists, out_tensors))
        with self.assertRaises(ValueError):
            sgmv_lora(
                x,
                base,
                a_pool,
                b_pool,
                token_t,
                seg_offsets,
                seg_ids,
                scales,
                rank=8,
            )

    def test_multi_lora_linear_triton_matches_reference(self):
        pool = AdapterPool(2, rank=4, device="cuda", dtype=torch.float16)
        gen = torch.Generator(device="cpu").manual_seed(3)
        for adapter_id, slot_alpha in (("a", 4.0), ("b", 8.0)):
            weights = {
                "proj": (
                    torch.randn(4, 64, generator=gen) * 0.2,
                    torch.randn(64, 4, generator=gen) * 0.2,
                )
            }
            pool.register(adapter_id, weights, rank=4, alpha=slot_alpha)
        slot_a = pool.acquire("a")
        slot_b = pool.acquire("b")
        try:
            x = torch.randn(9, 64, device="cuda", dtype=torch.float16)
            base = torch.randn(9, 64, device="cuda", dtype=torch.float16)
            slots = [slot_a, -1, slot_b, slot_a, slot_b, slot_b, -1, slot_a, slot_b]
            ref = multi_lora_linear(x, base, pool, "proj", slots, use_triton=False)
            out = multi_lora_linear(x, base, pool, "proj", slots, use_triton=True)
            torch.testing.assert_close(out, ref, atol=5e-3, rtol=5e-3)
        finally:
            pool.release("a")
            pool.release("b")

    def test_multi_lora_linear_triton_requires_cuda(self):
        pool = AdapterPool(1, rank=4, device="cpu", dtype=torch.float32)
        pool.register(
            "a",
            {"proj": (torch.randn(4, 64), torch.randn(64, 4))},
            rank=4,
            alpha=4.0,
        )
        slot = pool.acquire("a")
        x = torch.randn(2, 64)
        base = torch.randn(2, 64)
        with self.assertRaises(RuntimeError):
            multi_lora_linear(x, base, pool, "proj", [slot, slot], use_triton=True)
        pool.release("a")


if __name__ == "__main__":
    unittest.main()
