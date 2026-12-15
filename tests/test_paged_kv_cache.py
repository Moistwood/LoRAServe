import unittest

try:
    import torch

    from engine.cache.paged_kv_cache import PagedKVCache

    HAS_DEPS = True
except ImportError:  # pragma: no cover - exercised only without torch/transformers
    HAS_DEPS = False


@unittest.skipUnless(HAS_DEPS, "torch/transformers not installed")
class TestPagedKVCache(unittest.TestCase):
    def setUp(self) -> None:
        self.block_size = 2
        self.num_blocks = 6
        self.num_slots = self.block_size * self.num_blocks
        self.num_kv_heads = 2
        self.head_dim = 2
        self.buf = torch.zeros(1, 2, self.num_slots, self.num_kv_heads, self.head_dim)

    def _cache(self, block_table, start_pos, num_tokens):
        return PagedKVCache(
            kv_buffer=self.buf,
            block_table=block_table,
            block_size=self.block_size,
            num_layers=1,
            start_pos=start_pos,
            num_tokens=num_tokens,
        )

    def test_slot_mapping_is_non_contiguous(self) -> None:
        # positions 0,1 -> block 5 (slots 10,11); 2,3 -> block 1 (2,3); 4 -> block 3 (6)
        cache = self._cache([5, 1, 3], start_pos=2, num_tokens=3)
        self.assertEqual(cache.slot_ids(), [10, 11, 2, 3, 6])
        self.assertEqual(cache.get_seq_length(), 2)
        self.assertEqual(cache.get_mask_sizes(3), (5, 0))

    def test_update_writes_and_gathers_across_blocks(self) -> None:
        cache = self._cache([5, 1, 3], start_pos=2, num_tokens=3)
        k = torch.arange(1 * 2 * 3 * 2, dtype=torch.float32).reshape(1, 2, 3, 2)
        v = k + 100.0
        k_out, v_out = cache.update(k, v, layer_idx=0)

        self.assertEqual(tuple(k_out.shape), (1, 2, 5, 2))
        self.assertEqual(tuple(v_out.shape), (1, 2, 5, 2))

        # Positions 0 and 1 were not written by this step and are still zeros.
        self.assertTrue(torch.equal(k_out[0, :, 0], torch.zeros(2, 2)))
        self.assertTrue(torch.equal(k_out[0, :, 1], torch.zeros(2, 2)))
        # Positions 2,3,4 correspond to the newly written tokens 0,1,2.
        for i in range(3):
            self.assertTrue(torch.equal(k_out[0, :, 2 + i], k[0, :, i]))
            self.assertTrue(torch.equal(v_out[0, :, 2 + i], v[0, :, i]))

        # Written to the physical slots of blocks 1 and 3, not block 5.
        self.assertTrue(
            torch.equal(
                self.buf[0, 0, 2:4],
                k[0].transpose(0, 1)[:2],
            )
        )
        self.assertTrue(torch.equal(self.buf[0, 0, 6], k[0, :, 2]))
        self.assertTrue(torch.all(self.buf[0, 0, 10:12] == 0))
        self.assertEqual(cache.get_seq_length(), 5)

    def test_decode_step_appends_to_prefilled_blocks(self) -> None:
        # Prefill positions 0,1 into block 4.
        prefill = self._cache([4], start_pos=0, num_tokens=2)
        k = torch.ones(1, 2, 2, 2)
        prefill.update(k, k * 2.0, layer_idx=0)

        # Decode position 2 lives at block 1, offset 0 (slot 2).
        decode = self._cache([4, 1], start_pos=2, num_tokens=1)
        new_k = torch.full((1, 2, 1, 2), 3.0)
        new_v = torch.full((1, 2, 1, 2), 4.0)
        k_out, v_out = decode.update(new_k, new_v, layer_idx=0)

        self.assertEqual(tuple(k_out.shape), (1, 2, 3, 2))
        self.assertTrue(torch.equal(k_out[0, :, :2], torch.ones(2, 2, 2)))
        self.assertTrue(torch.equal(k_out[0, :, 2], torch.full((2, 2), 3.0)))
        self.assertTrue(torch.equal(v_out[0, :, :2], torch.full((2, 2, 2), 2.0)))
        self.assertTrue(torch.equal(v_out[0, :, 2], torch.full((2, 2), 4.0)))

    def test_short_block_table_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._cache([0], start_pos=0, num_tokens=3)

    def test_out_of_range_slot_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._cache([99], start_pos=0, num_tokens=1)

    def test_invalid_geometry_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._cache([0], start_pos=0, num_tokens=0)
        with self.assertRaises(ValueError):
            self._cache([0], start_pos=-1, num_tokens=1)

    def test_batch_size_must_be_one(self) -> None:
        cache = self._cache([0, 1], start_pos=0, num_tokens=2)
        with self.assertRaises(ValueError):
            cache.update(torch.zeros(2, 2, 2, 2), torch.zeros(2, 2, 2, 2), layer_idx=0)

    def test_layer_idx_checked(self) -> None:
        cache = self._cache([0], start_pos=0, num_tokens=1)
        with self.assertRaises(IndexError):
            cache.update(torch.zeros(1, 2, 1, 2), torch.zeros(1, 2, 1, 2), layer_idx=1)


if __name__ == "__main__":
    unittest.main()
