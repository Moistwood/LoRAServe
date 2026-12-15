import unittest

try:
    import torch

    from engine.cache.batched_kv_cache import BatchedPagedKVCache

    HAS_DEPS = True
except ImportError:  # pragma: no cover
    HAS_DEPS = False


@unittest.skipUnless(HAS_DEPS, "torch/transformers not installed")
class TestBatchedPagedKVCache(unittest.TestCase):
    def setUp(self) -> None:
        self.block_size = 2
        self.num_blocks = 8
        self.num_slots = self.block_size * self.num_blocks
        self.num_kv_heads = 2
        self.head_dim = 2
        self.buf = torch.zeros(1, 2, self.num_slots, self.num_kv_heads, self.head_dim)
        # Prefill block 5 (slots 10, 11) with a sentinel for sequence A's prefix.
        self.buf[:, :, 10:12] = 7.0

    def _cache(self, **kwargs):
        params = dict(
            kv_buffer=self.buf,
            block_tables=[[5, 1, 3], [7, 0]],
            block_size=self.block_size,
            num_layers=1,
            start_positions=[2, 0],
            num_tokens=[2, 3],
        )
        params.update(kwargs)
        return BatchedPagedKVCache(**params)

    def test_mixed_query_lengths_write_and_gather(self) -> None:
        cache = self._cache()
        self.assertEqual(cache.slot_ids(0), [10, 11, 2, 3])
        self.assertEqual(cache.slot_ids(1), [14, 15, 0])
        self.assertEqual(cache.get_seq_length(), 2)
        self.assertEqual(cache.get_mask_sizes(3), (4, 0))

        # A is left-padded by one query row (99.0 is padding, must never be written).
        k = torch.zeros(2, self.num_kv_heads, 3, self.head_dim)
        k[0, :, 0, :] = 99.0
        a_real = torch.tensor(
            [[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]]
        ).reshape(self.num_kv_heads, 2, self.head_dim)
        k[0, :, 1:, :] = a_real
        b_real = torch.arange(
            1, 1 + self.num_kv_heads * 3 * self.head_dim, dtype=torch.float32
        ).reshape(self.num_kv_heads, 3, self.head_dim)
        k[1] = b_real
        v = k + 1000.0

        k_out, v_out = cache.update(k, v, layer_idx=0)
        self.assertEqual(tuple(k_out.shape), (2, 2, 4, 2))
        self.assertEqual(tuple(v_out.shape), (2, 2, 4, 2))
        self.assertEqual(cache.get_seq_length(), 4)

        # A positions 0,1 come from the pre-existing block 5 prefix.
        self.assertTrue(torch.equal(k_out[0, :, 0:2, :], torch.full((2, 2, 2), 7.0)))
        self.assertTrue(torch.equal(k_out[0, :, 2:4, :], a_real))
        self.assertTrue(torch.equal(v_out[0, :, 2:4, :], a_real + 1000.0))
        # B is fully real and right-padded to max_kv_len=4 with zeros.
        self.assertTrue(torch.equal(k_out[1, :, 0:3, :], b_real))
        self.assertTrue(torch.equal(k_out[1, :, 3, :], torch.zeros(2, 2)))
        self.assertTrue(torch.equal(v_out[1, :, 0:3, :], b_real + 1000.0))

        # Physical writes use each sequence's block table, not its padding.
        self.assertTrue(torch.equal(self.buf[0, 0, 2, 0], a_real[0, 0]))
        self.assertTrue(torch.equal(self.buf[0, 0, 2, 1], a_real[1, 0]))
        self.assertTrue(torch.equal(self.buf[0, 1, 2, 1], a_real[1, 0] + 1000.0))
        self.assertTrue(torch.equal(self.buf[0, 0, 3, 0], a_real[0, 1]))
        self.assertTrue(torch.equal(self.buf[0, 0, 14, 0], b_real[0, 0]))
        self.assertTrue(torch.equal(self.buf[0, 0, 15, 1], b_real[1, 1]))
        self.assertTrue(torch.equal(self.buf[0, 0, 0, 0], b_real[0, 2]))
        self.assertFalse(torch.any(self.buf == 99.0))
        self.assertTrue(torch.all(self.buf[:, :, 12:14] == 0))

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            self._cache(num_tokens=[2])  # length mismatch
        with self.assertRaises(ValueError):
            self._cache(num_tokens=[])
        with self.assertRaises(ValueError):
            self._cache(num_tokens=[0, 1])
        with self.assertRaises(ValueError):
            self._cache(block_tables=[[5], [7, 0]])
        with self.assertRaises(ValueError):
            self._cache(num_layers=2)

        cache = self._cache()
        with self.assertRaises(ValueError):
            cache.update(torch.zeros(1, 2, 3, 2), torch.zeros(1, 2, 3, 2), layer_idx=0)
        with self.assertRaises(ValueError):
            cache.update(torch.zeros(2, 2, 2, 2), torch.zeros(2, 2, 2, 2), layer_idx=0)
        with self.assertRaises(IndexError):
            cache.update(torch.zeros(2, 2, 3, 2), torch.zeros(2, 2, 3, 2), layer_idx=1)


if __name__ == "__main__":
    unittest.main()
