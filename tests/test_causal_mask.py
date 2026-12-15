import unittest

try:
    import torch

    from engine.model.runner import build_causal_mask

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestBuildCausalMask(unittest.TestCase):
    def test_decode_row_sees_full_prefix(self) -> None:
        mask = build_causal_mask(1, 4, 3, torch.float32, "cpu")
        self.assertEqual(tuple(mask.shape), (1, 1, 1, 4))
        self.assertTrue(torch.equal(mask, torch.zeros(1, 1, 1, 4)))

    def test_chunk_prefill_offsets_rows(self) -> None:
        mask = build_causal_mask(2, 4, 2, torch.float32, "cpu")
        self.assertEqual(mask[0, 0, 0, :3].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(mask[0, 0, 0, 3].item(), torch.finfo(torch.float32).min)
        self.assertEqual(mask[0, 0, 1, :].tolist(), [0.0, 0.0, 0.0, 0.0])

    def test_prefill_from_zero(self) -> None:
        mask = build_causal_mask(3, 3, 0, torch.float32, "cpu")
        allowed = mask[0, 0] == 0
        expected = torch.tril(torch.ones(3, 3, dtype=torch.bool))
        self.assertTrue(torch.equal(allowed, expected))

    def test_invalid_geometry_rejected(self) -> None:
        for args in [(0, 3, 0), (2, 0, 0), (2, 3, -1), (2, 3, 2)]:
            with self.assertRaises(ValueError):
                build_causal_mask(*args, torch.float32, "cpu")


if __name__ == "__main__":
    unittest.main()
