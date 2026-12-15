import unittest

from engine.kernels.sgmv import group_tokens_by_slot


class TestGroupTokensBySlot(unittest.TestCase):
    def test_example(self) -> None:
        token_indices, seg_offsets, seg_ids = group_tokens_by_slot([1, 0, 1, 2, 0])
        self.assertEqual(token_indices, [1, 4, 0, 2, 3])
        self.assertEqual(seg_offsets, [0, 2, 4, 5])
        self.assertEqual(seg_ids, [0, 1, 2])

    def test_empty(self) -> None:
        self.assertEqual(group_tokens_by_slot([]), ([], [0], []))

    def test_single_segment(self) -> None:
        self.assertEqual(group_tokens_by_slot([3, 3, 3]), ([0, 1, 2], [0, 3], [3]))

    def test_order_within_segment_is_preserved(self) -> None:
        token_indices, seg_offsets, seg_ids = group_tokens_by_slot([2, 1, 2, 1])
        self.assertEqual(token_indices, [1, 3, 0, 2])
        self.assertEqual(seg_offsets, [0, 2, 4])
        self.assertEqual(seg_ids, [1, 2])

    def test_negative_slot_raises(self) -> None:
        with self.assertRaises(ValueError):
            group_tokens_by_slot([0, -1])


if __name__ == "__main__":
    unittest.main()
