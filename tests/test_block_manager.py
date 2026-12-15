import unittest

from engine.cache.block_manager import BlockManager, OutOfMemoryError


class TestBlockManager(unittest.TestCase):
    def setUp(self) -> None:
        self.m = BlockManager(num_blocks=4, block_size=4)

    # ------------------------------------------------------------- allocate
    def test_allocate_returns_distinct_blocks(self) -> None:
        ids = self.m.allocate_blocks(3)
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual(self.m.num_used_blocks, 3)
        self.assertEqual(self.m.num_free_blocks, 1)
        for block_id in ids:
            self.assertEqual(self.m.ref_count(block_id), 1)

    def test_free_recycles_block(self) -> None:
        a = self.m.allocate()
        self.m.free(a)
        self.assertEqual(self.m.num_free_blocks, 4)
        # Freed blocks return to the pool and are handed out again (FIFO order).
        self.assertEqual(set(self.m.allocate_blocks(4)), {0, 1, 2, 3})

    def test_allocate_zero_blocks(self) -> None:
        self.assertEqual(self.m.allocate_blocks(0), [])
        self.assertEqual(self.m.num_free_blocks, 4)

    def test_allocate_oom_leaves_state_unchanged(self) -> None:
        self.m.allocate_blocks(3)
        with self.assertRaises(OutOfMemoryError):
            self.m.allocate_blocks(2)
        self.assertEqual(self.m.num_used_blocks, 3)
        self.assertEqual(self.m.num_free_blocks, 1)

    def test_allocate_single_oom(self) -> None:
        self.m.allocate_blocks(4)
        with self.assertRaises(OutOfMemoryError):
            self.m.allocate()
        self.assertEqual(self.m.num_free_blocks, 0)

    # ----------------------------------------------------------------- free
    def test_double_free_raises(self) -> None:
        a = self.m.allocate()
        self.m.free(a)
        with self.assertRaises(ValueError):
            self.m.free(a)

    def test_free_unallocated_block_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.m.free(0)

    def test_free_out_of_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.m.free(4)

    def test_free_blocks_is_atomic_on_validation_error(self) -> None:
        a, b = self.m.allocate_blocks(2)
        with self.assertRaises(ValueError):
            self.m.free_blocks([a, 3])  # 3 is not allocated
        self.assertEqual(self.m.ref_count(a), 1)
        self.assertEqual(self.m.ref_count(b), 1)
        with self.assertRaises(ValueError):
            self.m.free_blocks([a, a])
        self.assertEqual(self.m.ref_count(a), 1)

    # ----------------------------------------------------------------- fork
    def test_fork_keeps_block_allocated_until_last_reference(self) -> None:
        a = self.m.allocate()
        self.m.fork(a)
        self.assertEqual(self.m.ref_count(a), 2)
        self.m.free(a)
        self.assertTrue(self.m.is_allocated(a))
        self.assertEqual(self.m.num_free_blocks, 3)
        self.m.free(a)
        self.assertFalse(self.m.is_allocated(a))
        self.assertEqual(self.m.num_free_blocks, 4)

    def test_fork_unallocated_block_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.m.fork(1)

    def test_fork_blocks_is_atomic_on_validation_error(self) -> None:
        a = self.m.allocate()
        with self.assertRaises(ValueError):
            self.m.fork_blocks([a, 2])
        self.assertEqual(self.m.ref_count(a), 1)

    # ---------------------------------------------------------------- layout
    def test_slot_for_maps_block_and_offset(self) -> None:
        a = self.m.allocate()
        self.assertEqual(self.m.slot_for(a, 0), a * 4)
        self.assertEqual(self.m.slot_for(a, 3), a * 4 + 3)
        with self.assertRaises(IndexError):
            self.m.slot_for(a, 4)
        with self.assertRaises(ValueError):
            self.m.slot_for(1, 0)  # block 1 is not allocated

    def test_num_blocks_for_tokens(self) -> None:
        cases = {0: 0, 1: 1, 4: 1, 5: 2, 8: 2, 9: 3}
        for num_tokens, expected in cases.items():
            self.assertEqual(self.m.num_blocks_for_tokens(num_tokens), expected)
        with self.assertRaises(ValueError):
            self.m.num_blocks_for_tokens(-1)

    def test_invalid_constructor_args(self) -> None:
        with self.assertRaises(ValueError):
            BlockManager(0)
        with self.assertRaises(ValueError):
            BlockManager(4, block_size=0)


if __name__ == "__main__":
    unittest.main()
