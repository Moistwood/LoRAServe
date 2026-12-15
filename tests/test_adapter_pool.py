"""AdapterPool state machine, eviction order and CUDA copy tests."""

import unittest

try:
    import torch

    from engine.cache.adapter_pool import (
        AdapterPool,
        AdapterPoolError,
        AdapterPoolFullError,
        AdapterState,
        AdapterNotFoundError,
        DuplicateAdapterError,
    )

    HAS_DEPS = True
except ImportError:  # pragma: no cover
    HAS_DEPS = False


def _weights(rank=2, in_features=4, out_features=3, *, seed=0, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    return {
        "model.layers.0.self_attn.q_proj": (
            torch.randn(rank, in_features, generator=generator, dtype=dtype),
            torch.randn(out_features, rank, generator=generator, dtype=dtype),
        )
    }


def _payload(pool, adapter_id):
    weights = pool.get_cpu_weights(adapter_id)
    return weights["model.layers.0.self_attn.q_proj"]

_MODULE = "model.layers.0.self_attn.q_proj"


@unittest.skipUnless(HAS_DEPS, "torch not installed")
class TestAdapterPool(unittest.TestCase):
    def test_register_copies_weights_and_metadata(self):
        pool = AdapterPool(2, rank=2, device="cpu", dtype=torch.float32)
        weights = _weights(seed=1)
        pool.register("a", weights, rank=2, alpha=4.0)

        self.assertEqual(pool.status("a"), AdapterState.CPU)
        self.assertIsNone(pool.slot_of("a"))
        self.assertEqual(pool.module_names, (_MODULE,))
        self.assertEqual(pool.scale_of("a"), 2.0)

        # The pool owns its CPU copy: mutating the source must not change it.
        original_a, original_b = weights[_MODULE]
        expected_a, expected_b = original_a.clone(), original_b.clone()
        original_a.add_(100.0)
        actual_a, actual_b = _payload(pool, "a")
        self.assertTrue(torch.equal(actual_a, expected_a))
        self.assertTrue(torch.equal(actual_b, expected_b))

    def test_invalid_registration_and_lookup(self):
        pool = AdapterPool(1, rank=2)
        pool.register("a", _weights(), rank=2, alpha=2.0)
        with self.assertRaises(DuplicateAdapterError):
            pool.register("a", _weights(seed=2), rank=2, alpha=2.0)
        with self.assertRaises(AdapterNotFoundError):
            pool.acquire("missing")
        with self.assertRaises(AdapterNotFoundError):
            pool.status("missing")
        with self.assertRaises(ValueError):
            pool.register("bad-rank", _weights(rank=3), rank=3, alpha=2.0)
        with self.assertRaises(ValueError):
            pool.register(
                "bad-shape",
                {_MODULE: (torch.zeros(2, 5), torch.zeros(3, 2))},
                rank=2,
                alpha=2.0,
            )
        with self.assertRaises(ValueError):
            pool.register("bad-alpha", _weights(seed=3), rank=2, alpha=0.0)
        with self.assertRaises(ValueError):
            AdapterPool(0)
        with self.assertRaises(ValueError):
            AdapterPool(1, rank=0)

    def test_acquire_release_and_ref_count(self):
        pool = AdapterPool(1, rank=2)
        pool.register("a", _weights(), rank=2, alpha=2.0)

        slot = pool.acquire("a")
        self.assertEqual(slot, 0)
        self.assertEqual(pool.status("a"), AdapterState.GPU_RESIDENT)
        self.assertEqual(pool.slot_of("a"), 0)
        self.assertEqual(pool.slots[0].ref_count, 1)
        self.assertEqual(pool.acquire("a"), 0)
        self.assertEqual(pool.slots[0].ref_count, 2)

        pool.release("a")
        self.assertEqual(pool.slots[0].ref_count, 1)
        self.assertEqual(pool.evict_idle(), 0)  # still pinned
        self.assertEqual(pool.status("a"), AdapterState.GPU_RESIDENT)

        pool.release("a")
        with self.assertRaises(AdapterPoolError):
            pool.release("a")  # unbalanced release
        self.assertEqual(pool.evict_idle(), 1)
        self.assertEqual(pool.status("a"), AdapterState.CPU)
        self.assertIsNone(pool.slot_of("a"))
        self.assertRaises(AdapterPoolError, pool.slot_weights, 0, _MODULE)

        # Re-acquiring reloads the CPU copy into the same free slot.
        self.assertEqual(pool.acquire("a"), 0)
        self.assertEqual(pool.status("a"), AdapterState.GPU_RESIDENT)

    def test_lru_eviction_and_full_pool(self):
        pool = AdapterPool(2, rank=2)
        for name, seed in (("a", 0), ("b", 1), ("c", 2)):
            pool.register(name, _weights(seed=seed), rank=2, alpha=2.0)

        slot_a = pool.acquire("a")
        slot_b = pool.acquire("b")
        self.assertEqual((slot_a, slot_b), (0, 1))
        pool.release("a")  # a is now the least-recently-used idle slot
        pool.release("b")

        slot_c = pool.acquire("c")
        self.assertEqual(slot_c, 0)  # evicted a, reused its slot
        self.assertEqual(pool.status("a"), AdapterState.CPU)
        self.assertEqual(pool.status("c"), AdapterState.GPU_RESIDENT)

        # Both slots are now occupied: b idle, c pinned; acquiring a must evict b.
        slot_a = pool.acquire("a")
        self.assertEqual(slot_a, 1)
        self.assertEqual(pool.status("b"), AdapterState.CPU)
        self.assertEqual(pool.status("a"), AdapterState.GPU_RESIDENT)

        # Both slots are pinned (c in slot 0, a in slot 1): no idle slot to evict.
        with self.assertRaises(AdapterPoolFullError):
            pool.acquire("b")
        pool.release("c")
        pool.release("a")
        self.assertEqual(pool.acquire("b"), 0)  # c is now the LRU idle victim

    def test_prefetch_then_acquire(self):
        pool = AdapterPool(1, rank=2)
        pool.register("a", _weights(), rank=2, alpha=2.0)
        slot = pool.prefetch("a")
        self.assertEqual(slot, 0)
        self.assertEqual(pool.status("a"), AdapterState.LOADING)
        self.assertEqual(pool.slots[0].ref_count, 0)
        self.assertEqual(pool.acquire("a"), slot)
        self.assertEqual(pool.status("a"), AdapterState.GPU_RESIDENT)
        self.assertEqual(pool.slots[0].ref_count, 1)
        self.assertEqual(pool.prefetch("a"), slot)  # resident: no reload
        pool.release("a")
        self.assertEqual(pool.evict_idle(), 1)
        self.assertEqual(pool.evict_idle(), 0)

    def test_different_module_sets_leave_zero_rows(self):
        pool = AdapterPool(2, rank=2)
        other = "model.layers.0.self_attn.v_proj"
        pool.register("a", _weights(seed=0), rank=2, alpha=2.0)
        pool.register(
            "b",
            {other: (torch.ones(2, 4), torch.ones(3, 2))},
            rank=2,
            alpha=2.0,
        )
        slot_b = pool.acquire("b")
        a, b = pool.slot_weights(slot_b, _MODULE)
        self.assertTrue(torch.equal(a, torch.zeros_like(a)))
        self.assertTrue(torch.equal(b, torch.zeros_like(b)))
        a2, _ = pool.slot_weights(slot_b, other)
        self.assertTrue(torch.equal(a2, torch.ones_like(a2)))


@unittest.skipUnless(HAS_DEPS and torch.cuda.is_available(), "CUDA not available")
class TestAdapterPoolCUDA(unittest.TestCase):
    def test_pinned_cpu_copy_and_h2d_d2h_roundtrip(self):
        pool = AdapterPool(1, rank=2, device="cuda", dtype=torch.float16)
        weights = _weights(seed=5, dtype=torch.float16)
        pool.register("a", weights, rank=2, alpha=2.0)
        cpu_a, cpu_b = _payload(pool, "a")
        self.assertTrue(cpu_a.is_pinned())
        self.assertTrue(cpu_b.is_pinned())
        expected_a, expected_b = cpu_a.clone(), cpu_b.clone()
        self.assertEqual(pool.status("a"), AdapterState.CPU)

        slot = pool.prefetch("a")
        self.assertEqual(pool.status("a"), AdapterState.LOADING)
        self.assertEqual(pool.acquire("a"), slot)
        self.assertEqual(pool.status("a"), AdapterState.GPU_RESIDENT)
        gpu_a, gpu_b = pool.slot_weights(slot, _MODULE)
        self.assertEqual(gpu_a.device.type, "cuda")
        self.assertTrue(torch.equal(gpu_a.cpu(), cpu_a))
        self.assertTrue(torch.equal(gpu_b.cpu(), cpu_b))
        self.assertEqual(pool.slot_scale(slot), 1.0)

        pool.release("a")
        self.assertEqual(pool.evict_idle(), 1)
        self.assertEqual(pool.status("a"), AdapterState.CPU)
        cpu_a_after, cpu_b_after = _payload(pool, "a")
        self.assertTrue(cpu_a_after.is_pinned())
        self.assertTrue(torch.equal(cpu_a_after, expected_a))
        self.assertTrue(torch.equal(cpu_b_after, expected_b))

        # Reload from the CPU pinned copy after eviction.
        self.assertEqual(pool.acquire("a"), slot)
        gpu_a2, _ = pool.slot_weights(slot, _MODULE)
        self.assertTrue(torch.equal(gpu_a2.cpu(), cpu_a))


if __name__ == "__main__":
    unittest.main()
