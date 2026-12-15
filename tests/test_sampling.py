import unittest

try:
    import torch

    from engine.sampling import sample_token
    from engine.types import SamplingParams

    HAS_DEPS = True
except ImportError:  # pragma: no cover
    HAS_DEPS = False


@unittest.skipUnless(HAS_DEPS, "torch not installed")
class TestSampling(unittest.TestCase):
    def test_greedy_takes_argmax(self) -> None:
        logits = torch.tensor([0.1, 0.9, 0.3, 0.2])
        self.assertEqual(sample_token(logits, SamplingParams(temperature=0.0)), 1)

    def test_seeded_sampling_is_reproducible(self) -> None:
        logits = torch.tensor([0.1, 0.2, 0.3, 0.4])
        params = SamplingParams(temperature=1.0, top_p=1.0, seed=11)
        gen1 = torch.Generator().manual_seed(11)
        gen2 = torch.Generator().manual_seed(11)
        first = [sample_token(logits, params, generator=gen1) for _ in range(5)]
        second = [sample_token(logits, params, generator=gen2) for _ in range(5)]
        self.assertEqual(first, second)
        self.assertTrue(all(0 <= token < 4 for token in first))

    def test_top_p_masks_tail_distribution(self) -> None:
        # Token 0 has almost all probability mass, so top_p=0.5 keeps only it.
        logits = torch.tensor([10.0, 0.0, -10.0])
        for seed in range(10):
            generator = torch.Generator().manual_seed(seed)
            token = sample_token(
                logits,
                SamplingParams(temperature=1.0, top_p=0.5, seed=seed),
                generator=generator,
            )
            self.assertEqual(token, 0)

    def test_temperature_zero_does_not_need_generator(self) -> None:
        self.assertEqual(
            sample_token(torch.tensor([0.0, 2.0, 1.0]), SamplingParams()), 1
        )


if __name__ == "__main__":
    unittest.main()
