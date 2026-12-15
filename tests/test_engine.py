import unittest

from engine.cache.block_manager import BlockManager, OutOfMemoryError
from engine.config import EngineConfig
from engine.engine import Engine
from engine.types import Request, SamplingParams, SequenceStatus


class FakeLogits:
    def __init__(self, token: int) -> None:
        self.token = token

    def argmax(self) -> int:
        return self.token


class ScriptedRunner:
    """Deterministic runner that emits a fixed token sequence on every request."""

    def __init__(self, tokens, eos_token_ids=()):
        self.tokens = list(tokens)
        self.eos_token_ids = set(eos_token_ids)
        self.calls: list[tuple[int, int, int]] = []

    def forward(self, batch):
        run = batch.runs[0]
        sequence = run.sequence
        self.calls.append((run.start, run.num_tokens, len(sequence.block_table)))
        index = len(sequence.generated_ids)
        if index >= len(self.tokens):
            raise AssertionError("scripted token sequence exhausted")
        return [FakeLogits(self.tokens[index])]


def make_engine(runner, **overrides) -> Engine:
    options = dict(
        model_name="fake",
        block_size=4,
        num_gpu_blocks=8,
        max_model_len=32,
        dtype="float32",
    )
    options.update(overrides)
    config = EngineConfig(**options)
    return Engine(
        config,
        runner=runner,
        block_manager=BlockManager(config.num_gpu_blocks, config.block_size),
    )


def make_request(prompt_ids, max_tokens=8, **kwargs) -> Request:
    return Request(prompt_ids=list(prompt_ids), sampling_params=SamplingParams(max_tokens=max_tokens), **kwargs)


class TestEngineFakeRunner(unittest.TestCase):
    def test_length_stop_frees_blocks_and_call_pattern(self) -> None:
        runner = ScriptedRunner([5, 6, 7])
        engine = make_engine(runner)
        sequence = engine.generate(make_request([1, 2, 3], max_tokens=3))

        self.assertEqual(sequence.generated_ids, [5, 6, 7])
        self.assertEqual(sequence.finish_reason, "length")
        self.assertEqual(sequence.status, SequenceStatus.FINISHED)
        self.assertEqual(engine.block_manager.num_used_blocks, 0)
        # prefill (0, 3), then one token per decode step at positions 3 and 4.
        # Prompt length 3 occupies 1 block; decoding the token at position 4
        # (end=5) is the first forward that needs a second block.
        self.assertEqual(runner.calls, [(0, 3, 1), (3, 1, 1), (4, 1, 2)])
        self.assertEqual(sequence.num_computed_tokens, 5)
        self.assertEqual(sequence.token_ids, [1, 2, 3, 5, 6, 7])

    def test_eos_stop(self) -> None:
        runner = ScriptedRunner([5, 2, 9], eos_token_ids={2})
        engine = make_engine(runner)
        sequence = engine.generate(make_request([1, 2, 3], max_tokens=10))

        self.assertEqual(sequence.generated_ids, [5, 2])
        self.assertEqual(sequence.finish_reason, "stop")
        self.assertEqual(engine.block_manager.num_used_blocks, 0)
        self.assertEqual(runner.calls, [(0, 3, 1), (3, 1, 1)])

    def test_token_exactly_on_block_boundary_grows_table(self) -> None:
        # Prompt length 4 fills block 0 exactly; decoding a 5th token needs a
        # new physical block before the forward that computes it.
        runner = ScriptedRunner([5, 6])
        engine = make_engine(runner)
        sequence = engine.generate(make_request([1, 2, 3, 4], max_tokens=2))

        self.assertEqual(sequence.generated_ids, [5, 6])
        self.assertEqual(runner.calls, [(0, 4, 1), (4, 1, 2)])
        self.assertEqual(engine.block_manager.num_used_blocks, 0)

    def test_max_tokens_zero_short_circuits(self) -> None:
        runner = ScriptedRunner([])
        engine = make_engine(runner)
        sequence = engine.generate(make_request([1, 2, 3], max_tokens=0))

        self.assertEqual(sequence.generated_ids, [])
        self.assertEqual(sequence.finish_reason, "length")
        self.assertEqual(runner.calls, [])
        self.assertEqual(engine.block_manager.num_used_blocks, 0)

    def test_max_model_len_caps_generation(self) -> None:
        runner = ScriptedRunner([5, 6, 7, 8])
        engine = make_engine(runner, max_model_len=6)
        sequence = engine.generate(make_request([1, 2, 3, 4], max_tokens=10))

        # 6 - 4 = 2 new tokens are allowed by the context window.
        self.assertEqual(sequence.generated_ids, [5, 6])
        self.assertEqual(sequence.finish_reason, "length")

    def test_single_token_prompt(self) -> None:
        runner = ScriptedRunner([5, 6, 7])
        engine = make_engine(runner)
        sequence = engine.generate(make_request([1], max_tokens=3))

        self.assertEqual(sequence.generated_ids, [5, 6, 7])
        self.assertEqual(runner.calls, [(0, 1, 1), (1, 1, 1), (2, 1, 1)])

    def test_empty_prompt_rejected(self) -> None:
        engine = make_engine(ScriptedRunner([]))
        with self.assertRaises(ValueError):
            engine.generate(make_request([], max_tokens=1))

    def test_prompt_longer_than_context_rejected(self) -> None:
        engine = make_engine(ScriptedRunner([]), max_model_len=4)
        with self.assertRaises(ValueError):
            engine.generate(make_request([1, 2, 3, 4, 5], max_tokens=1))
        self.assertEqual(engine.block_manager.num_used_blocks, 0)

    def test_non_greedy_sampling_with_seed_is_reproducible(self) -> None:
        import torch

        class TorchRunner:
            eos_token_ids = set()

            def forward(self, batch):
                run = batch.runs[0]
                return [torch.tensor([0.05, 0.15, 0.30, 0.50], dtype=torch.float32)]

        def run(seed):
            engine = make_engine(TorchRunner())
            return engine.generate(
                Request(
                    prompt_ids=[1],
                    sampling_params=SamplingParams(
                        temperature=1.0, top_p=0.95, max_tokens=4, seed=seed
                    ),
                )
            )

        first, second = run(7), run(7)
        self.assertEqual(first.generated_ids, second.generated_ids)
        self.assertEqual(first.finish_reason, "length")
        self.assertEqual(len(first.generated_ids), 4)
        self.assertTrue(all(0 <= token < 4 for token in first.generated_ids))

    def test_adapter_not_implemented(self) -> None:
        engine = make_engine(ScriptedRunner([]))
        with self.assertRaises(NotImplementedError):
            engine.generate(make_request([1], adapter_id="demo"))

    def test_oom_during_growth_frees_allocated_blocks(self) -> None:
        # 9 prompt tokens need 3 blocks; the engine only has 2.
        runner = ScriptedRunner([5])
        engine = make_engine(runner, num_gpu_blocks=2)
        with self.assertRaises(OutOfMemoryError):
            engine.generate(make_request([1] * 9, max_tokens=4))
        self.assertEqual(runner.calls, [])
        self.assertEqual(engine.block_manager.num_used_blocks, 0)

    def test_error_inside_forward_frees_blocks(self) -> None:
        class FailingRunner:
            def __init__(self):
                self.calls = 0

            def forward(self, batch):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("boom")
                return [FakeLogits(5)]

        runner = FailingRunner()
        engine = make_engine(runner)
        with self.assertRaises(RuntimeError):
            engine.generate(make_request([1, 2, 3], max_tokens=5))
        self.assertEqual(engine.block_manager.num_used_blocks, 0)


if __name__ == "__main__":
    unittest.main()
