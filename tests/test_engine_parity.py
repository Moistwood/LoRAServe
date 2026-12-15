"""Token-for-token greedy parity with HuggingFace on a tiny synthetic Qwen2."""

import unittest

try:
    import torch

    from engine.engine import Engine
    from engine.model.runner import ModelRunner
    from engine.config import EngineConfig
    from engine.types import Request, SamplingParams

    try:
        from tests.tiny_model import make_tiny_model
    except ImportError:
        from tiny_model import make_tiny_model

    HAS_DEPS = True
except ImportError:  # pragma: no cover
    HAS_DEPS = False


def hf_greedy(model, prompt_ids, max_new_tokens):
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=0,
        )
    return output[0, len(prompt_ids):].tolist()


@unittest.skipUnless(HAS_DEPS, "torch/transformers not installed")
class TestGreedyParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = make_tiny_model(seed=0)

    def make_engine(self, **overrides):
        options = dict(
            model_name="tiny",
            block_size=4,
            num_gpu_blocks=64,
            max_model_len=128,
            dtype="float32",
        )
        options.update(overrides)
        config = EngineConfig(**options)
        runner = ModelRunner(config)
        runner.load(model=self.model)
        return Engine(config, runner=runner)

    def assert_parity(self, prompt_ids, max_tokens, engine=None):
        engine = engine or self.make_engine()
        sequence = engine.generate(
            Request(prompt_ids=list(prompt_ids), sampling_params=SamplingParams(max_tokens=max_tokens))
        )
        expected = hf_greedy(self.model, prompt_ids, max_tokens)
        self.assertEqual(sequence.generated_ids, expected)
        return sequence

    def test_multi_block_prompt(self) -> None:
        prompt = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5]  # 11 tokens
        sequence = self.assert_parity(prompt, 8, self.make_engine(block_size=4))
        self.assertEqual(len(sequence.generated_ids), 8)

    def test_short_prompt_long_generation(self) -> None:
        prompt = [7, 7, 1, 2, 3]  # 5 tokens
        sequence = self.assert_parity(prompt, 16, self.make_engine(block_size=4))
        self.assertEqual(len(sequence.generated_ids), 16)

    def test_single_token_prompt(self) -> None:
        self.assert_parity([42], 6, self.make_engine(block_size=4))

    def test_block_size_one(self) -> None:
        self.assert_parity([1, 2, 3, 4, 5, 6], 4, self.make_engine(block_size=1))

    def test_max_model_len_cap_matches_hf(self) -> None:
        prompt = [7, 7, 1, 2, 3]  # 5 tokens
        engine = self.make_engine(block_size=4, max_model_len=8)
        sequence = engine.generate(
            Request(prompt_ids=prompt, sampling_params=SamplingParams(max_tokens=10))
        )
        self.assertEqual(sequence.generated_ids, hf_greedy(self.model, prompt, 3))
        self.assertEqual(sequence.generated_ids, hf_greedy(self.model, prompt, 10)[:3])
        self.assertEqual(len(sequence.generated_ids), 3)
        self.assertEqual(sequence.finish_reason, "length")

    def test_fragmented_free_list_is_honored(self) -> None:
        engine = self.make_engine(block_size=4, num_gpu_blocks=8)
        block_manager = engine.block_manager
        kept = block_manager.allocate_blocks(4)  # blocks 0,1,2,3
        block_manager.free(kept[1])  # block 1 to the back of the free queue
        block_manager.free(kept[3])  # block 3 after it
        # Free queue is now [4, 5, 6, 7, 1, 3]; keep blocks 0 and 2 in use.
        prompt = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5]
        sequence = self.assert_parity(prompt, 8, engine)
        self.assertEqual(len(sequence.generated_ids), 8)
        self.assertEqual(block_manager.num_used_blocks, 2)
        self.assertEqual(block_manager.is_allocated(0), True)
        self.assertEqual(block_manager.is_allocated(2), True)
        self.assertEqual(block_manager.is_allocated(1), False)
        self.assertEqual(block_manager.is_allocated(3), False)


if __name__ == "__main__":
    unittest.main()
