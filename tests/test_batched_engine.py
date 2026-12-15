"""Batched generation parity on the tiny Qwen2 model."""

import unittest

try:
    import torch

    from engine.config import EngineConfig
    from engine.engine import Engine
    from engine.model.runner import ModelRunner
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
class TestBatchedEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = make_tiny_model(seed=0)

    def make_engine(self, **overrides):
        options = dict(
            model_name="tiny",
            block_size=4,
            num_gpu_blocks=64,
            max_model_len=128,
            max_num_batched_tokens=256,
            max_num_seqs=8,
            dtype="float32",
        )
        options.update(overrides)
        config = EngineConfig(**options)
        runner = ModelRunner(config)
        runner.load(model=self.model)
        return Engine(config, runner=runner)

    @staticmethod
    def instrument(engine):
        calls = []
        original_forward = engine.runner.forward

        def forward(batch):
            calls.append(
                [(run.start, run.num_tokens) for run in batch.runs]
            )
            return original_forward(batch)

        engine.runner.forward = forward
        return calls

    @staticmethod
    def drive_until_finished(engine, sequences, max_steps=200):
        for _ in range(max_steps):
            if all(seq.status.value == "finished" for seq in sequences):
                break
            engine.step()
        else:  # pragma: no cover
            raise AssertionError("batched engine did not finish")

    def test_batched_requests_match_hf_individual(self) -> None:
        engine = self.make_engine()
        calls = self.instrument(engine)
        prompts = [[3, 1, 4, 1, 5], [7, 7, 1, 2, 3]]
        sequences = [
            engine.add_request(
                Request(
                    prompt_ids=list(prompt),
                    sampling_params=SamplingParams(max_tokens=6),
                )
            )
            for prompt in prompts
        ]
        self.drive_until_finished(engine, sequences)

        for prompt, sequence in zip(prompts, sequences):
            self.assertEqual(
                sequence.generated_ids, hf_greedy(self.model, prompt, 6)
            )
        # Both prompts were prefilled in a single two-run forward.
        self.assertEqual(len(calls[0]), 2)
        self.assertTrue(any(len(call) == 2 for call in calls))
        self.assertEqual(engine.block_manager.num_used_blocks, 0)

    def test_mixed_decode_and_prefill_batch_matches_hf(self) -> None:
        engine = self.make_engine()
        calls = self.instrument(engine)
        prompt_a = [3, 1, 4, 1, 5]
        prompt_b = [7, 7, 1, 2, 3]
        seq_a = engine.add_request(
            Request(
                prompt_ids=list(prompt_a),
                sampling_params=SamplingParams(max_tokens=5),
            )
        )
        engine.step()  # A prefill
        seq_b = engine.add_request(
            Request(
                prompt_ids=list(prompt_b),
                sampling_params=SamplingParams(max_tokens=5),
            )
        )
        engine.step()  # A decode + B prefill in one batch
        self.drive_until_finished(engine, [seq_a, seq_b])

        self.assertTrue(
            any(sorted(num_tokens for _, num_tokens in call) == [1, 5] for call in calls),
            calls,
        )
        self.assertEqual(seq_a.generated_ids, hf_greedy(self.model, prompt_a, 5))
        self.assertEqual(seq_b.generated_ids, hf_greedy(self.model, prompt_b, 5))
        self.assertEqual(engine.block_manager.num_used_blocks, 0)

    def test_chunked_prefill_matches_hf(self) -> None:
        engine = self.make_engine(max_num_batched_tokens=4)
        calls = self.instrument(engine)
        prompt = [3, 1, 4, 1, 5, 9, 2, 6, 5]
        sequence = engine.add_request(
            Request(
                prompt_ids=list(prompt),
                sampling_params=SamplingParams(max_tokens=4),
            )
        )
        self.drive_until_finished(engine, [sequence])

        # Chunked prefill slices in order: (0,4), (4,4), (8,1).
        starts = [run for call in calls for run in call]
        self.assertEqual(starts[:3], [(0, 4), (4, 4), (8, 1)])
        self.assertEqual(sequence.generated_ids, hf_greedy(self.model, prompt, 4))
        self.assertEqual(engine.block_manager.num_used_blocks, 0)


if __name__ == "__main__":
    unittest.main()
