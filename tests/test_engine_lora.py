"""End-to-end multi-LoRA integration tests on the tiny Qwen2 model (M3)."""

import copy
import tempfile
import unittest
from pathlib import Path

try:
    import torch

    from engine.cache.adapter_pool import (
        AdapterNotFoundError,
        AdapterPool,
        AdapterPoolFullError,
        AdapterState,
        DuplicateAdapterError,
    )
    from engine.cache.block_manager import OutOfMemoryError
    from engine.config import EngineConfig
    from engine.engine import Engine
    from engine.model.lora import load_lora_adapter
    from engine.model.runner import ModelRunner
    from engine.types import Request, SamplingParams, SequenceStatus

    try:
        from tests.test_lora import _make_adapter_weights, _write_peft_adapter
        from tests.tiny_model import make_tiny_model
    except ImportError:
        from test_lora import _make_adapter_weights, _write_peft_adapter
        from tiny_model import make_tiny_model

    HAS_DEPS = True
except ImportError:  # pragma: no cover
    HAS_DEPS = False

PROMPT_A = [3, 9, 27, 41, 58]
PROMPT_B = [12, 77]
PROMPT_BASE = [5, 15, 25]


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


def merged_reference(base_ref, adapter):
    """Deep-copy the base model and add ``scale * B @ A`` to each target."""
    ref = copy.deepcopy(base_ref)
    state = {key: value.clone() for key, value in ref.state_dict().items()}
    for module_name, (a, b) in adapter.weights.items():
        weight_key = f"{module_name}.weight"
        delta = adapter.scale * (b @ a)
        state[weight_key] = state[weight_key] + delta.to(state[weight_key].dtype)
    ref.load_state_dict(state)
    ref.eval()
    return ref


@unittest.skipUnless(HAS_DEPS, "torch/transformers/safetensors not installed")
class TestEngineLoRA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base_template = make_tiny_model(seed=7)
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.adapter_paths = {}
        for name, seed, alpha in (("a", 11, 8.0), ("b", 22, 4.0)):
            weights = _make_adapter_weights(rank=4, layers=2, seed=seed)
            path = root / name
            _write_peft_adapter(path, weights, rank=4, alpha=alpha)
            cls.adapter_paths[name] = path

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def make_engine(
        self,
        *,
        num_slots: int = 2,
        register=("a", "b"),
        pool_rank=4,
        **config_overrides,
    ):
        base_ref = copy.deepcopy(self.base_template)
        model = copy.deepcopy(self.base_template)
        pool = AdapterPool(
            num_slots, rank=pool_rank, device="cpu", dtype=torch.float32
        )
        options = dict(
            model_name="tiny",
            block_size=4,
            num_gpu_blocks=64,
            max_model_len=128,
            max_num_batched_tokens=256,
            max_num_seqs=8,
            dtype="float32",
            max_loras=num_slots,
        )
        options.update(config_overrides)
        config = EngineConfig(**options)
        runner = ModelRunner(config)
        runner.load(model=model)
        engine = Engine(config, runner=runner, adapter_pool=pool)
        adapters = {}
        for name in register:
            adapter = load_lora_adapter(self.adapter_paths[name], adapter_id=name)
            engine.register_adapter(
                adapter.adapter_id,
                adapter.weights,
                rank=adapter.rank,
                alpha=adapter.alpha,
            )
            adapters[name] = adapter
        return engine, base_ref, pool, adapters

    @staticmethod
    def instrument(engine):
        calls = []
        original_forward = engine.runner.forward

        def forward(batch):
            calls.append(
                [
                    (run.sequence.adapter_slot, run.start, run.num_tokens)
                    for run in batch.runs
                ]
            )
            return original_forward(batch)

        engine.runner.forward = forward
        return calls

    @staticmethod
    def drive(engine, sequences, max_steps=200):
        for _ in range(max_steps):
            if all(seq.status is SequenceStatus.FINISHED for seq in sequences):
                break
            engine.step()
        else:  # pragma: no cover
            raise AssertionError("engine did not finish in time")

    def test_mixed_adapter_batch_matches_merged_reference(self) -> None:
        engine, base_ref, pool, adapters = self.make_engine()
        calls = self.instrument(engine)
        sequences = [
            engine.add_request(
                Request(
                    prompt_ids=list(PROMPT_A),
                    sampling_params=SamplingParams(max_tokens=5),
                    adapter_id="a",
                )
            ),
            engine.add_request(
                Request(
                    prompt_ids=list(PROMPT_B),
                    sampling_params=SamplingParams(max_tokens=5),
                    adapter_id="b",
                )
            ),
            engine.add_request(
                Request(
                    prompt_ids=list(PROMPT_BASE),
                    sampling_params=SamplingParams(max_tokens=5),
                )
            ),
        ]
        slot_a, slot_b = sequences[0].adapter_slot, sequences[1].adapter_slot
        self.assertGreaterEqual(slot_a, 0)
        self.assertGreaterEqual(slot_b, 0)
        self.assertNotEqual(slot_a, slot_b)
        self.assertEqual(sequences[2].adapter_slot, -1)
        self.assertEqual(pool.slots[slot_a].ref_count, 1)
        self.assertEqual(pool.slots[slot_b].ref_count, 1)

        self.drive(engine, sequences)

        # All three requests were prefilled in one mixed-adapter forward.
        self.assertEqual(len(calls[0]), 3)
        self.assertEqual(
            {slot for slot, _, _ in calls[0]}, {slot_a, slot_b, -1}
        )

        ref_a = merged_reference(base_ref, adapters["a"])
        ref_b = merged_reference(base_ref, adapters["b"])
        self.assertEqual(
            sequences[0].generated_ids, hf_greedy(ref_a, PROMPT_A, 5)
        )
        self.assertEqual(
            sequences[1].generated_ids, hf_greedy(ref_b, PROMPT_B, 5)
        )
        self.assertEqual(
            sequences[2].generated_ids, hf_greedy(base_ref, PROMPT_BASE, 5)
        )
        self.assertEqual(engine.block_manager.num_used_blocks, 0)
        for sequence in sequences:
            self.assertEqual(sequence.status, SequenceStatus.FINISHED)
            self.assertEqual(sequence.adapter_slot, -1)
        self.assertEqual(engine._adapter_requests, {})
        self.assertEqual(pool.slots[slot_a].ref_count, 0)
        self.assertEqual(pool.slots[slot_b].ref_count, 0)
        self.assertEqual(pool.status("a"), AdapterState.GPU_RESIDENT)
        self.assertEqual(pool.status("b"), AdapterState.GPU_RESIDENT)
        self.assertEqual(pool.evict_idle(), 2)
        self.assertEqual(pool.status("a"), AdapterState.CPU)
        self.assertEqual(pool.status("b"), AdapterState.CPU)

    def test_chunked_prefill_with_adapter_matches_merged_reference(self) -> None:
        engine, base_ref, pool, adapters = self.make_engine(
            max_num_batched_tokens=4
        )
        calls = self.instrument(engine)
        prompt = [3, 1, 4, 1, 5, 9, 2, 6, 5]
        sequence = engine.add_request(
            Request(
                prompt_ids=list(prompt),
                sampling_params=SamplingParams(max_tokens=4),
                adapter_id="a",
            )
        )
        slot = sequence.adapter_slot
        self.assertGreaterEqual(slot, 0)

        engine.step()  # first prefill chunk only; budget is 4 tokens
        self.assertEqual(pool.slots[slot].ref_count, 1)
        self.assertIsNot(sequence.status, SequenceStatus.FINISHED)
        self.drive(engine, [sequence])

        ref_a = merged_reference(base_ref, adapters["a"])
        self.assertEqual(sequence.generated_ids, hf_greedy(ref_a, prompt, 4))
        self.assertGreaterEqual(len(calls), 3)
        # The adapter stays pinned to the same slot for every chunk and decode.
        self.assertTrue(
            all(
                run_slot == slot
                for call in calls
                for run_slot, _, _ in call
            )
        )
        self.assertEqual(pool.slots[slot].ref_count, 0)
        self.assertEqual(sequence.adapter_slot, -1)
        self.assertEqual(engine._adapter_requests, {})
        self.assertEqual(engine.block_manager.num_used_blocks, 0)

    def test_slot_limit_unknown_adapter_and_reuse_after_release(self) -> None:
        engine, base_ref, pool, adapters = self.make_engine(num_slots=1)
        with self.assertRaises(AdapterNotFoundError):
            engine.add_request(
                Request(
                    prompt_ids=[1],
                    sampling_params=SamplingParams(max_tokens=1),
                    adapter_id="missing",
                )
            )
        self.assertEqual(pool.slots[0].ref_count, 0)

        sequence_a = engine.add_request(
            Request(
                prompt_ids=list(PROMPT_A),
                sampling_params=SamplingParams(max_tokens=5),
                adapter_id="a",
            )
        )
        slot = sequence_a.adapter_slot
        self.assertEqual(pool.slots[slot].ref_count, 1)
        with self.assertRaises(AdapterPoolFullError):
            engine.add_request(
                Request(
                    prompt_ids=list(PROMPT_B),
                    sampling_params=SamplingParams(max_tokens=5),
                    adapter_id="b",
                )
            )
        # The failed admission left the running request's pin untouched.
        self.assertEqual(pool.slots[slot].ref_count, 1)
        self.assertEqual(len(engine.scheduler.waiting), 1)
        self.assertIs(engine.scheduler.waiting[0], sequence_a)
        self.drive(engine, [sequence_a])
        self.assertEqual(
            sequence_a.generated_ids,
            hf_greedy(merged_reference(base_ref, adapters["a"]), PROMPT_A, 5),
        )
        self.assertEqual(pool.slots[slot].ref_count, 0)

        sequence_b = engine.add_request(
            Request(
                prompt_ids=list(PROMPT_B),
                sampling_params=SamplingParams(max_tokens=5),
                adapter_id="b",
            )
        )
        self.drive(engine, [sequence_b])
        self.assertEqual(
            sequence_b.generated_ids,
            hf_greedy(merged_reference(base_ref, adapters["b"]), PROMPT_B, 5),
        )
        self.assertEqual(pool.slots[slot].ref_count, 0)

    def test_zero_max_tokens_and_scheduler_oom_release_adapter_slot(self) -> None:
        engine, _, pool, _ = self.make_engine(
            num_slots=1, register=("a",), num_gpu_blocks=2
        )
        immediate = engine.add_request(
            Request(
                prompt_ids=[1, 2],
                sampling_params=SamplingParams(max_tokens=0),
                adapter_id="a",
            )
        )
        self.assertEqual(immediate.status, SequenceStatus.FINISHED)
        self.assertEqual(immediate.finish_reason, "length")
        self.assertEqual(immediate.adapter_slot, -1)
        self.assertEqual(pool.slots[0].ref_count, 0)
        self.assertEqual(engine._adapter_requests, {})
        self.assertEqual(engine.block_manager.num_used_blocks, 0)

        with self.assertRaises(OutOfMemoryError):
            engine.add_request(
                Request(
                    prompt_ids=[1] * 9,
                    sampling_params=SamplingParams(max_tokens=2),
                    adapter_id="a",
                )
            )
        self.assertEqual(pool.slots[0].ref_count, 0)
        self.assertEqual(engine._adapter_requests, {})
        self.assertEqual(engine.block_manager.num_used_blocks, 0)

        # The engine remains usable after the rejected request.
        sequence = engine.add_request(
            Request(
                prompt_ids=[1, 2, 3],
                sampling_params=SamplingParams(max_tokens=1),
                adapter_id="a",
            )
        )
        self.drive(engine, [sequence])
        self.assertEqual(pool.slots[0].ref_count, 0)

    def test_forward_error_releases_adapter_slot(self) -> None:
        engine, _, pool, _ = self.make_engine(num_slots=1, register=("a",))
        sequence = engine.add_request(
            Request(
                prompt_ids=list(PROMPT_A),
                sampling_params=SamplingParams(max_tokens=3),
                adapter_id="a",
            )
        )
        slot = sequence.adapter_slot
        self.assertEqual(pool.slots[slot].ref_count, 1)

        def failing_forward(batch):
            raise RuntimeError("injected forward failure")

        engine.runner.forward = failing_forward
        with self.assertRaises(RuntimeError):
            engine.step()
        self.assertEqual(pool.slots[slot].ref_count, 0)
        self.assertEqual(engine._adapter_requests, {})
        self.assertEqual(engine.block_manager.num_used_blocks, 0)
        self.assertFalse(engine.scheduler.has_unfinished_requests())
        self.assertEqual(sequence.adapter_slot, -1)

    def test_load_adapter_from_peft_directory(self) -> None:
        engine, base_ref, pool, _ = self.make_engine(
            num_slots=1, register=(), pool_rank=None
        )
        adapter_id = engine.load_adapter(self.adapter_paths["a"], adapter_id="loaded-a")
        self.assertEqual(adapter_id, "loaded-a")
        self.assertEqual(pool.rank, 4)
        self.assertEqual(pool.status("loaded-a"), AdapterState.CPU)
        self.assertIn("model.layers.0.self_attn.q_proj", pool.module_names)

        with self.assertRaises(DuplicateAdapterError):
            engine.load_adapter(self.adapter_paths["a"], adapter_id="loaded-a")

        # ensure_adapter is the idempotent path used by lazy API loading
        self.assertTrue(pool.has_adapter("loaded-a"))
        self.assertFalse(pool.has_adapter("missing-adapter"))
        self.assertEqual(
            engine.ensure_adapter(self.adapter_paths["a"], adapter_id="loaded-a"),
            "loaded-a",
        )
        self.assertIn("model.layers.0.self_attn.q_proj", pool.module_names)

        loaded = load_lora_adapter(self.adapter_paths["a"], adapter_id="loaded-a")
        sequence = engine.add_request(
            Request(
                prompt_ids=list(PROMPT_A),
                sampling_params=SamplingParams(max_tokens=5),
                adapter_id="loaded-a",
            )
        )
        self.drive(engine, [sequence])
        self.assertEqual(
            sequence.generated_ids,
            hf_greedy(merged_reference(base_ref, loaded), PROMPT_A, 5),
        )
        self.assertEqual(pool.slots[0].ref_count, 0)


if __name__ == "__main__":
    unittest.main()
