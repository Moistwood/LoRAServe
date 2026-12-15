"""Scheduler / continuous-batching tests with a deterministic fake runner."""

import unittest

from engine.cache.block_manager import BlockManager
from engine.config import EngineConfig
from engine.engine import Engine
from engine.scheduler.scheduler import Scheduler
from engine.types import Request, SamplingParams, SequenceStatus


class TokenLogits:
    def __init__(self, token: int) -> None:
        self.token = token

    def argmax(self) -> int:
        return self.token


class PerSequenceRunner:
    """Emits token ``base + len(generated_ids)`` for each sequence's prompt id."""

    def __init__(self, bases: dict[int, int]) -> None:
        self.bases = bases
        self.eos_token_ids: set[int] = set()
        self.calls: list[list[tuple[int, int, int]]] = []

    def forward(self, batch):
        self.calls.append(
            [
                (run.sequence.request.prompt_ids[0], run.start, run.num_tokens)
                for run in batch.runs
            ]
        )
        outputs = []
        for run in batch.runs:
            sequence = run.sequence
            base = self.bases[sequence.request.prompt_ids[0]]
            outputs.append(TokenLogits(base + len(sequence.generated_ids)))
        return outputs


def make_engine(runner, **overrides) -> Engine:
    options = dict(
        model_name="fake",
        block_size=4,
        num_gpu_blocks=16,
        max_model_len=32,
        max_num_batched_tokens=128,
        max_num_seqs=8,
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
    return Request(
        prompt_ids=list(prompt_ids),
        sampling_params=SamplingParams(max_tokens=max_tokens),
        **kwargs,
    )


def drive(engine: Engine, max_steps: int = 100):
    outputs = []
    for _ in range(max_steps):
        if not engine.has_unfinished_requests:
            break
        outputs.append(engine.step())
    else:  # pragma: no cover
        raise AssertionError("engine did not finish within step limit")
    return outputs


class TestSchedulerAndBatching(unittest.TestCase):
    def test_two_requests_share_prefill_and_decode_batches(self) -> None:
        runner = PerSequenceRunner({1: 100, 5: 200})
        engine = make_engine(runner)
        a = engine.add_request(make_request([1, 2], max_tokens=3))
        b = engine.add_request(make_request([5, 6, 7], max_tokens=3))

        outputs = drive(engine)

        # Step 1 prefills both in one batch; each decoded token needs one more
        # batched forward step.
        self.assertEqual(len(runner.calls), 3)
        self.assertCountEqual(runner.calls[0], [(1, 0, 2), (5, 0, 3)])
        self.assertTrue(all(len(call) == 2 for call in runner.calls))
        self.assertEqual(outputs[0].num_scheduled_seqs, 2)
        self.assertEqual(outputs[0].num_prefill_tokens, 5)
        self.assertEqual(a.generated_ids, [100, 101, 102])
        self.assertEqual(b.generated_ids, [200, 201, 202])
        self.assertEqual(a.finish_reason, "length")
        self.assertEqual(b.finish_reason, "length")
        self.assertEqual(engine.block_manager.num_used_blocks, 0)

    def test_new_request_joins_mid_run_mixed_decode_and_prefill(self) -> None:
        runner = PerSequenceRunner({1: 100, 5: 200})
        engine = make_engine(runner)
        a = engine.add_request(make_request([1, 2], max_tokens=5))

        first = engine.step()
        self.assertEqual(first.num_decode_tokens, 0)
        self.assertEqual(first.num_prefill_tokens, 2)
        self.assertEqual(runner.calls[0], [(1, 0, 2)])

        b = engine.add_request(make_request([5, 6, 7], max_tokens=2))
        second = engine.step()
        self.assertEqual(second.num_scheduled_seqs, 2)
        self.assertEqual(second.num_decode_tokens, 1)
        self.assertEqual(second.num_prefill_tokens, 3)
        # A decodes one token while B prefills three: mixed query lengths.
        self.assertCountEqual(runner.calls[1], [(1, 2, 1), (5, 0, 3)])
        self.assertEqual(b.generated_ids, [200])

        drive(engine)
        self.assertEqual(a.generated_ids, [100, 101, 102, 103, 104])
        self.assertEqual(b.generated_ids, [200, 201])
        self.assertEqual(engine.block_manager.num_used_blocks, 0)

    def test_chunked_prefill_uses_token_budget(self) -> None:
        runner = PerSequenceRunner({1: 100})
        engine = make_engine(runner, max_num_batched_tokens=4)
        sequence = engine.add_request(make_request([1, 2, 3, 4, 5, 6, 7], max_tokens=2))

        out1 = engine.step()
        self.assertEqual(runner.calls[0], [(1, 0, 4)])
        self.assertEqual(out1.num_prefill_tokens, 4)
        self.assertEqual(sequence.generated_ids, [])
        self.assertEqual(sequence.num_computed_tokens, 4)

        out2 = engine.step()
        self.assertEqual(runner.calls[1], [(1, 4, 3)])
        self.assertEqual(out2.num_prefill_tokens, 3)
        self.assertEqual(sequence.generated_ids, [100])

        out3 = engine.step()
        self.assertEqual(runner.calls[2], [(1, 7, 1)])
        self.assertEqual(out3.num_decode_tokens, 1)
        self.assertEqual(sequence.generated_ids, [100, 101])
        self.assertEqual(sequence.finish_reason, "length")
        self.assertEqual(engine.block_manager.num_used_blocks, 0)

    def test_priority_controls_admission_order(self) -> None:
        config = EngineConfig(
            model_name="fake",
            block_size=4,
            num_gpu_blocks=8,
            max_model_len=32,
            max_num_batched_tokens=128,
            max_num_seqs=1,
            dtype="float32",
        )
        scheduler = Scheduler(config, BlockManager(8, 4))
        low = scheduler.add_request(make_request([1, 2, 3, 4], priority=0))
        high = scheduler.add_request(make_request([5, 6, 7], priority=5))

        result = scheduler.schedule()
        self.assertEqual(len(result.runs), 1)
        self.assertIs(result.runs[0].sequence, high)
        self.assertEqual(scheduler.num_waiting, 1)
        self.assertIn(low, scheduler.waiting)

    def test_large_request_is_skipped_so_small_request_can_fit(self) -> None:
        runner = PerSequenceRunner({1: 100, 9: 900})
        engine = make_engine(runner, block_size=4, num_gpu_blocks=6)
        # Hold 5 of 6 blocks so only a 1-block request can be admitted.
        held = engine.block_manager.allocate_blocks(5)
        big = engine.add_request(make_request([9, 9, 9, 9, 9], max_tokens=1))
        small = engine.add_request(make_request([1, 2, 3, 4], max_tokens=2))

        first = engine.step()
        self.assertEqual(runner.calls[0], [(1, 0, 4)])
        self.assertEqual(small.generated_ids, [100])
        self.assertEqual(big.num_computed_tokens, 0)
        self.assertIn(big, engine.scheduler.waiting)
        self.assertFalse(first.finished)

        engine.block_manager.free_blocks(held)
        drive(engine)
        self.assertEqual(big.generated_ids, [900])
        self.assertEqual(small.generated_ids, [100, 101])
        self.assertEqual(engine.block_manager.num_used_blocks, 0)

    def test_preemption_frees_kv_and_requeues_victim(self) -> None:
        runner = PerSequenceRunner({1: 100, 5: 200})
        engine = make_engine(runner, block_size=2, num_gpu_blocks=4, max_model_len=12)
        high = engine.add_request(make_request([1, 2, 3], max_tokens=3, priority=5))
        low = engine.add_request(make_request([5, 6, 7], max_tokens=6, priority=1))

        outputs = drive(engine, max_steps=50)

        preempted = sum(output.num_preempted for output in outputs)
        self.assertEqual(preempted, 1)
        self.assertEqual(high.generated_ids, [100, 101, 102])
        self.assertEqual(low.generated_ids, [200, 201, 202, 203, 204, 205])
        self.assertEqual(high.status, SequenceStatus.FINISHED)
        self.assertEqual(low.status, SequenceStatus.FINISHED)
        self.assertEqual(engine.block_manager.num_used_blocks, 0)
        # The low-priority victim was re-prefilled from token 0 including both
        # already generated tokens (3 prompt tokens + 2 generated tokens).
        low_prefills = [
            call for batch in runner.calls for call in batch
            if call[0] == 5 and call[1] == 0 and call[2] >= 3
        ]
        self.assertEqual(len(low_prefills), 2)
        self.assertIn((5, 0, 5), low_prefills)


if __name__ == "__main__":
    unittest.main()
