"""EngineWorker streaming/cancellation tests against the real Engine."""

import asyncio
import time
import unittest

from engine.cache.block_manager import BlockManager
from engine.config import EngineConfig
from engine.engine import Engine
from engine.server.worker import EngineWorker, SlowClientError
from engine.types import Request, SamplingParams


class TokenLogits:
    def __init__(self, token: int) -> None:
        self.token = token

    def argmax(self) -> int:
        return self.token


class CountingRunner:
    """Emits token ``100 + len(generated_ids)`` for every sequence."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.eos_token_ids: set[int] = set()

    def forward(self, batch):
        if self.delay_s:
            time.sleep(self.delay_s)
        return [
            TokenLogits(100 + len(run.sequence.generated_ids)) for run in batch.runs
        ]


def make_engine(
    runner: CountingRunner, max_model_len: int = 32, num_gpu_blocks: int = 16
) -> Engine:
    config = EngineConfig(
        model_name="fake",
        block_size=4,
        num_gpu_blocks=num_gpu_blocks,
        max_model_len=max_model_len,
        max_num_batched_tokens=128,
        max_num_seqs=8,
        dtype="float32",
    )
    return Engine(
        config,
        runner=runner,
        block_manager=BlockManager(config.num_gpu_blocks, config.block_size),
    )


def make_request(prompt_ids, max_tokens: int = 8) -> Request:
    return Request(
        prompt_ids=list(prompt_ids),
        sampling_params=SamplingParams(max_tokens=max_tokens),
    )


class TestEngineWorker(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.worker = EngineWorker(make_engine(CountingRunner()), idle_timeout=0.005)
        self.worker.start()

    async def asyncTearDown(self) -> None:
        self.worker.stop()

    async def test_submit_returns_result_and_updates_snapshot(self) -> None:
        result = await self.worker.submit(
            [1, 2, 3], sampling_params=SamplingParams(max_tokens=4)
        )
        self.assertEqual(result.generated_ids, [100, 101, 102, 103])
        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(result.prompt_tokens, 3)
        self.assertEqual(result.completion_tokens, 4)
        self.assertGreater(result.total_ms, 0.0)

        snapshot = await self.worker.snapshot()
        self.assertTrue(snapshot.running)
        self.assertEqual(snapshot.requests_completed, 1)
        self.assertEqual(snapshot.requests_cancelled, 0)
        self.assertEqual(snapshot.prompt_tokens, 3)
        self.assertEqual(snapshot.completion_tokens, 4)
        self.assertEqual(snapshot.kv_blocks_used, 0)

    async def test_stream_emits_tokens_then_done(self) -> None:
        stream = await self.worker.submit_stream(
            [7], sampling_params=SamplingParams(max_tokens=3)
        )
        events = []
        while True:
            event = await asyncio.wait_for(stream.events.get(), timeout=2.0)
            events.append(event)
            if event["type"] == "done":
                break
        tokens = [
            token
            for event in events
            if event["type"] == "tokens"
            for token in event["token_ids"]
        ]
        self.assertEqual(tokens, [100, 101, 102])
        self.assertEqual(events[-1]["result"].finish_reason, "length")

    async def test_stream_cancel_finishes_as_cancelled(self) -> None:
        worker = EngineWorker(
            make_engine(CountingRunner(delay_s=0.003)),
            idle_timeout=0.005,
            stream_queue_size=256,
        )
        worker.start()
        try:
            stream = await worker.submit_stream(
                [1, 2], sampling_params=SamplingParams(max_tokens=200)
            )
            first = await asyncio.wait_for(stream.events.get(), timeout=2.0)
            self.assertEqual(first["type"], "tokens")
            stream.cancel("client_disconnect")
            done = None
            while True:
                event = await asyncio.wait_for(stream.events.get(), timeout=2.0)
                if event["type"] == "done":
                    done = event["result"]
                    break
            self.assertIsNotNone(done)
            self.assertEqual(done.finish_reason, "cancelled")
            self.assertEqual(done.cancel_reason, "client_disconnect")
            self.assertLess(done.completion_tokens, 200)

            snapshot = await worker.snapshot()
            self.assertEqual(snapshot.requests_cancelled, 1)
            self.assertEqual(snapshot.kv_blocks_used, 0)
        finally:
            worker.stop()

    async def test_slow_client_gets_error_and_sequence_is_cancelled(self) -> None:
        # The context must be long enough that the sequence cannot finish on
        # its own before the slow-client cancellation lands (Windows sleep
        # granularity can make each engine step much slower than delay_s).
        worker = EngineWorker(
            make_engine(
                CountingRunner(delay_s=0.002),
                max_model_len=256,
                num_gpu_blocks=128,
            ),
            idle_timeout=0.005,
            stream_queue_size=1,
        )
        worker.start()
        try:
            stream = await worker.submit_stream(
                [9], sampling_params=SamplingParams(max_tokens=200)
            )
            # Let the bounded queue overflow: consume much more slowly than
            # the engine produces (a 50ms cadence cannot keep a size-1 queue
            # from filling even with Windows' coarse sleep granularity).
            event = None
            for _ in range(100):
                await asyncio.sleep(0.05)
                try:
                    candidate = stream.events.get_nowait()
                except asyncio.QueueEmpty:
                    continue
                if candidate["type"] == "error":
                    event = candidate
                    break
            self.assertIsNotNone(event)
            self.assertEqual(event["type"], "error")
            self.assertIsInstance(event["error"], SlowClientError)

            snapshot = await worker.snapshot()
            for _ in range(100):
                if snapshot.requests_cancelled == 1:
                    break
                await asyncio.sleep(0.01)
                snapshot = await worker.snapshot()
            self.assertEqual(snapshot.requests_cancelled, 1)
            self.assertEqual(snapshot.kv_blocks_used, 0)
        finally:
            worker.stop()


class TestEngineCancel(unittest.TestCase):
    def test_cancel_running_sequence_releases_resources(self) -> None:
        engine = make_engine(CountingRunner())
        sequence = engine.add_request(make_request([1, 2, 3], max_tokens=20))
        engine.step()  # prefill
        self.assertTrue(engine.has_unfinished_requests)

        self.assertTrue(engine.cancel(sequence.seq_id))
        self.assertFalse(engine.has_unfinished_requests)
        self.assertEqual(engine.block_manager.num_used_blocks, 0)

        # Cancelling again (now finished) or an unknown id is a no-op.
        self.assertFalse(engine.cancel(sequence.seq_id))
        self.assertFalse(engine.cancel("does-not-exist"))


if __name__ == "__main__":
    unittest.main()
