"""Engine thread <-> async server bridge (M4A + M4B).

The engine loop runs in a dedicated thread while FastAPI endpoints are async.
``EngineWorker.submit`` enqueues a generation job and awaits a future resolved
from the engine thread via ``loop.call_soon_threadsafe``; ``EngineWorker.call``
runs arbitrary engine operations (e.g. adapter loading) on the same thread so
the engine is never touched concurrently.

Streaming (M4B): ``submit_stream`` returns a :class:`GenerationStream` whose
``events`` queue receives ``tokens`` / ``done`` / ``error`` dicts. Tokens are
pushed after every scheduler step for the new ``generated_ids`` tail. The queue
is bounded; a consumer that lets it fill is treated as a slow client: the
request is cancelled and the stream receives a ``SlowClientError`` event, never
blocking the engine thread. ``GenerationStream.cancel(reason)`` asks the engine
loop to cancel the sequence at the next step boundary (client disconnect, stop
sequence, or a cancelled request).
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from engine.engine import Engine
from engine.types import Request, SamplingParams, SequenceStatus

logger = logging.getLogger("loraserve.worker")

DEFAULT_STREAM_QUEUE_SIZE = 256


class SlowClientError(RuntimeError):
    """The streaming consumer failed to drain its event queue in time."""


@dataclass
class GenerationResult:
    """Result of one generation request, measured on the engine thread."""

    generated_ids: list[int]
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    queue_ms: float = 0.0
    total_ms: float = 0.0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    cancel_reason: str | None = None


@dataclass
class WorkerSnapshot:
    """Point-in-time engine and since-start counters for /metrics."""

    running: bool = False
    num_running_sequences: int = 0
    num_waiting_sequences: int = 0
    kv_blocks_total: int = 0
    kv_blocks_used: int = 0
    requests_completed: int = 0
    requests_cancelled: int = 0
    requests_failed: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    queue_ms_total: float = 0.0
    prefill_ms_total: float = 0.0
    decode_ms_total: float = 0.0
    total_ms_total: float = 0.0


@dataclass
class _PendingJob:
    request_id: str
    prompt_ids: list[int]
    adapter_id: str | None
    sampling_params: SamplingParams
    future: asyncio.Future | None
    loop: asyncio.AbstractEventLoop
    enqueued_at: float
    tenant_id: str = "default"
    queue_ms: float = 0.0
    stream: bool = False
    events: asyncio.Queue | None = None
    events_closed: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event)
    cancel_reason: str | None = None
    wake: threading.Event | None = None
    sequence: Any = None
    sequence_id: str | None = None
    token_cursor: int = 0
    first_token_at: float | None = None
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    started: bool = False


class GenerationStream:
    """Handle for one streaming generation request."""

    def __init__(self, job: _PendingJob) -> None:
        self._job = job

    @property
    def request_id(self) -> str:
        return self._job.request_id

    @property
    def events(self) -> asyncio.Queue:
        assert self._job.events is not None
        return self._job.events

    @property
    def cancelled(self) -> bool:
        return self._job.cancel_event.is_set()

    def cancel(self, reason: str = "client_disconnect") -> None:
        """Ask the engine thread to cancel this request at the next step."""
        job = self._job
        if job.cancel_event.is_set():
            return
        job.cancel_reason = reason
        job.cancel_event.set()
        if job.wake is not None:
            job.wake.set()


class EngineWorker:
    """Runs a single ``Engine`` on a dedicated thread and bridges it to asyncio."""

    def __init__(
        self,
        engine: Engine,
        *,
        idle_timeout: float = 0.02,
        stream_queue_size: int = DEFAULT_STREAM_QUEUE_SIZE,
    ) -> None:
        self.engine = engine
        self._idle_timeout = idle_timeout
        self._stream_queue_size = stream_queue_size
        self._jobs: queue.Queue[_PendingJob] = queue.Queue()
        self._commands: queue.Queue[
            tuple[Callable[[Engine], Any], asyncio.Future, asyncio.AbstractEventLoop]
        ] = queue.Queue()
        self._pending: dict[str, _PendingJob] = {}
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._stats = WorkerSnapshot()

    # -------------------------------------------------------------- lifecycle
    @property
    def tokenizer(self) -> Any:
        return getattr(self.engine.runner, "tokenizer", None)

    def is_running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def start(self) -> None:
        if self.is_running():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="loraserve-engine", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        self._wake.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=timeout)
        self._fail_all(RuntimeError("engine worker stopped"))

    # -------------------------------------------------------------- public API
    def _new_job(
        self,
        prompt_ids: list[int],
        adapter_id: str | None,
        sampling_params: SamplingParams | None,
        tenant_id: str,
        *,
        stream: bool,
        future: asyncio.Future | None,
        events: asyncio.Queue | None,
    ) -> _PendingJob:
        return _PendingJob(
            request_id=uuid.uuid4().hex,
            prompt_ids=list(prompt_ids),
            adapter_id=adapter_id,
            sampling_params=sampling_params or SamplingParams(),
            future=future,
            loop=asyncio.get_running_loop(),
            enqueued_at=time.perf_counter(),
            tenant_id=tenant_id,
            stream=stream,
            events=events,
            wake=self._wake,
        )

    async def submit(
        self,
        prompt_ids: list[int],
        *,
        adapter_id: str | None = None,
        sampling_params: SamplingParams | None = None,
        tenant_id: str = "default",
    ) -> GenerationResult:
        """Queue a generation job and resolve when the sequence finishes."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        job = self._new_job(
            prompt_ids,
            adapter_id,
            sampling_params,
            tenant_id,
            stream=False,
            future=future,
            events=None,
        )
        self._jobs.put(job)
        self._wake.set()
        return await future

    async def submit_stream(
        self,
        prompt_ids: list[int],
        *,
        adapter_id: str | None = None,
        sampling_params: SamplingParams | None = None,
        tenant_id: str = "default",
    ) -> GenerationStream:
        """Queue a streaming generation job and return its event handle."""
        events: asyncio.Queue = asyncio.Queue(maxsize=self._stream_queue_size)
        job = self._new_job(
            prompt_ids,
            adapter_id,
            sampling_params,
            tenant_id,
            stream=True,
            future=None,
            events=events,
        )
        stream = GenerationStream(job)
        self._jobs.put(job)
        self._wake.set()
        return stream

    async def ensure_adapter(self, adapter_id: str, path: str) -> None:
        """Make sure an adapter from the database is loaded in the engine pool."""
        await self.call(lambda engine: engine.ensure_adapter(path, adapter_id=adapter_id))

    async def call(self, fn: Callable[[Engine], Any]) -> Any:
        """Run ``fn(engine)`` on the engine thread and return its result."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        self._commands.put((fn, future, loop))
        self._wake.set()
        return await future

    async def snapshot(self) -> WorkerSnapshot:
        """Return current engine gauges and since-start counters."""
        if self.is_running():
            return await self.call(self._snapshot_sync)
        return self._snapshot_sync(self.engine)

    # ------------------------------------------------------------- engine loop
    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                did_work = False

                # Commands (e.g. adapter loads) run before queued requests.
                while True:
                    try:
                        fn, future, loop = self._commands.get_nowait()
                    except queue.Empty:
                        break
                    did_work = True
                    try:
                        result = fn(self.engine)
                    except BaseException as exc:  # noqa: BLE001 - forwarded to caller
                        self._set_exception(loop, future, exc)
                    else:
                        self._set_result(loop, future, result)

                # Cancellations requested while a job was queued.
                if self._apply_cancellations():
                    did_work = True

                while True:
                    try:
                        job = self._jobs.get_nowait()
                    except queue.Empty:
                        break
                    did_work = True
                    if job.cancel_event.is_set():
                        self._finish_job(
                            job,
                            sequence=None,
                            finish_reason="cancelled",
                            cancel_reason=job.cancel_reason or "cancelled",
                        )
                        continue
                    self._start_job(job)

                if self._stop.is_set():
                    break

                # Re-check cancellations before running another step.
                if self.engine.has_unfinished_requests:
                    did_work = True
                    self._apply_cancellations()
                if self.engine.has_unfinished_requests:
                    started = time.perf_counter()
                    try:
                        output = self.engine.step()
                    except BaseException as exc:
                        logger.exception("engine step failed")
                        self._fail_all(exc)
                    else:
                        elapsed_ms = (time.perf_counter() - started) * 1000.0
                        self._handle_step(output, elapsed_ms)
                        if self._apply_cancellations():
                            did_work = True

                if not did_work:
                    self._wake.wait(self._idle_timeout)
                    self._wake.clear()
        except BaseException as exc:
            logger.exception("engine worker crashed")
            try:
                self.engine.scheduler.abort_all()
                self.engine._release_all_adapters()
            except Exception:  # pragma: no cover - defensive
                logger.exception("failed to abort engine after crash")
            self._fail_all(exc)
        finally:
            try:
                if self.engine.has_unfinished_requests:
                    self.engine.scheduler.abort_all()
                self.engine._release_all_adapters()
            except Exception:  # pragma: no cover - defensive
                logger.exception("failed to clean up engine on exit")
            self._fail_all(RuntimeError("engine worker stopped"))

    # ------------------------------------------------------------- job control
    def _start_job(self, job: _PendingJob) -> None:
        request = Request(
            prompt_ids=job.prompt_ids,
            tenant_id=job.tenant_id,
            adapter_id=job.adapter_id,
            sampling_params=job.sampling_params,
            request_id=job.request_id,
        )
        try:
            sequence = self.engine.add_request(request)
        except BaseException as exc:  # noqa: BLE001
            logger.info("request %s rejected by engine: %r", job.request_id, exc)
            self._finish_error(job, exc)
            return
        job.sequence = sequence
        job.sequence_id = sequence.seq_id
        job.started = True
        job.queue_ms = (time.perf_counter() - job.enqueued_at) * 1000.0
        if sequence.status is SequenceStatus.FINISHED:
            # Nothing to run (e.g. max_tokens == 0): finish immediately.
            self._finish_job(job, sequence=sequence)
            return
        self._pending[sequence.seq_id] = job

    def _apply_cancellations(self) -> bool:
        """Cancel pending sequences whose stream asked for cancellation."""
        cancelled_any = False
        for seq_id, job in list(self._pending.items()):
            if not job.cancel_event.is_set():
                continue
            cancelled_any = True
            reason = job.cancel_reason or "cancelled"
            try:
                self.engine.cancel(seq_id, reason="cancelled")
            except Exception:  # pragma: no cover - defensive
                logger.exception("failed to cancel sequence %s", seq_id)
            self._pending.pop(seq_id, None)
            self._finish_job(
                job,
                sequence=job.sequence,
                finish_reason="cancelled",
                cancel_reason=reason,
            )
        return cancelled_any

    @staticmethod
    def _new_tokens(job: _PendingJob) -> list[int]:
        sequence = job.sequence
        if sequence is None:
            return []
        new_tokens = sequence.generated_ids[job.token_cursor :]
        job.token_cursor = len(sequence.generated_ids)
        return list(new_tokens)

    def _record_step_timing(self, job: _PendingJob, elapsed_ms: float) -> None:
        if job.first_token_at is None:
            job.prefill_ms += elapsed_ms
        else:
            job.decode_ms += elapsed_ms

    def _handle_step(self, output: Any, elapsed_ms: float) -> None:
        finished = {sequence.seq_id: sequence for sequence in output.finished}
        # First push tokens produced in this step to every live stream.
        for seq_id, job in list(self._pending.items()):
            sequence = job.sequence
            new_tokens = self._new_tokens(job)
            if new_tokens and job.first_token_at is None:
                job.first_token_at = time.perf_counter()
            self._record_step_timing(job, elapsed_ms)
            if new_tokens and job.stream:
                self._emit(job, {"type": "tokens", "token_ids": new_tokens})
            if seq_id in finished:
                # Handled below with an accurate final result.
                continue
            if sequence is not None and sequence.status is SequenceStatus.FINISHED:
                self._pending.pop(seq_id, None)
                self._finish_job(job, sequence=sequence)
        for seq_id, sequence in finished.items():
            job = self._pending.pop(seq_id, None)
            if job is None:
                continue
            # Tokens may have been computed but not yet pushed if finished
            # outside the normal per-step scan above (defensive).
            new_tokens = self._new_tokens(job)
            if new_tokens and job.stream:
                self._emit(job, {"type": "tokens", "token_ids": new_tokens})
            self._finish_job(job, sequence=sequence)

    def _result_for(
        self,
        job: _PendingJob,
        sequence: Any,
        finish_reason: str | None,
        cancel_reason: str | None,
    ) -> GenerationResult:
        if sequence is not None:
            generated_ids = list(sequence.generated_ids)
            prompt_tokens = sequence.num_prompt_tokens
        else:
            generated_ids = []
            prompt_tokens = len(job.prompt_ids)
        reason = finish_reason or (sequence.finish_reason if sequence is not None else None)
        return GenerationResult(
            generated_ids=generated_ids,
            finish_reason=reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=len(generated_ids),
            queue_ms=job.queue_ms,
            total_ms=(time.perf_counter() - job.enqueued_at) * 1000.0,
            prefill_ms=job.prefill_ms,
            decode_ms=job.decode_ms,
            cancel_reason=cancel_reason,
        )

    def _record_stats(self, result: GenerationResult) -> None:
        if result.finish_reason == "cancelled":
            self._stats.requests_cancelled += 1
        else:
            self._stats.requests_completed += 1
        self._stats.prompt_tokens += result.prompt_tokens
        self._stats.completion_tokens += result.completion_tokens
        self._stats.queue_ms_total += result.queue_ms
        self._stats.prefill_ms_total += result.prefill_ms
        self._stats.decode_ms_total += result.decode_ms
        self._stats.total_ms_total += result.total_ms

    def _finish_job(
        self,
        job: _PendingJob,
        *,
        sequence: Any,
        finish_reason: str | None = None,
        cancel_reason: str | None = None,
    ) -> None:
        result = self._result_for(job, sequence, finish_reason, cancel_reason)
        self._record_stats(result)
        if job.stream:
            self._emit(job, {"type": "done", "result": result}, close=True)
        elif job.future is not None:
            self._set_result(job.loop, job.future, result)

    def _finish_error(self, job: _PendingJob, exc: BaseException) -> None:
        self._stats.requests_failed += 1
        if job.stream:
            self._emit(job, {"type": "error", "error": exc}, close=True)
        elif job.future is not None:
            self._set_exception(job.loop, job.future, exc)

    # ----------------------------------------------------------- stream events
    def _emit(self, job: _PendingJob, event: dict[str, Any], *, close: bool = False) -> None:
        """Schedule an event onto the stream queue on the event loop thread."""
        loop = job.loop
        if loop.is_closed():
            return

        def _put() -> None:
            events = job.events
            if events is None or job.events_closed:
                return
            try:
                events.put_nowait(event)
            except asyncio.QueueFull:
                # Slow client: drop buffered events, cancel the sequence and
                # surface a single error event. Never block the engine thread.
                # ``events_closed`` stays False so the final ``done`` event can
                # still arrive for billing once the cancellation lands.
                if not job.cancel_event.is_set():
                    job.cancel_reason = "slow_client"
                    job.cancel_event.set()
                    if job.wake is not None:
                        job.wake.set()
                while not events.empty():
                    try:
                        events.get_nowait()
                    except asyncio.QueueEmpty:  # pragma: no cover
                        break
                events.put_nowait(
                    {
                        "type": "error",
                        "error": SlowClientError(
                            "client is not consuming tokens fast enough"
                        ),
                    }
                )
                return
            if close:
                job.events_closed = True

        try:
            loop.call_soon_threadsafe(_put)
        except RuntimeError:  # pragma: no cover - loop closed concurrently
            pass

    # ------------------------------------------------------- future plumbing
    @staticmethod
    def _set_result(
        loop: asyncio.AbstractEventLoop, future: asyncio.Future, value: Any
    ) -> None:
        def _resolve() -> None:
            if not future.done():
                future.set_result(value)

        if loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(_resolve)
        except RuntimeError:  # pragma: no cover
            pass

    @staticmethod
    def _set_exception(
        loop: asyncio.AbstractEventLoop, future: asyncio.Future, exc: BaseException
    ) -> None:
        def _reject() -> None:
            if not future.done():
                future.set_exception(exc)

        if loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(_reject)
        except RuntimeError:  # pragma: no cover
            pass

    def _fail_all(self, exc: BaseException) -> None:
        """Fail every queued/pending request and command (engine stop / crash)."""
        pending, self._pending = self._pending, {}
        for job in pending.values():
            self._finish_error(job, exc)
        while True:
            try:
                job = self._jobs.get_nowait()
            except queue.Empty:
                break
            self._finish_error(job, exc)
        while True:
            try:
                _, future, loop = self._commands.get_nowait()
            except queue.Empty:
                break
            self._set_exception(loop, future, exc)

    def _snapshot_sync(self, engine: Engine) -> WorkerSnapshot:
        snapshot = WorkerSnapshot(
            running=self.is_running(),
            num_running_sequences=engine.scheduler.num_running,
            num_waiting_sequences=engine.scheduler.num_waiting,
            kv_blocks_total=len(getattr(engine.block_manager, "blocks", []) or []),
            kv_blocks_used=getattr(engine.block_manager, "num_used_blocks", 0),
            requests_completed=self._stats.requests_completed,
            requests_cancelled=self._stats.requests_cancelled,
            requests_failed=self._stats.requests_failed,
            prompt_tokens=self._stats.prompt_tokens,
            completion_tokens=self._stats.completion_tokens,
            queue_ms_total=self._stats.queue_ms_total,
            prefill_ms_total=self._stats.prefill_ms_total,
            decode_ms_total=self._stats.decode_ms_total,
            total_ms_total=self._stats.total_ms_total,
        )
        return snapshot


def build_engine(settings: Any) -> Engine:
    """Construct and load the model runner + engine described by ``settings``."""
    from engine.model.runner import ModelRunner

    config = settings.to_engine_config()
    runner = ModelRunner(config)
    runner.load()
    return Engine(config, runner=runner)
