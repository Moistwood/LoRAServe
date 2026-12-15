"""Engine thread <-> async server bridge (M4A).

The engine loop runs in a dedicated thread while FastAPI endpoints are async.
``EngineWorker.submit`` enqueues a generation job and awaits a future resolved
from the engine thread via ``loop.call_soon_threadsafe``; ``EngineWorker.call``
runs arbitrary engine operations (e.g. adapter loading) on the same thread so
the engine is never touched concurrently.

Streaming/cancellation are layered on top in M4B.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from engine.engine import Engine
from engine.types import Request, SamplingParams, SequenceStatus

logger = logging.getLogger("loraserve.worker")


@dataclass
class GenerationResult:
    """Result of one generation request, measured on the engine thread."""

    generated_ids: list[int]
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    queue_ms: float = 0.0
    total_ms: float = 0.0


@dataclass
class _PendingJob:
    request_id: str
    prompt_ids: list[int]
    adapter_id: str | None
    sampling_params: SamplingParams
    future: asyncio.Future
    loop: asyncio.AbstractEventLoop
    enqueued_at: float
    tenant_id: str = "default"
    queue_ms: float = 0.0


class EngineWorker:
    """Runs a single ``Engine`` on a dedicated thread and bridges it to asyncio."""

    def __init__(self, engine: Engine, *, idle_timeout: float = 0.02) -> None:
        self.engine = engine
        self._idle_timeout = idle_timeout
        self._jobs: queue.Queue[_PendingJob] = queue.Queue()
        self._commands: queue.Queue[tuple[Callable[[Engine], Any], asyncio.Future, asyncio.AbstractEventLoop]] = queue.Queue()
        self._pending: dict[str, _PendingJob] = {}
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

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
        job = _PendingJob(
            request_id=uuid.uuid4().hex,
            prompt_ids=list(prompt_ids),
            adapter_id=adapter_id,
            sampling_params=sampling_params or SamplingParams(),
            future=future,
            loop=loop,
            enqueued_at=time.perf_counter(),
            tenant_id=tenant_id,
        )
        self._jobs.put(job)
        self._wake.set()
        return await future

    async def call(self, fn: Callable[[Engine], Any]) -> Any:
        """Run ``fn(engine)`` on the engine thread and return its result."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        self._commands.put((fn, future, loop))
        self._wake.set()
        return await future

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

                while True:
                    try:
                        job = self._jobs.get_nowait()
                    except queue.Empty:
                        break
                    did_work = True
                    self._start_job(job)

                if self._stop.is_set():
                    break

                if self.engine.has_unfinished_requests:
                    did_work = True
                    try:
                        output = self.engine.step()
                    except BaseException as exc:
                        logger.exception("engine step failed")
                        self._fail_all(exc)
                    else:
                        self._handle_step(output)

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
            self._fail_all(RuntimeError("engine worker stopped"))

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
            self._resolve_exception(job, exc)
            return
        job.queue_ms = (time.perf_counter() - job.enqueued_at) * 1000.0
        if sequence.status is SequenceStatus.FINISHED:
            # Nothing to run (e.g. max_tokens == 0): finish immediately.
            self._resolve_sequence(job, sequence)
            return
        self._pending[sequence.seq_id] = job

    def _handle_step(self, output: Any) -> None:
        for sequence in output.finished:
            job = self._pending.pop(sequence.seq_id, None)
            if job is not None:
                self._resolve_sequence(job, sequence)

    def _resolve_sequence(self, job: _PendingJob, sequence: Any) -> None:
        result = GenerationResult(
            generated_ids=list(sequence.generated_ids),
            finish_reason=sequence.finish_reason,
            prompt_tokens=sequence.num_prompt_tokens,
            completion_tokens=sequence.num_generated_tokens,
            queue_ms=job.queue_ms,
            total_ms=(time.perf_counter() - job.enqueued_at) * 1000.0,
        )
        self._set_result(job.loop, job.future, result)

    # ------------------------------------------------------- future plumbing
    @staticmethod
    def _set_result(loop: asyncio.AbstractEventLoop, future: asyncio.Future, value: Any) -> None:
        def _resolve() -> None:
            if not future.done():
                future.set_result(value)

        if loop.is_closed():
            return
        loop.call_soon_threadsafe(_resolve)

    @staticmethod
    def _set_exception(
        loop: asyncio.AbstractEventLoop, future: asyncio.Future, exc: BaseException
    ) -> None:
        def _reject() -> None:
            if not future.done():
                future.set_exception(exc)

        if loop.is_closed():
            return
        loop.call_soon_threadsafe(_reject)

    def _resolve_exception(self, job: _PendingJob, exc: BaseException) -> None:
        self._set_exception(job.loop, job.future, exc)

    def _fail_all(self, exc: BaseException) -> None:
        """Fail every queued/pending request and command (engine stop / crash)."""
        pending, self._pending = self._pending, {}
        for job in pending.values():
            self._resolve_exception(job, exc)
        while True:
            try:
                job = self._jobs.get_nowait()
            except queue.Empty:
                break
            self._resolve_exception(job, exc)
        while True:
            try:
                _, future, loop = self._commands.get_nowait()
            except queue.Empty:
                break
            self._set_exception(loop, future, exc)


def build_engine(settings: Any) -> Engine:
    """Construct and load the model runner + engine described by ``settings``."""
    from engine.model.runner import ModelRunner

    config = settings.to_engine_config()
    runner = ModelRunner(config)
    runner.load()
    return Engine(config, runner=runner)
