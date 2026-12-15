"""Continuous-batching engine (M2).

``Engine`` owns a ``Scheduler`` and a model runner. Each ``step()`` asks the
scheduler which sequence slices to run, executes one batched forward, and
samples a token for every sequence whose existing tokens have all been
computed. Sequences that hit EOS, their token limit or the model context limit
are finished and their KV blocks are released immediately, so new requests can
join running batches on the very next step.

``Engine.generate`` remains the simple synchronous single-request entry point
used by correctness scripts; batching callers add requests with
``add_request`` and drive the loop with ``step``.
"""

from __future__ import annotations

import random
from typing import Any

from engine.cache.adapter_pool import AdapterPool
from engine.cache.block_manager import BlockManager
from engine.config import EngineConfig
from engine.sampling import sample_token
from engine.scheduler.scheduler import Scheduler
from engine.types import (
    ForwardBatch,
    Request,
    Sequence,
    SequenceStatus,
    StepOutput,
)


class Engine:
    def __init__(
        self,
        config: EngineConfig | None = None,
        runner: Any = None,
        block_manager: BlockManager | None = None,
        adapter_pool: AdapterPool | None = None,
        use_triton: bool | None = None,
    ) -> None:
        self.config = config or EngineConfig()
        self.block_manager = block_manager or BlockManager(
            self.config.num_gpu_blocks, self.config.block_size
        )
        if runner is None:
            from engine.model.runner import ModelRunner

            runner = ModelRunner(self.config)
            runner.load()
        self.runner = runner
        self.scheduler = Scheduler(self.config, self.block_manager)
        self._sampling_generators: dict[str, Any] = {}
        self._adapter_requests: dict[str, tuple[str, Sequence]] = {}
        self.adapter_pool = adapter_pool
        self.use_triton = (
            self.config.lora_backend == "triton" if use_triton is None else bool(use_triton)
        )
        if adapter_pool is not None:
            self._attach_adapter_pool()

    # ------------------------------------------------------------------ helpers
    def _eos_token_ids(self) -> set[int]:
        return set(getattr(self.runner, "eos_token_ids", set()) or set())

    # ------------------------------------------------------------------- LoRA
    def _attach_adapter_pool(self) -> None:
        setter = getattr(self.runner, "set_adapter_pool", None)
        if setter is None:
            raise TypeError("runner does not support LoRA adapter pools")
        setter(self.adapter_pool, use_triton=self.use_triton)

    def _ensure_adapter_pool(self) -> AdapterPool:
        if self.adapter_pool is not None:
            return self.adapter_pool
        if not hasattr(self.runner, "set_adapter_pool"):
            raise TypeError("runner does not support LoRA adapter pools")
        device = getattr(self.runner, "device", None) or "cpu"
        dtype = getattr(self.runner, "dtype", None)
        pool = AdapterPool(
            self.config.max_loras, device=device, dtype=dtype
        )
        self.adapter_pool = pool
        try:
            self._attach_adapter_pool()
        except BaseException:
            self.adapter_pool = None
            raise
        return pool

    def register_adapter(
        self,
        adapter_id: str,
        weights: dict[str, tuple[Any, Any]],
        *,
        rank: int,
        alpha: float,
    ) -> None:
        """Register LoRA weights in the pool and wrap any new target modules."""
        pool = self._ensure_adapter_pool()
        model = getattr(self.runner, "model", None)
        if model is not None and hasattr(model, "get_submodule"):
            import torch.nn as nn

            from engine.model.lora import MultiLoRALinear

            for module_name in weights:
                try:
                    module = model.get_submodule(module_name)
                except AttributeError:
                    raise ValueError(f"model has no module {module_name!r}") from None
                if not isinstance(module, (nn.Linear, MultiLoRALinear)):
                    raise TypeError(
                        f"module {module_name!r} must be nn.Linear, got "
                        f"{type(module).__name__}"
                    )
        pool.register(adapter_id, weights, rank=rank, alpha=alpha)
        ensure = getattr(self.runner, "ensure_lora_adapters", None)
        if ensure is not None:
            ensure()

    def load_adapter(self, path: str, *, adapter_id: str | None = None) -> str:
        """Load a PEFT-format adapter directory, register it, and return its id."""
        from engine.model.lora import load_lora_adapter

        dtype = (
            self.adapter_pool.dtype
            if self.adapter_pool is not None
            else getattr(self.runner, "dtype", None)
        )
        adapter = load_lora_adapter(path, adapter_id=adapter_id, dtype=dtype)
        self.register_adapter(
            adapter.adapter_id,
            adapter.weights,
            rank=adapter.rank,
            alpha=adapter.alpha,
        )
        return adapter.adapter_id

    def ensure_adapter(self, path: str, *, adapter_id: str) -> str:
        """Load ``adapter_id`` from ``path`` unless it is already registered.

        Inference servers call this lazily: adapters activated after startup
        (for example by the training worker) are loaded on first request, and
        concurrent requests for the same adapter are serialized on the engine
        thread so only one loads from disk.
        """
        pool = self.adapter_pool
        if pool is not None and pool.has_adapter(adapter_id):
            return adapter_id
        return self.load_adapter(path, adapter_id=adapter_id)

    def _release_sequence_adapter(self, sequence: Sequence) -> None:
        entry = self._adapter_requests.pop(sequence.seq_id, None)
        if entry is None:
            return
        adapter_id, _ = entry
        if self.adapter_pool is not None:
            self.adapter_pool.release(adapter_id)
        sequence.adapter_slot = -1

    def _release_all_adapters(self) -> None:
        entries = list(self._adapter_requests.values())
        self._adapter_requests.clear()
        for adapter_id, sequence in entries:
            if self.adapter_pool is not None:
                self.adapter_pool.release(adapter_id)
            sequence.adapter_slot = -1

    def _sample(self, sequence: Sequence, logits: Any) -> int:
        params = sequence.request.sampling_params
        if params.temperature == 0.0:
            return sample_token(logits, params)
        generator = self._sampling_generators.get(sequence.seq_id)
        if generator is None:
            import torch

            device = getattr(logits, "device", None)
            try:
                generator = torch.Generator(device=device) if device is not None else torch.Generator()
            except (RuntimeError, TypeError):
                generator = torch.Generator()
            seed = params.seed if params.seed is not None else random.getrandbits(63)
            generator.manual_seed(seed)
            self._sampling_generators[sequence.seq_id] = generator
        return sample_token(logits, params, generator=generator)

    @property
    def has_unfinished_requests(self) -> bool:
        return self.scheduler.has_unfinished_requests()

    def cancel(self, sequence: Sequence | str, reason: str = "cancelled") -> bool:
        """Cancel a queued or running sequence at a step boundary.

        The KV blocks and any pinned adapter slot are released immediately,
        exactly like a naturally finished sequence. Returns ``True`` when the
        sequence was active and got cancelled, ``False`` when it is unknown or
        already finished.
        """
        target: Sequence | None = None
        if isinstance(sequence, Sequence):
            target = sequence
        else:
            for candidate in (*self.scheduler.running, *self.scheduler.waiting):
                if candidate.seq_id == sequence:
                    target = candidate
                    break
        if target is None or target.status is SequenceStatus.FINISHED:
            return False
        self.scheduler.finish(target, reason)
        self._release_sequence_adapter(target)
        self._sampling_generators.pop(target.seq_id, None)
        return True

    # ------------------------------------------------------------------ request
    def add_request(self, request: Request) -> Sequence:
        adapter_id = request.adapter_id
        slot = -1
        if adapter_id is not None:
            if self.adapter_pool is None:
                raise ValueError(f"adapter {adapter_id!r} is not registered")
            slot = self.adapter_pool.acquire(adapter_id)
        try:
            sequence = self.scheduler.add_request(request)
        except BaseException:
            if slot >= 0 and self.adapter_pool is not None:
                self.adapter_pool.release(adapter_id)
            raise
        if slot >= 0:
            if sequence.status is SequenceStatus.FINISHED:
                # e.g. max_tokens == 0: nothing will run, release immediately.
                self.adapter_pool.release(adapter_id)
            else:
                sequence.adapter_slot = slot
                self._adapter_requests[sequence.seq_id] = (adapter_id, sequence)
        return sequence

    # --------------------------------------------------------------------- step
    def step(self) -> StepOutput:
        """Run at most one scheduler step and return what finished."""
        if not self.scheduler.has_unfinished_requests():
            return StepOutput()

        try:
            schedule = self.scheduler.schedule()
        except BaseException:
            self.scheduler.abort_all()
            self._release_all_adapters()
            self._sampling_generators.clear()
            raise

        if not schedule.runs:
            return StepOutput(
                num_preempted=schedule.num_preempted,
            )

        try:
            logits_list = self.runner.forward(ForwardBatch(runs=schedule.runs))
            if len(logits_list) != len(schedule.runs):
                raise RuntimeError(
                    "runner returned "
                    f"{len(logits_list)} logits for {len(schedule.runs)} runs"
                )

            eos_token_ids = self._eos_token_ids()
            finished: list[Sequence] = []
            for run, logits in zip(schedule.runs, logits_list):
                sequence = run.sequence
                end = run.start + run.num_tokens
                sequence.num_computed_tokens = end
                if end != len(sequence.token_ids):
                    # Chunked prefill is not complete yet; sample next step.
                    continue

                token = self._sample(sequence, logits)
                sequence.token_ids.append(token)
                sequence.generated_ids.append(token)
                max_new_tokens = min(
                    sequence.request.sampling_params.max_tokens,
                    self.config.max_model_len - sequence.num_prompt_tokens,
                )
                if token in eos_token_ids:
                    self.scheduler.finish(sequence, "stop")
                    self._release_sequence_adapter(sequence)
                    finished.append(sequence)
                elif sequence.num_generated_tokens >= max_new_tokens:
                    self.scheduler.finish(sequence, "length")
                    self._release_sequence_adapter(sequence)
                    finished.append(sequence)

            return StepOutput(
                finished=finished,
                num_scheduled_seqs=len(schedule.runs),
                num_prefill_tokens=schedule.num_prefill_tokens,
                num_decode_tokens=schedule.num_decode_tokens,
                num_preempted=schedule.num_preempted,
            )
        except BaseException:
            self.scheduler.abort_all()
            self._release_all_adapters()
            self._sampling_generators.clear()
            raise

    # -------------------------------------------------------------- generation
    def generate(self, request: Request) -> Sequence:
        """Run one request to completion, driving the scheduler loop.

        Greedy decoding matches HuggingFace ``generate`` output; generated EOS
        tokens are included in ``generated_ids``. Sampling with temperature /
        top-p is supported via ``SamplingParams``.
        """
        sequence = self.add_request(request)
        if sequence.status is SequenceStatus.FINISHED:
            return sequence

        while sequence.status is not SequenceStatus.FINISHED:
            self.step()
        self._release_sequence_adapter(sequence)
        self._sampling_generators.pop(sequence.seq_id, None)
        return sequence
