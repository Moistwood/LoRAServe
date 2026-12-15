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

    # ------------------------------------------------------------------ helpers
    def _eos_token_ids(self) -> set[int]:
        return set(getattr(self.runner, "eos_token_ids", set()) or set())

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

    # ------------------------------------------------------------------ request
    def add_request(self, request: Request) -> Sequence:
        return self.scheduler.add_request(request)

    # --------------------------------------------------------------------- step
    def step(self) -> StepOutput:
        """Run at most one scheduler step and return what finished."""
        if not self.scheduler.has_unfinished_requests():
            return StepOutput()

        try:
            schedule = self.scheduler.schedule()
        except BaseException:
            self.scheduler.abort_all()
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
                    finished.append(sequence)
                elif sequence.num_generated_tokens >= max_new_tokens:
                    self.scheduler.finish(sequence, "length")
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
        self._sampling_generators.pop(sequence.seq_id, None)
        return sequence
