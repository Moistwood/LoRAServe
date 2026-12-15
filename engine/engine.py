"""Naive single-request engine (M1).

The M1 engine runs one request at a time to completion: a prefill forward, then
one decode forward per generated token. KV memory is managed by the real
``BlockManager`` and stored in the model runner's paged KV buffer; block
allocation grows on demand as the sequence becomes longer.

M2 replaces this loop with the continuous-batching ``Scheduler``. The
``Engine.generate`` API stays as the simple synchronous entry point used by the
correctness tests and quick scripts.
"""

from __future__ import annotations

from typing import Any

from engine.cache.block_manager import BlockManager
from engine.config import EngineConfig
from engine.types import ForwardBatch, Request, Sequence, SequenceRun, SequenceStatus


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

    # ------------------------------------------------------------------ helpers
    def _eos_token_ids(self) -> set[int]:
        return set(getattr(self.runner, "eos_token_ids", set()) or set())

    def _ensure_blocks(self, sequence: Sequence, end_pos: int) -> None:
        """Grow ``sequence.block_table`` so positions ``[0, end_pos)`` fit."""
        needed = self.block_manager.num_blocks_for_tokens(end_pos)
        while len(sequence.block_table) < needed:
            sequence.block_table.append(self.block_manager.allocate())

    def _free_blocks(self, sequence: Sequence) -> None:
        if sequence.block_table:
            self.block_manager.free_blocks(list(sequence.block_table))
            sequence.block_table.clear()

    def _forward(self, sequence: Sequence, start: int, num_tokens: int) -> Any:
        end = start + num_tokens
        self._ensure_blocks(sequence, end)
        batch = ForwardBatch(runs=[SequenceRun(sequence, start, num_tokens)])
        logits = self.runner.forward(batch)[0]
        sequence.num_computed_tokens = end
        return logits

    @staticmethod
    def _append_token(sequence: Sequence, token: int) -> None:
        sequence.token_ids.append(token)
        sequence.generated_ids.append(token)

    def _finish(self, sequence: Sequence, reason: str) -> None:
        self._free_blocks(sequence)
        sequence.finish_reason = reason
        sequence.status = SequenceStatus.FINISHED

    # -------------------------------------------------------------- generation
    def generate(self, request: Request) -> Sequence:
        """Run one request greedily and return the finished ``Sequence``.

        M1 supports greedy decoding (``temperature == 0``) without adapters.
        The sequence's ``generated_ids`` include a generated EOS token, matching
        HuggingFace ``generate`` output, and stop before exceeding either
        ``sampling_params.max_tokens`` or ``config.max_model_len``.
        """
        params = request.sampling_params
        if params.temperature > 0.0:
            raise NotImplementedError("non-greedy sampling is planned for M2")
        if request.adapter_id is not None:
            raise NotImplementedError("LoRA adapters are planned for M3")
        prompt_len = len(request.prompt_ids)
        if prompt_len == 0:
            raise ValueError("prompt_ids must not be empty")
        if prompt_len > self.config.max_model_len:
            raise ValueError(
                f"prompt has {prompt_len} tokens, exceeding max_model_len "
                f"{self.config.max_model_len}"
            )

        sequence = Sequence.from_request(request)
        sequence.status = SequenceStatus.RUNNING
        max_new_tokens = min(
            params.max_tokens, self.config.max_model_len - prompt_len
        )
        eos_token_ids = self._eos_token_ids()

        if max_new_tokens <= 0:
            self._finish(sequence, "length")
            return sequence

        try:
            # Prefill: one forward over the whole prompt in M1.
            logits = self._forward(sequence, 0, prompt_len)
            next_token = int(logits.argmax())
            self._append_token(sequence, next_token)

            while True:
                if next_token in eos_token_ids:
                    self._finish(sequence, "stop")
                    break
                if len(sequence.generated_ids) >= max_new_tokens:
                    self._finish(sequence, "length")
                    break

                # Decode: feed the previously sampled token at its absolute
                # position. Its KV is not in the cache until this forward.
                start = sequence.num_computed_tokens
                logits = self._forward(sequence, start, 1)
                next_token = int(logits.argmax())
                self._append_token(sequence, next_token)
        except BaseException:
            # Never leak KV blocks if a forward fails (e.g. OOM).
            self._free_blocks(sequence)
            sequence.status = SequenceStatus.FINISHED
            sequence.finish_reason = "aborted"
            raise

        return sequence
