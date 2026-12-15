"""Continuous batching scheduler with chunked prefill (M2).

The scheduler owns the waiting / running queues, allocates KV blocks through
the shared :class:`BlockManager`, decides which sequence slices run in the next
forward step, and preempts low-priority running sequences when KV memory is
insufficient. It never runs model forward itself.

Scheduling order for one step (see docs/design.md 3.3):

1. Decode runs for running sequences in priority order, one token each. If a
   decode cannot grow its block table, low-priority not-yet-scheduled running
   sequences are preempted (KV freed, moved back to waiting) until it fits.
2. Remaining running sequences that are still in a chunked prefill continue
   with whatever token budget is left.
3. Waiting sequences are admitted in priority order when their KV blocks can
   be reserved in full (blocks for all existing token ids), and get a prefill
   slice bounded by the remaining token budget. A prefill slice that is cut by
   the budget simply stays in running and continues next step.

Block reservation for the whole prefill keeps chunked prefills deadlock-free
and means only decode growth can need preemption.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from engine.cache.block_manager import BlockManager, OutOfMemoryError
from engine.config import EngineConfig
from engine.types import Request, Sequence, SequenceRun, SequenceStatus


@dataclass
class ScheduleResult:
    """Runs selected for the next forward step plus scheduling counters."""

    runs: list[SequenceRun] = field(default_factory=list)
    num_prefill_tokens: int = 0
    num_decode_tokens: int = 0
    num_preempted: int = 0


class Scheduler:
    def __init__(self, config: EngineConfig, block_manager: BlockManager) -> None:
        self.config = config
        self.block_manager = block_manager
        self.waiting: list[Sequence] = []
        self.running: list[Sequence] = []
        self._preempted_this_step: set[str] = set()
        self._num_preempted_this_step = 0

    # ------------------------------------------------------------------ queue
    @staticmethod
    def _priority_key(sequence: Sequence) -> tuple[int, float, str]:
        # Higher priority first, then earlier arrival.
        return (
            -sequence.request.priority,
            sequence.request.arrival_time,
            sequence.seq_id,
        )

    @staticmethod
    def _victim_key(sequence: Sequence) -> tuple[int, int, float, str]:
        # Lowest priority, fewest generated tokens, then earliest arrival.
        return (
            sequence.request.priority,
            sequence.num_generated_tokens,
            sequence.request.arrival_time,
            sequence.seq_id,
        )

    @staticmethod
    def _contains(queue: list[Sequence], sequence: Sequence) -> bool:
        return any(item is sequence for item in queue)

    @staticmethod
    def _remove_identity(queue: list[Sequence], sequence: Sequence) -> bool:
        for index, item in enumerate(queue):
            if item is sequence:
                del queue[index]
                return True
        return False

    @staticmethod
    def _is_decode_phase(sequence: Sequence) -> bool:
        """True when exactly one generated token is waiting for its KV."""
        return (
            sequence.num_generated_tokens > 0
            and sequence.num_computed_tokens == len(sequence.token_ids) - 1
        )

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting or self.running)

    @property
    def num_waiting(self) -> int:
        return len(self.waiting)

    @property
    def num_running(self) -> int:
        return len(self.running)

    # ---------------------------------------------------------------- request
    def add_request(self, request: Request) -> Sequence:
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
        required_blocks = self.block_manager.num_blocks_for_tokens(prompt_len)
        if required_blocks > self.block_manager.num_blocks:
            raise OutOfMemoryError(
                f"prompt needs {required_blocks} KV blocks, but only "
                f"{self.block_manager.num_blocks} exist"
            )

        sequence = Sequence.from_request(request)
        max_new_tokens = min(
            request.sampling_params.max_tokens,
            self.config.max_model_len - prompt_len,
        )
        if max_new_tokens <= 0:
            sequence.finish_reason = "length"
            sequence.status = SequenceStatus.FINISHED
            return sequence

        sequence.status = SequenceStatus.WAITING
        self.waiting.append(sequence)
        return sequence

    # --------------------------------------------------------------- blocking
    def _blocks_for(self, num_tokens: int) -> int:
        return self.block_manager.num_blocks_for_tokens(num_tokens)

    def _allocate_to(self, sequence: Sequence, total_blocks: int) -> None:
        while len(sequence.block_table) < total_blocks:
            sequence.block_table.append(self.block_manager.allocate())

    def _free_blocks(self, sequence: Sequence) -> None:
        if sequence.block_table:
            self.block_manager.free_blocks(list(sequence.block_table))
            sequence.block_table.clear()

    # -------------------------------------------------------------- preemption
    def _preempt(self, sequence: Sequence) -> None:
        """Release a running sequence's KV and move it back to waiting."""
        self._remove_identity(self.running, sequence)
        self._free_blocks(sequence)
        sequence.num_computed_tokens = 0
        sequence.status = SequenceStatus.PREEMPTED
        if not self._contains(self.waiting, sequence):
            self.waiting.append(sequence)
        self._preempted_this_step.add(sequence.seq_id)
        self._num_preempted_this_step += 1

    def finish(self, sequence: Sequence, reason: str) -> None:
        """Mark a sequence finished and release its KV blocks."""
        self._remove_identity(self.running, sequence)
        self._remove_identity(self.waiting, sequence)
        self._free_blocks(sequence)
        sequence.finish_reason = reason
        sequence.status = SequenceStatus.FINISHED

    def abort_all(self) -> None:
        """Fail every queued/running sequence (used when a step raises)."""
        active = list(self.running) + list(self.waiting)
        for sequence in active:
            self._free_blocks(sequence)
            sequence.finish_reason = "aborted"
            sequence.status = SequenceStatus.FINISHED
        self.running.clear()
        self.waiting.clear()

    # ---------------------------------------------------------------- schedule
    def schedule(self) -> ScheduleResult:
        result = ScheduleResult()
        self._preempted_this_step = set()
        self._num_preempted_this_step = 0
        budget = self.config.max_num_batched_tokens
        max_seqs = self.config.max_num_seqs
        used_tokens = 0

        order = sorted(self.running, key=self._priority_key)

        # Phase 1: decode runs (one token per running decode sequence).
        for index, sequence in enumerate(order):
            if not self._contains(self.running, sequence):
                continue
            if not self._is_decode_phase(sequence):
                continue
            if used_tokens >= budget:
                break

            end = sequence.num_computed_tokens + 1
            needed = self._blocks_for(end)
            while needed - len(sequence.block_table) > self.block_manager.num_free_blocks:
                # Only consider sequences at this position or lower priority:
                # higher-priority sequences were already scheduled this step.
                victims = [
                    candidate
                    for candidate in order[index:]
                    if self._contains(self.running, candidate)
                ]
                if not victims:
                    break
                victim = min(victims, key=self._victim_key)
                self._preempt(victim)
                if victim is sequence:
                    break

            if not self._contains(self.running, sequence):
                continue
            needed = self._blocks_for(end)
            if needed > self.block_manager.num_blocks:
                raise OutOfMemoryError(
                    f"sequence {sequence.seq_id} needs {needed} KV blocks for "
                    f"{end} tokens, but only {self.block_manager.num_blocks} exist"
                )
            self._allocate_to(sequence, needed)
            result.runs.append(
                SequenceRun(sequence, sequence.num_computed_tokens, 1)
            )
            used_tokens += 1
            result.num_decode_tokens += 1

        # Phase 2: running sequences that are still in a chunked prefill.
        for sequence in order:
            if not self._contains(self.running, sequence):
                continue
            if self._is_decode_phase(sequence):
                continue
            remaining = len(sequence.token_ids) - sequence.num_computed_tokens
            if remaining <= 0:
                continue
            if used_tokens >= budget:
                break
            chunk = min(remaining, budget - used_tokens)
            end = sequence.num_computed_tokens + chunk
            if len(sequence.block_table) < self._blocks_for(end):
                # Should be covered by admission-time reservation.
                continue
            result.runs.append(SequenceRun(sequence, sequence.num_computed_tokens, chunk))
            used_tokens += chunk
            result.num_prefill_tokens += chunk

        # Phase 3: admit waiting sequences in priority order.
        for sequence in sorted(self.waiting, key=self._priority_key):
            if used_tokens >= budget or len(self.running) >= max_seqs:
                break
            if not self._contains(self.waiting, sequence):
                continue
            if sequence.seq_id in self._preempted_this_step:
                continue
            if sequence.num_computed_tokens != 0:
                # Waiting sequences always start from an empty KV cache.
                raise RuntimeError("waiting sequence has computed KV tokens")
            remaining = len(sequence.token_ids)
            if remaining <= 0:
                continue
            full_blocks = self._blocks_for(remaining)
            if full_blocks > self.block_manager.num_blocks:
                raise OutOfMemoryError(
                    f"sequence {sequence.seq_id} needs {full_blocks} KV blocks, "
                    f"but only {self.block_manager.num_blocks} exist"
                )
            if full_blocks - len(sequence.block_table) > self.block_manager.num_free_blocks:
                # Not enough free KV blocks; a later (smaller) request may fit.
                continue

            self._remove_identity(self.waiting, sequence)
            self._allocate_to(sequence, full_blocks)
            sequence.status = SequenceStatus.RUNNING
            self.running.append(sequence)

            chunk = min(remaining, budget - used_tokens)
            result.runs.append(SequenceRun(sequence, 0, chunk))
            used_tokens += chunk
            result.num_prefill_tokens += chunk

        result.num_preempted = self._num_preempted_this_step
        return result
