"""Continuous batching scheduler (M2).

See docs/design.md section 3.3 for the step order. The scheduler owns request
queues and per-step batching metadata; it does not run model forward itself.
"""

from __future__ import annotations

from engine.cache.block_manager import BlockManager
from engine.config import EngineConfig
from engine.types import Request, Sequence


class Scheduler:
    def __init__(self, config: EngineConfig, block_manager: BlockManager) -> None:
        self.config = config
        self.block_manager = block_manager
        # TODO(M2): waiting / running queues, preemption policy, step loop.

    def add_request(self, request: Request) -> Sequence:
        raise NotImplementedError("Scheduler.add_request is planned for M2")

    def schedule(self) -> list[Sequence]:
        """Return sequences to run in the next step within token budget."""
        raise NotImplementedError("Scheduler.schedule is planned for M2")

    def finish(self, sequence: Sequence, reason: str) -> None:
        raise NotImplementedError("Scheduler.finish is planned for M2")
