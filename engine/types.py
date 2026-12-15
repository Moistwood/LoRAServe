"""Core request / sequence types shared across engine components."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum


class SequenceStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"
    FINISHED = "finished"


@dataclass
class SamplingParams:
    """Sampling configuration (greedy by default)."""

    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 64
    # Optional per-request RNG seed for reproducible non-greedy sampling.
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.seed is not None and not isinstance(self.seed, int):
            raise ValueError("seed must be an int or None")


@dataclass
class Request:
    """An incoming generation request.

    ``adapter_id`` is None for the base model, otherwise the name of a LoRA
    adapter registered in the adapter pool.
    """

    prompt_ids: list[int]
    tenant_id: str = "default"
    adapter_id: str | None = None
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    arrival_time: float = field(default_factory=time.monotonic)
    # Absolute monotonic deadline (seconds), None means no deadline.
    deadline: float | None = None
    # Larger value means more important; used by the scheduler.
    priority: int = 0


@dataclass
class Sequence:
    """Mutable decoding state of a request."""

    request: Request
    seq_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    token_ids: list[int] = field(default_factory=list)
    block_table: list[int] = field(default_factory=list)
    num_computed_tokens: int = 0
    status: SequenceStatus = SequenceStatus.WAITING
    generated_ids: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    # Adapter pool slot pinned for this sequence (-1 for base-model requests).
    adapter_slot: int = -1

    @classmethod
    def from_request(cls, request: Request) -> "Sequence":
        return cls(request=request, token_ids=list(request.prompt_ids))

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.request.prompt_ids)

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def num_generated_tokens(self) -> int:
        return len(self.generated_ids)


@dataclass
class SequenceRun:
    """The slice of a sequence to process in one forward step."""

    sequence: Sequence
    start: int
    num_tokens: int


@dataclass
class ForwardBatch:
    """All runs to execute in one engine step."""

    runs: list[SequenceRun]


@dataclass
class StepOutput:
    """Result summary of one ``Engine.step()`` call."""

    finished: list[Sequence] = field(default_factory=list)
    num_scheduled_seqs: int = 0
    num_prefill_tokens: int = 0
    num_decode_tokens: int = 0
    num_preempted: int = 0
