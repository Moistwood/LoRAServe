"""Model runner (M1).

Responsibilities
----------------
- Load tokenizer / base model / LoRA adapters.
- Allocate the paged KV buffer and write K/V into slots given by block tables.
- Run a forward pass for a flattened batch (tokens, positions, block tables,
  sequence lengths, adapter slots) and return logits for sampled positions.
- Greedy sampling for M1; sampling params handled in M2.

TODO(M1): Torch reference implementation.
"""

from __future__ import annotations

from typing import Any


class ModelRunner:
    def __init__(self, config: Any) -> None:
        self.config = config

    def load(self) -> None:
        raise NotImplementedError("ModelRunner.load is planned for M1")

    def forward(self, batch: Any) -> Any:
        raise NotImplementedError("ModelRunner.forward is planned for M1")
