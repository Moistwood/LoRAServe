"""Token sampling helpers (M2).

Greedy sampling only needs ``argmax`` so it stays free of a hard torch import
and works with lightweight test doubles. Temperature / top-p sampling imports
torch lazily and runs on the logits' device.
"""

from __future__ import annotations

from typing import Any

from engine.types import SamplingParams


def sample_token(
    logits: Any,
    params: SamplingParams,
    generator: Any = None,
) -> int:
    """Pick the next token id from 1-D ``logits`` according to ``params``."""
    if params.temperature == 0.0:
        return int(logits.argmax())

    import torch

    scores = logits.float() / float(params.temperature)
    probs = torch.softmax(scores, dim=-1)

    if params.top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        # Drop tokens after the smallest prefix whose probability exceeds top_p.
        keep = (cumulative - sorted_probs) <= params.top_p
        sorted_probs = sorted_probs.masked_fill(~keep, 0.0)
        total = sorted_probs.sum()
        if not bool(total > 0):
            # Degenerate probability mass: fall back to greedy.
            return int(logits.argmax())
        sorted_probs = sorted_probs / total
        sampled = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
        return int(sorted_indices[sampled].item())

    sampled = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(sampled.item())
