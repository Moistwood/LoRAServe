"""Model runner (M1).

Responsibilities
----------------
- Load tokenizer / base model.
- Allocate the paged KV buffer and write K/V into slots given by block tables.
- Run a forward pass for one or more sequence runs (M1 runs them one by one)
  and return the logits of the last token of each run.
- Greedy sampling for M1; sampling params are handled by the caller.

The attention math is HuggingFace's own (eager/SDPA) implementation: the runner
passes ``PagedKVCache`` to the model, which gathers the full prefix from the
paged buffer. M3 replaces this hot path with the Triton kernels.
"""

from __future__ import annotations

from typing import Any

import torch

from engine.cache.paged_kv_cache import PagedKVCache
from engine.config import EngineConfig
from engine.types import ForwardBatch, Sequence, SequenceRun

__all__ = ["ForwardBatch", "ModelRunner", "SequenceRun", "build_causal_mask"]


def build_causal_mask(
    q_len: int,
    kv_len: int,
    q_offset: int,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Build an additive causal attention mask ``[1, 1, q_len, kv_len]``.

    Query token ``i`` sits at absolute position ``q_offset + i`` and may attend
    to key positions ``0 .. q_offset + i``. The current M1 path intentionally
    materializes a mask instead of letting SDPA's ``is_causal`` flag handle it,
    because a decode step has ``q_len == 1 < kv_len`` and SDPA's upper-left
    causal mask would incorrectly hide all but the first key. The same helper
    supports chunked prefill (``q_offset > 0``) in later milestones.
    """
    if q_len <= 0 or kv_len <= 0:
        raise ValueError("q_len and kv_len must be positive")
    if q_offset < 0 or q_offset + q_len > kv_len:
        raise ValueError(
            f"invalid mask geometry: q_len={q_len}, kv_len={kv_len}, q_offset={q_offset}"
        )
    q_positions = torch.arange(q_offset, q_offset + q_len, device=device)[:, None]
    k_positions = torch.arange(kv_len, device=device)[None, :]
    zeros = torch.zeros((), dtype=dtype, device=device)
    min_value = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
    mask = torch.where(k_positions <= q_positions, zeros, min_value)
    return mask.view(1, 1, q_len, kv_len)


def _resolve_dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unknown torch dtype: {name!r}")
    return dtype


class ModelRunner:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.model: Any = None
        self.tokenizer: Any = None
        self.device: torch.device | None = None
        self.dtype: torch.dtype | None = None
        self.kv_buffer: torch.Tensor | None = None
        self.num_layers = 0
        self.num_kv_heads = 0
        self.head_dim = 0
        self.layer_types: list[str] = []
        self.eos_token_ids: set[int] = set()
        self.block_size = config.block_size

    # ------------------------------------------------------------------ loading
    def load(
        self,
        model: Any = None,
        tokenizer: Any = None,
        device: str | None = None,
    ) -> None:
        """Load the base model and allocate the paged KV buffer.

        ``model`` / ``tokenizer`` can be injected for tests or for embedding an
        already loaded model; when omitted they are loaded from
        ``config.model_name``. If ``device`` is omitted, an injected model keeps
        its current device and a freshly loaded model goes to CUDA when
        available.
        """
        injected = model is not None
        if model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model_dtype = _resolve_dtype(self.config.dtype)
            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                dtype=model_dtype,
                low_cpu_mem_usage=True,
            )

        if device is None:
            if injected:
                # Injected models keep their current device (e.g. CPU in tests).
                first_param = next(model.parameters(), None)
                device = str(first_param.device) if first_param is not None else "cpu"
            else:
                device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        model.to(self.device)
        model.eval()

        model_config = model.config
        self.model = model
        self.tokenizer = tokenizer
        self.dtype = next(model.parameters()).dtype
        self.num_layers = int(model_config.num_hidden_layers)
        self.num_attention_heads = int(model_config.num_attention_heads)
        self.num_kv_heads = int(
            getattr(model_config, "num_key_value_heads", None)
            or model_config.num_attention_heads
        )
        self.head_dim = int(
            getattr(model_config, "head_dim", None)
            or model_config.hidden_size // model_config.num_attention_heads
        )
        self.layer_types = list(
            getattr(model_config, "layer_types", ["full_attention"] * self.num_layers)
        )
        if len(self.layer_types) != self.num_layers:
            raise ValueError("model config layer_types length does not match num_hidden_layers")

        num_slots = self.config.num_gpu_blocks * self.block_size
        self.kv_buffer = torch.zeros(
            (
                self.num_layers,
                2,
                num_slots,
                self.num_kv_heads,
                self.head_dim,
            ),
            dtype=self.dtype,
            device=self.device,
        )

        eos = None
        generation_config = getattr(model, "generation_config", None)
        if generation_config is not None:
            eos = getattr(generation_config, "eos_token_id", None)
        if eos is None:
            eos = getattr(model_config, "eos_token_id", None)
        if isinstance(eos, int):
            self.eos_token_ids = {eos}
        elif eos is not None:
            self.eos_token_ids = {int(token) for token in eos}
        else:
            self.eos_token_ids = set()

    # ------------------------------------------------------------------ forward
    def _attention_mask_for(
        self, q_len: int, kv_len: int, q_offset: int
    ) -> dict[str, torch.Tensor]:
        assert self.dtype is not None
        mask = build_causal_mask(q_len, kv_len, q_offset, self.dtype, self.device)
        # Qwen2Model indexes the mask dict by each layer's attention type. The
        # M1 reference path applies the same full causal mask to every type.
        return {layer_type: mask for layer_type in set(self.layer_types)}

    def forward(self, batch: ForwardBatch) -> list[torch.Tensor]:
        """Run one forward step and return last-token logits per run.

        Each returned tensor is a 1-D float32 tensor of shape ``[vocab_size]``.
        The caller must have allocated enough blocks in each sequence's
        ``block_table`` to cover ``start + num_tokens`` tokens.
        """
        if self.model is None or self.kv_buffer is None or self.device is None:
            raise RuntimeError("ModelRunner.load() must be called before forward()")
        if self.dtype is None:
            raise RuntimeError("ModelRunner dtype is not initialized")

        outputs_logits: list[torch.Tensor] = []
        for run in batch.runs:
            sequence = run.sequence
            start = run.start
            num_tokens = run.num_tokens
            if num_tokens <= 0:
                raise ValueError("SequenceRun.num_tokens must be positive")
            if start < 0:
                raise ValueError("SequenceRun.start must be non-negative")
            end = start + num_tokens
            if end > len(sequence.token_ids):
                raise ValueError(
                    f"run [{start}, {end}) exceeds sequence token count {len(sequence.token_ids)}"
                )
            required_blocks = (
                end + self.block_size - 1
            ) // self.block_size
            if len(sequence.block_table) < required_blocks:
                raise ValueError(
                    f"sequence block_table has {len(sequence.block_table)} blocks, "
                    f"need {required_blocks} for {end} tokens"
                )

            tokens = sequence.token_ids[start:end]
            paged_cache = PagedKVCache(
                kv_buffer=self.kv_buffer,
                block_table=sequence.block_table,
                block_size=self.block_size,
                num_layers=self.num_layers,
                start_pos=start,
                num_tokens=num_tokens,
            )
            input_ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
            position_ids = torch.arange(
                start, end, dtype=torch.long, device=self.device
            ).unsqueeze(0)
            attention_mask = self._attention_mask_for(num_tokens, end, start)

            with torch.inference_mode():
                outputs = self.model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    cache=paged_cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
            outputs_logits.append(outputs.logits[0, -1].float())

        return outputs_logits
