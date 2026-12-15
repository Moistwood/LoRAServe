"""Model runner (M1 reference path, batch-capable since M2).

Responsibilities
----------------
- Load tokenizer / base model.
- Allocate the paged KV buffer and write K/V into slots given by block tables.
- Run one batched forward for all sequence runs in a step and return the
  last-token logits of every run. Runs may mix decode (1 token) and chunked
  prefill (many tokens) with different context lengths; queries are left-padded
  and the cache gathers each sequence's paged prefix.
- Greedy sampling for M1; full sampling params are handled by the caller.

The attention math is HuggingFace's own (eager/SDPA) implementation: the runner
passes ``BatchedPagedKVCache`` to the model, which gathers the full prefix from
the paged buffer. M3 replaces this hot path with the Triton kernels.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch

from engine.cache.adapter_pool import AdapterPool
from engine.cache.batched_kv_cache import BatchedPagedKVCache
from engine.config import EngineConfig
from engine.kernels.sgmv import HAS_TRITON
from engine.model.lora import install_lora_adapters, lora_slot_context
from engine.types import ForwardBatch, Sequence, SequenceRun

__all__ = [
    "ForwardBatch",
    "ModelRunner",
    "SequenceRun",
    "build_batched_causal_mask",
    "build_causal_mask",
]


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


def build_batched_causal_mask(
    q_lens: list[int],
    start_positions: list[int],
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Build an additive mask ``[batch, 1, max_q, max_kv]`` for left-padded runs.

    Real query ``j`` of sequence ``b`` sits at absolute position
    ``start_b + j`` and attends to keys ``0 .. start_b + j``. Padded query rows
    (to the left) may attend to all of sequence ``b``'s valid keys so their
    softmax stays finite; their outputs are discarded. Keys past ``end_b`` are
    right padding and are masked out.
    """
    if len(q_lens) != len(start_positions):
        raise ValueError("q_lens and start_positions length mismatch")
    if not q_lens:
        raise ValueError("q_lens must not be empty")
    if any(q <= 0 for q in q_lens):
        raise ValueError("q_lens must be positive")
    if any(s < 0 for s in start_positions):
        raise ValueError("start_positions must be non-negative")

    batch_size = len(q_lens)
    max_q = max(q_lens)
    ends = [s + q for s, q in zip(start_positions, q_lens)]
    max_kv = max(ends)

    q_index = torch.arange(max_q, device=device)[None, :]
    k_index = torch.arange(max_kv, device=device)[None, :]
    pad_lens = torch.tensor([max_q - q for q in q_lens], dtype=torch.long, device=device)[:, None]
    starts = torch.tensor(start_positions, dtype=torch.long, device=device)[:, None]
    ends_t = torch.tensor(ends, dtype=torch.long, device=device)[:, None]

    real_query = q_index >= pad_lens  # [B, max_q]
    abs_pos = starts + q_index - pad_lens  # [B, max_q]
    valid_key = k_index < ends_t  # [B, max_kv]
    causal = k_index.unsqueeze(0) <= abs_pos.unsqueeze(2)  # [B, max_q, max_kv]
    allowed = torch.where(
        real_query.unsqueeze(2), causal, valid_key.unsqueeze(1)
    )
    zeros = torch.zeros((), dtype=dtype, device=device)
    min_value = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
    mask = torch.where(allowed, zeros, min_value)
    return mask.unsqueeze(1)


def build_batched_position_ids(
    q_lens: list[int],
    start_positions: list[int],
    device: torch.device | str,
) -> torch.Tensor:
    """Left-padded position ids ``[batch, max_q]``; pad rows use position 0."""
    max_q = max(q_lens)
    pad_lens = torch.tensor([max_q - q for q in q_lens], dtype=torch.long, device=device)[:, None]
    starts = torch.tensor(start_positions, dtype=torch.long, device=device)[:, None]
    positions = starts + torch.arange(max_q, device=device)[None, :] - pad_lens
    real_query = torch.arange(max_q, device=device)[None, :] >= pad_lens
    zeros = torch.zeros((), dtype=torch.long, device=device)
    return torch.where(real_query, positions, zeros)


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
        self.adapter_pool: AdapterPool | None = None
        self.use_triton = False
        self.lora_backend = "reference"
        self._wrapped_modules: set[str] = set()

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

    # --------------------------------------------------------------------- LoRA
    def set_adapter_pool(self, pool: AdapterPool, *, use_triton: bool = False) -> None:
        """Attach the adapter pool and install wrappers for its targeted modules.

        ``use_triton=True`` selects the CUDA SGMV kernel when Triton and CUDA are
        available; otherwise the reference path is used (``lora_backend``
        records which one is active).
        """
        if self.model is None or self.device is None:
            raise RuntimeError("ModelRunner.load() must be called before set_adapter_pool()")
        if self.adapter_pool is not None and self.adapter_pool is not pool:
            raise RuntimeError("a different adapter pool is already attached")
        self.adapter_pool = pool
        self.use_triton = bool(use_triton)
        self.lora_backend = (
            "triton"
            if self.use_triton and self.device.type == "cuda" and HAS_TRITON
            else "reference"
        )
        self.ensure_lora_adapters()

    def ensure_lora_adapters(self) -> list[str]:
        """Wrap any newly targeted ``nn.Linear`` modules for the attached pool."""
        if self.adapter_pool is None or self.model is None:
            return []
        pending = [
            name
            for name in self.adapter_pool.module_names
            if name not in self._wrapped_modules
        ]
        if not pending:
            return []
        installed = install_lora_adapters(
            self.model,
            self.adapter_pool,
            use_triton=self.lora_backend == "triton",
            skip_existing=True,
        )
        self._wrapped_modules.update(installed)
        return installed

    # ------------------------------------------------------------------ forward
    def forward(self, batch: ForwardBatch) -> list[torch.Tensor]:
        """Run one batched forward step and return last-token logits per run.

        Each returned tensor is a 1-D float32 tensor of shape ``[vocab_size]``.
        The caller must have allocated enough blocks in each sequence's
        ``block_table`` to cover ``start + num_tokens`` tokens. Sequences with
        different query lengths are left-padded; their logits are read from the
        final (real) query row.
        """
        if self.model is None or self.kv_buffer is None or self.device is None:
            raise RuntimeError("ModelRunner.load() must be called before forward()")
        if self.dtype is None:
            raise RuntimeError("ModelRunner dtype is not initialized")
        if not batch.runs:
            return []

        for run in batch.runs:
            if run.num_tokens <= 0:
                raise ValueError("SequenceRun.num_tokens must be positive")
            if run.start < 0:
                raise ValueError("SequenceRun.start must be non-negative")
            end = run.start + run.num_tokens
            sequence = run.sequence
            if end > len(sequence.token_ids):
                raise ValueError(
                    f"run [{run.start}, {end}) exceeds sequence token count {len(sequence.token_ids)}"
                )
            required_blocks = (end + self.block_size - 1) // self.block_size
            if len(sequence.block_table) < required_blocks:
                raise ValueError(
                    f"sequence block_table has {len(sequence.block_table)} blocks, "
                    f"need {required_blocks} for {end} tokens"
                )

        q_lens = [run.num_tokens for run in batch.runs]
        start_positions = [run.start for run in batch.runs]
        max_q = max(q_lens)

        input_ids = torch.zeros(
            (len(batch.runs), max_q), dtype=torch.long, device=self.device
        )
        for b, run in enumerate(batch.runs):
            pad = max_q - run.num_tokens
            tokens = run.sequence.token_ids[run.start : run.start + run.num_tokens]
            input_ids[b, pad:] = torch.tensor(tokens, dtype=torch.long, device=self.device)
        position_ids = build_batched_position_ids(q_lens, start_positions, self.device)

        batched_cache = BatchedPagedKVCache(
            kv_buffer=self.kv_buffer,
            block_tables=[run.sequence.block_table for run in batch.runs],
            block_size=self.block_size,
            num_layers=self.num_layers,
            start_positions=start_positions,
            num_tokens=q_lens,
        )
        mask = build_batched_causal_mask(q_lens, start_positions, self.dtype, self.device)
        # Qwen2Model indexes the mask dict by each layer's attention type.
        attention_mask = {layer_type: mask for layer_type in set(self.layer_types)}

        flat_slots: list[int] = []
        has_adapter = False
        for run in batch.runs:
            slot = run.sequence.adapter_slot
            if slot is None:
                slot = -1
            if slot >= 0:
                has_adapter = True
            flat_slots.extend([-1] * (max_q - run.num_tokens))
            flat_slots.extend([slot] * run.num_tokens)

        lora_context: Any = nullcontext()
        if has_adapter:
            if self.adapter_pool is None:
                raise RuntimeError(
                    "batch contains adapter tokens but no adapter pool is attached"
                )
            self.ensure_lora_adapters()
            lora_context = lora_slot_context(flat_slots)

        with lora_context, torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                cache=batched_cache,
                use_cache=True,
                logits_to_keep=1,
            )
        logits = outputs.logits
        return [logits[b, -1].float() for b in range(len(batch.runs))]
