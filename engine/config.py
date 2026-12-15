"""Engine configuration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineConfig:
    """Static configuration for a single LoRAServe engine process."""

    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    block_size: int = 16
    num_gpu_blocks: int = 1024
    max_num_batched_tokens: int = 512
    max_num_seqs: int = 32
    max_model_len: int = 4096
    dtype: str = "float16"
    gpu_memory_utilization: float = 0.85
    # Maximum number of LoRA adapters resident on the GPU at once.
    max_loras: int = 8
    # "reference" (pure PyTorch, any device) or "triton" (CUDA SGMV kernel).
    lora_backend: str = "reference"

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.num_gpu_blocks <= 0:
            raise ValueError("num_gpu_blocks must be positive")
        if self.max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be positive")
        if self.max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be positive")
        if self.max_model_len <= 0:
            raise ValueError("max_model_len must be positive")
        if not 0.0 < self.gpu_memory_utilization <= 1.0:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        if self.max_loras <= 0:
            raise ValueError("max_loras must be positive")
        if self.lora_backend not in {"reference", "triton"}:
            raise ValueError("lora_backend must be 'reference' or 'triton'")
