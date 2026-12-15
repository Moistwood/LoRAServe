"""Server settings, loaded from ``LORASERVE_*`` environment variables / ``.env``."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class ServerSettings(BaseSettings):
    """All platform configuration. Environment variables use ``LORASERVE_`` prefix."""

    model_config = SettingsConfigDict(
        env_prefix="LORASERVE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8000
    database_url: str = "postgresql://loraserve:loraserve@localhost:5432/loraserve"
    redis_url: str = "redis://localhost:6379/0"
    api_key_pepper: str = "dev-pepper-change-me"

    # Engine / worker.
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    lora_backend: str = "reference"
    max_loras: int = 8
    max_model_len: int = 4096
    block_size: int = 16
    num_gpu_blocks: int = 1024
    max_num_batched_tokens: int = 512
    max_num_seqs: int = 32
    dtype: str = "float16"

    # API behaviour.
    base_model_name: str = "base"
    adapters_dir: Path = Path("adapters")
    default_max_tokens: int = 256

    # Training platform (M5).
    datasets_dir: Path = Path("datasets")
    training_runs_dir: Path = Path("training_runs")
    max_dataset_bytes: int = 50 * 1024 * 1024
    max_training_attempts: int = 3
    training_lease_seconds: float = 30.0
    training_poll_interval: float = 2.0
    training_heartbeat_interval: float = 10.0
    eval_threshold: float = 0.5

    # Default quotas for new tenants.
    default_monthly_token_limit: int = 1_000_000
    default_rpm_limit: int = 60
    default_tpm_limit: int = 60_000

    def to_engine_config(self):
        """Build the frozen :class:`engine.config.EngineConfig` for this server."""
        from engine.config import EngineConfig

        return EngineConfig(
            model_name=self.model_name,
            block_size=self.block_size,
            num_gpu_blocks=self.num_gpu_blocks,
            max_num_batched_tokens=self.max_num_batched_tokens,
            max_num_seqs=self.max_num_seqs,
            max_model_len=self.max_model_len,
            dtype=self.dtype,
            max_loras=self.max_loras,
            lora_backend=self.lora_backend,
        )
