from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 8192
    max_seq_len: int = 512
    n_layers: int = 6
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 4
    head_dim: int = 64
    intermediate_size: int = 2304
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self):
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.max_seq_len <= 0 or self.n_layers <= 0:
            raise ValueError("Sequence length and layer count must be positive")
        if self.d_model != self.n_heads * self.head_dim:
            raise ValueError("d_model must equal n_heads * head_dim")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.intermediate_size <= 0:
            raise ValueError("intermediate_size must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.norm_eps <= 0 or self.rope_theta <= 0:
            raise ValueError("Norm epsilon and RoPE theta must be positive")
        if not self.tie_embeddings:
            raise ValueError("ORION V1 requires tied embeddings")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelConfig":
        with open(path, encoding="utf-8") as file:
            data = yaml.safe_load(file)

        if not isinstance(data, dict) or not isinstance(data.get("model"), dict):
            raise TypeError("Configuration must contain a model section")

        section = data["model"]
        return cls(
            vocab_size=section["vocab_size"],
            max_seq_len=section["max_seq_len"],
            n_layers=section["n_layers"],
            d_model=section["d_model"],
            n_heads=section["n_heads"],
            n_kv_heads=section["n_kv_heads"],
            head_dim=section["head_dim"],
            intermediate_size=section["intermediate_size"],
            norm_eps=section["norm_eps"],
            rope_theta=section["rope_theta"],
            dropout=section["dropout"],
            tie_embeddings=section["tie_embeddings"],
        )
