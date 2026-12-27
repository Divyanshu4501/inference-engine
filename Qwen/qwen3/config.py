# qwen3/config.py
import json
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    rms_norm_eps: float
    tie_word_embeddings: bool
    max_position_embeddings: int

    def __post_init__(self):
        assert self.num_attention_heads % self.num_key_value_heads == 0, \
            "each KV head must serve a whole number of query heads"

    @property
    def num_kv_groups(self) -> int:
        """How many query heads share one KV head (GQA). 16 / 8 = 2 for Qwen3-0.6B."""
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_json(cls, path) -> "Qwen3Config":
        raw = json.loads(Path(path).read_text())
        return cls(**{f.name: raw[f.name] for f in fields(cls)})