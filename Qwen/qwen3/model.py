# qwen3/model.py
import torch
import torch.nn as nn

from qwen3.attention import Attention
from qwen3.config import Qwen3Config
from qwen3.layers import MLP, RMSNorm, RotaryEmbedding


class DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, positions, layer_cache=None):
        h = x + self.self_attn(self.input_layernorm(x), cos, sin, positions, layer_cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class Qwen3Model(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(cfg)

    def forward(self, input_ids, positions, kv_cache=None):
        # input_ids, positions: [batch, seq]
        x = self.embed_tokens(input_ids)                  # [batch, seq, 1024]
        cos, sin = self.rotary_emb(positions, x.dtype)    # computed once, shared by all 28 layers
        for i, layer in enumerate(self.layers):
            layer_cache = None if kv_cache is None else kv_cache[i]
            x = layer(x, cos, sin, positions, layer_cache)
        return self.norm(x)


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.cfg = cfg
        self.model = Qwen3Model(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight   # same tensor, not a copy

    def forward(self, input_ids, positions, kv_cache=None):
        hidden = self.model(input_ids, positions, kv_cache)
        return self.lm_head(hidden)                       # [batch, seq, 151936] logits
