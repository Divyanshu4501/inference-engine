# qwen3/attention.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen3.config import Qwen3Config
from qwen3.layers import RMSNorm, apply_rope


class Attention(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.num_heads = cfg.num_attention_heads        # 16
        self.num_kv_heads = cfg.num_key_value_heads     # 8
        self.num_kv_groups = cfg.num_kv_groups          # 2
        self.head_dim = cfg.head_dim                    # 128
        self.scaling = self.head_dim ** -0.5            # 1/sqrt(128)

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)     # 1024 -> 2048
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)  # 1024 -> 1024
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)  # 1024 -> 1024
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)     # 2048 -> 1024
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, positions, layer_cache=None):
        # x: [batch, seq, 1024]   positions: [batch, seq]   cos/sin: [batch, seq, 128]
        batch, seq, _ = x.shape

        # 1. project, split into heads, normalise each head, move heads before seq
        q = self.q_norm(self.q_proj(x).view(batch, seq, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(batch, seq, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # q: [batch, 16, seq, 128]   k, v: [batch, 8, seq, 128]

        # 2. rotate q and k by their positions (v is never rotated)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # 3. KV cache: store the new k/v, get back everything seen so far
        if layer_cache is None:
            k_positions = positions
        else:
            k, v, k_positions = layer_cache.update(k, v, positions)

        # 4. GQA: each KV head serves 2 query heads -> repeat to 16 heads
        k = k.repeat_interleave(self.num_kv_groups, dim=1)
        v = v.repeat_interleave(self.num_kv_groups, dim=1)

        # 5. causal mask from real positions: a query sees keys at positions <= its own
        mask = (k_positions[:, None, :] <= positions[:, :, None]).unsqueeze(1)  # [batch, 1, q_len, k_len]

        # 6. softmax(q k^T * scale + mask) v
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scaling)

        # 7. merge heads back and project to hidden size
        out = out.transpose(1, 2).reshape(batch, seq, self.num_heads * self.head_dim)
        return self.o_proj(out)