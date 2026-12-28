# qwen3/kv_cache.py
import torch

from qwen3.config import Qwen3Config


class LayerKVCache:
    """Reserved slots for one layer: slot i holds the k/v of the token at position i."""

    def __init__(self, batch, max_len, num_kv_heads, head_dim, dtype, device):
        shape = (batch, max_len, num_kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)

    def update(self, k, v, positions):
        # k, v: [batch, kv_heads, seq, head_dim] for the NEW tokens only;  positions: [batch, seq]
        rows = torch.arange(k.shape[0], device=k.device)[:, None]     # [batch, 1]
        self.k[rows, positions] = k.transpose(1, 2)                   # write each token into slot = its position
        self.v[rows, positions] = v.transpose(1, 2)

        length = int(positions.max()) + 1                             # slots 0..length-1 are in use
        k_all = self.k[:, :length].transpose(1, 2)                    # [batch, kv_heads, length, head_dim]
        v_all = self.v[:, :length].transpose(1, 2)
        k_positions = torch.arange(length, device=k.device).expand(k.shape[0], length)
        return k_all, v_all, k_positions


class KVCache:
    """One LayerKVCache per decoder layer. The caller creates it and owns it; the model only uses it."""

    def __init__(self, cfg: Qwen3Config, batch, max_len, dtype, device="cpu"):
        self.layers = [
            LayerKVCache(batch, max_len, cfg.num_key_value_heads, cfg.head_dim, dtype, device)
            for _ in range(cfg.num_hidden_layers)
        ]

    def __getitem__(self, i):
        return self.layers[i]