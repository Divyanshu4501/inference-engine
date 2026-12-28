# qwen3/generate.py
import torch

from qwen3.kv_cache import KVCache


@torch.inference_mode()
def generate_greedy(model, prompt_ids, max_new_tokens, eos_id=None, kv_cache=None):
    # prompt_ids: [1, n]  ->  returns a list of new token ids
    n = prompt_ids.shape[1]
    device = prompt_ids.device
    if kv_cache is None:
        dtype = model.model.embed_tokens.weight.dtype
        kv_cache = KVCache(model.cfg, batch=1, max_len=n + max_new_tokens, dtype=dtype, device=device)

    # prefill: the whole prompt in ONE forward, fills cache slots 0..n-1
    positions = torch.arange(n, device=device)[None]
    logits = model(prompt_ids, positions, kv_cache)
    next_id = logits[:, -1].argmax(dim=-1, keepdim=True)       # [1, 1]

    out = []
    for step in range(max_new_tokens):
        out.append(next_id.item())
        if next_id.item() == eos_id or step == max_new_tokens - 1:
            break
        # decode: feed ONLY the newest token, at its true position n + step
        positions = torch.tensor([[n + step]], device=device)
        logits = model(next_id, positions, kv_cache)
        next_id = logits[:, -1].argmax(dim=-1, keepdim=True)
    return out