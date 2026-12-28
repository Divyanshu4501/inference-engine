# qwen3/loading.py
from pathlib import Path

import torch
from safetensors.torch import load_file

from qwen3.config import Qwen3Config
from qwen3.layers import RotaryEmbedding
from qwen3.model import Qwen3ForCausalLM


def load_model(model_dir, dtype=torch.bfloat16, device="cpu") -> Qwen3ForCausalLM:
    model_dir = Path(model_dir)
    cfg = Qwen3Config.from_json(model_dir / "config.json")

    # 1. build the skeleton on meta: right names and shapes, no memory, no random init
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)

    # 2. read every tensor from every shard (0.6B has one file, 1.7B has two)
    weights = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        weights.update(load_file(shard, device=device))

    # 3. tied head: some files store it, some don't; if stored it must equal the embedding
    if cfg.tie_word_embeddings:
        embed = weights["model.embed_tokens.weight"]
        head = weights.setdefault("lm_head.weight", embed)
        assert torch.equal(head, embed), "tied model, but lm_head differs from the embedding"

    # 4. names must match exactly: nothing missing, nothing extra
    expected = model.state_dict()
    missing = expected.keys() - weights.keys()
    unexpected = weights.keys() - expected.keys()
    assert not missing and not unexpected, f"missing={sorted(missing)} unexpected={sorted(unexpected)}"

    # 5. shapes must match exactly
    for name, t in weights.items():
        assert t.shape == expected[name].shape, \
            f"{name}: file {tuple(t.shape)} vs model {tuple(expected[name].shape)}"

    # 6. replace the meta tensors with the real ones
    weights = {k: v.to(dtype) for k, v in weights.items()}
    model.load_state_dict(weights, strict=True, assign=True)

    # 7. assign=True put two separate tensors in -> make them one shared tensor again
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight

    # 8. inv_freq is not in the file (persistent=False), so it is still an empty meta tensor:
    #    rebuild RoPE for real. It stays float32, like HF.
    model.model.rotary_emb = RotaryEmbedding(cfg).to(device)

    model.requires_grad_(False)   # inference only: no gradients
    return model.eval()