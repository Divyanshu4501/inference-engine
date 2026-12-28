# compare_hf.py
import sys
import time

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from qwen3.generate import generate_greedy
from qwen3.loading import load_model

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B"
DTYPES = [torch.float32, torch.bfloat16] if "--bf16" in sys.argv else [torch.float32]
PROMPT = "Explain in one paragraph why the sky is blue."
N_TOKENS = 50


def record_layer_outputs(layers):
    """Attach a hook to every decoder layer that saves its output tensor."""
    outputs = []
    def hook(module, inputs, output):
        outputs.append(output[0] if isinstance(output, tuple) else output)
    handles = [layer.register_forward_hook(hook) for layer in layers]
    return outputs, handles


def diff(a, b):
    return f"exact={str(torch.equal(a, b)):5s}  max|diff|={(a.float() - b.float()).abs().max().item():.2e}"


@torch.inference_mode()
def compare(dtype):
    print(f"\n===== {MODEL}  {dtype} =====")
    model_dir = snapshot_download(MODEL, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    ours = load_model(model_dir, dtype=dtype)
    hf = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).eval()

    ids = tok(PROMPT, return_tensors="pt").input_ids
    positions = torch.arange(ids.shape[1])[None]

    # 1. hidden states after every layer, and logits
    our_h, our_hooks = record_layer_outputs(ours.model.layers)
    hf_h, hf_hooks = record_layer_outputs(hf.model.layers)
    our_logits = ours(ids, positions)
    hf_logits = hf(ids, attention_mask=torch.ones_like(ids)).logits
    for h in our_hooks + hf_hooks:
        h.remove()

    for i, (a, b) in enumerate(zip(our_h, hf_h)):
        print(f"layer {i:2d}  {diff(a, b)}")
    print(f"logits    {diff(our_logits, hf_logits)}")

    # 2. greedy generation: ours (with our KV cache) vs HF generate
    t = time.time()
    our_tokens = generate_greedy(ours, ids, N_TOKENS)
    t_ours = time.time() - t
    t = time.time()
    hf_out = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=N_TOKENS,
                         do_sample=False, temperature=None, top_p=None, top_k=None)
    t_hf = time.time() - t
    hf_tokens = hf_out[0, ids.shape[1]:].tolist()

    same = our_tokens[:len(hf_tokens)] == hf_tokens
    first_diff = next((i for i, (a, b) in enumerate(zip(our_tokens, hf_tokens)) if a != b), None)
    print(f"greedy {N_TOKENS} tokens identical: {same}  (first difference at: {first_diff})")
    print(f"time: ours {t_ours:.1f}s   HF {t_hf:.1f}s")
    print("ours:", repr(tok.decode(our_tokens)))


for dtype in DTYPES:
    compare(dtype)