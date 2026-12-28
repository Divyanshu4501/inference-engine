# run_generate.py
import time

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from qwen3.generate import generate_greedy
from qwen3.loading import load_model

model_dir = snapshot_download("Qwen/Qwen3-0.6B", local_files_only=True)
tok = AutoTokenizer.from_pretrained(model_dir)
model = load_model(model_dir, dtype=torch.float32)

ids = tok("The capital of France is", return_tensors="pt").input_ids
t = time.time()
new_ids = generate_greedy(model, ids, max_new_tokens=50, eos_id=tok.eos_token_id)
dt = time.time() - t
print(tok.decode(ids[0]) + tok.decode(new_ids))
print(f"{len(new_ids)} tokens in {dt:.2f}s  ->  {len(new_ids) / dt:.1f} tok/s")