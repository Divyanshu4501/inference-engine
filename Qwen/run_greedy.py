# run_greedy.py
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from qwen3.loading import load_model

model_dir = snapshot_download("Qwen/Qwen3-0.6B", local_files_only=True)
tok = AutoTokenizer.from_pretrained(model_dir)
model = load_model(model_dir, dtype=torch.float32)

ids = tok("The capital of France is", return_tensors="pt").input_ids    # [1, n]
with torch.inference_mode():
    for _ in range(20):
        positions = torch.arange(ids.shape[1])[None]                    # [1, n]: 0..n-1
        logits = model(ids, positions)                                  # [1, n, 151936]
        next_id = logits[0, -1].argmax()                                # greedy: top score at the last position
        ids = torch.cat([ids, next_id.view(1, 1)], dim=1)
print(tok.decode(ids[0]))