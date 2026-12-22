# inference-engine (working title)

An LLM serving engine built from scratch: KV cache, paged attention, continuous batching, prefix caching, speculative decoding and quantisation, behind an OpenAI-compatible API.

The goal is understanding, not beating vLLM. Every optimisation is checked token for token against Hugging Face transformers, and every gap to vLLM is measured and explained.

## Status
🚧 Early setup (M0). Nothing runnable yet.

## Roadmap
| Stage | Goal |
|---|---|
| M1 | Hugging Face baseline, benchmark harness, reference outputs |
| M2 | Core engine: prefill/decode, KV cache, sampling, streaming |
| M3 | Paged KV cache |
| M4 | Continuous batching with admission control and preemption |
| M5 | Prefix caching |
| M6 | Speculative decoding |
| M7 | Weight-only quantisation |
| M8 | Custom paged attention kernel (optional) |
| M9 | OpenAI-compatible API, dashboard, deployment |
| M10 | Benchmarks vs vLLM, write-up, upstream contributions |
