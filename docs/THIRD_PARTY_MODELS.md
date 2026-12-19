# Third-party models

Vectoria doesn't ship model weights. Your browser downloads each model from Hugging Face the first time it's needed and keeps it in Vectoria's browser storage. After that, inference runs on your device.

## Embeddings

| Model | Used for | Runtime | License |
|---|---|---|---|
| [`Xenova/multilingual-e5-small`](https://huggingface.co/Xenova/multilingual-e5-small) (ONNX build of [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small)) | Turning every document and query into a 384-dimension vector. Covers 100+ languages. | `@huggingface/transformers` 4.2.0 (WebGPU, falls back to WASM) | MIT |

## Reranker (optional, off by default)

| Model | Pinned revision | Runtime | Size | License |
|---|---|---|---|---|
| [`SugoLabs/mmarco-mMiniLMv2-L12-H384-v1`](https://huggingface.co/SugoLabs/mmarco-mMiniLMv2-L12-H384-v1) (browser build of [`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)) | `6772eee1ea62dc82e1fcaaf3ed90c269fdcb1fcf` | q8 ONNX on WASM, in a Web Worker | ~140 MB | Apache-2.0 |

There's no reranker picker. The model is fixed and pinned to a revision so results stay reproducible. When it's on, it re-scores the top 30 search hits and blends its score with the first-stage hybrid score (30/70). Source: `web_interface/static/js/browser-ml/reranker.js`.

## Local chat models (WebLLM)

Ask runs on [WebLLM](https://github.com/mlc-ai/web-llm) 0.2.89 over WebGPU. All models are prebuilt `q4f16_1` MLC builds from [huggingface.co/mlc-ai](https://huggingface.co/mlc-ai). Sizes are download sizes.

| Model | Download | Notes |
|---|---|---|
| **Gemma 4 E2B** (`gemma-4-E2B-it`) | 2.8 GB | Default for new installs |
| Gemma 3 1B (`gemma3-1b-it`) | 0.6 GB | |
| Gemma 2 2B / 9B | 1.5 / 5.2 GB | |
| Llama 3.2 3B / Llama 3.1 8B Instruct | 1.8 / 4.5 GB | |
| Hermes 3 (Llama 3.2 3B / 3.1 8B) | 1.8 / 4.5 GB | |
| Ministral 3 3B Instruct | 2.0 GB | |
| Ministral 3 3B Reasoning | 2.0 GB | Reasoning model |
| Phi-4 mini Instruct | 2.2 GB | |
| SmolLM2 1.7B Instruct | 1.0 GB | |
| SmolLM3 3B | 1.8 GB | Reasoning model; it reasons when it chooses to (WebLLM's build can't switch thinking off cleanly) |
| MiniCPM5 2B | 1.4 GB | Thinking can be turned on or off. English and Chinese |
| LFM2.5 1.2B Instruct | 0.7 GB | Small and fast; best for single-source questions. LFM Open License, see below |
| OLMo 2 1B / 7B Instruct | 0.9 / 4.1 GB | |
| Qwen3 0.6B / 1.7B / 4B / 8B | 0.4 / 1.0 / 2.3 / 4.6 GB | Thinking can be turned on or off |
| Qwen3.5 0.8B / 2B / 4B / 9B | 0.5 / 1.1 / 2.4 / 5.1 GB | Reasoning model |
| DeepSeek R1 Distill (Llama 8B) | 4.5 GB | Reasoning model |

Gemma 4, Gemma 2, SmolLM2, SmolLM3, MiniCPM5 and LFM2.5 need a GPU and browser with 16-bit shader support (`shader-f16`). Vectoria warns before you switch to one of them on a GPU without it.

Licenses differ between model families (Apache-2.0, MIT, the Gemma terms, the Llama community licenses and others). Read the original model card before you use a model's output commercially. LFM2.5 uses the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/blob/main/LICENSE), which allows commercial use only for organizations under $10 million in annual revenue. The catalog lives in `web_interface/static/js/model-constraints.js`, and `scripts/audit-models.js` re-measures it against the pinned WebLLM build.

## Other browser runtimes

- **UMAP**: Apple's WebAssembly UMAP from [Embedding Atlas](https://github.com/apple/embedding-atlas) (MIT)
- **HDBSCAN**: scikit-learn running in [Pyodide](https://pyodide.org/) inside a Web Worker
- **Chunking**: [`@chonkiejs/core`](https://github.com/chonkie-inc/chonkiejs), with Tree-sitter WASM grammars loaded the first time the code chunker runs
