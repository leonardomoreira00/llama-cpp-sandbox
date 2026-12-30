#!/bin/bash
# 40 layers (3 Gated DeltaNet : 1 sparse attention, all MoE), 35B total (3B active), 256 experts, context length 1M tokens
# UD-IQ4_XS = ~20.5 GB of weights + 11.5 GB n-gram "engram" table, which is kept on SSD (-ot per_layer_token_embd=CPU + lazy mmap)
# Only 10 layers have a KV cache, so 131072 ctx @ q4_0 costs < 1 GB. GPU/expert split is left to --fit (default).
# vLLM can't serve this GGUF: it has no GGUF loader and its Qwen4 recipe needs >= 48 GB (official FP8 only). Use llama.cpp.
CUDA_VISIBLE_DEVICES=0,1 llama-server \
  -hf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS \
  --alias qwen4-35b-a3b \
  --load-mode mmap \
  --lazy-mode on \
  -ot per_layer_token_embd=CPU \
  --threads 16 \
  --ctx-size 131072 \
  --batch-size 2048 \
  --ubatch-size 512 \
  --cache-type-k q4_0 \
  --cache-type-v q4_0 \
  --parallel 1 \
  --jinja \
  --flash-attn on \
  --host 0.0.0.0 \
  --port 11434 \
  --temperature 1.0 \
  --top-p 0.95 \
  --top-k 20 \
  --min-p 0.0 \
  --spec-type draft-mtp \
  --spec-draft-n-max 2