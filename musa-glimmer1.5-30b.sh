#!/bin/bash
CUDA_VISIBLE_DEVICES=0,1 llama-server \
  -hf unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q4_K_XL \
  --alias muse-glimmer-1.5-30b \
  --ctx-size 252144 \
  --parallel 4 \
  --kv-unified \
  --cont-batching \
  --cache-type-k q4_0 \
  --cache-type-v q4_0 \
  --jinja \
  --flash-attn on \
  --host 0.0.0.0 \
  --port 11434 \
  --temperature 1.0 \
  --top-p 0.95 \
  --top-k 64 \
  --n-gpu-layers 99
  # --batch-size 2048 \
  # --ubatch-size 512 \
  # --threads 16 \
  #--ctx-size 131072 \