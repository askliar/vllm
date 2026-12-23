#!/bin/bash
# bash run.sh /absolute/path/to/target /absolute/path/to/LiteTree
# Use the two Hugging Face revisions in README.md.
set -euo pipefail
target=${1:?Set the target checkpoint directory}
draft=${2:?Set the LiteTree checkpoint directory}
test -s "$target/hf_quant_config.json"
test -s "$draft/tree_head/model.safetensors"
image=${IMAGE:-nvcr.io/0767305323357365/nemotron-rtx-edge/bolt36-vllm@sha256:7ee9059a151c3130feb14028dc9e6d915add1aa4691bedab8b3391adc56a4051}
exec docker run --rm --gpus all --ipc host -p 127.0.0.1:8000:8000 \
  -e VLLM_PLUGINS=bolt36 -e BOLT36_INT8_STATE=1 -e VLLM_USE_V2_MODEL_RUNNER=1 -e HF_HUB_OFFLINE=1 \
  -e PRQ2_GB10_DECODE=1 -e VLLM_B12X_BF16_PREFILL_GATE=1 \
  -e VLLM_DISABLE_SHARED_EXPERTS_STREAM=1 \
  -v bolt36-day0-24c66b2325bd:/root/.cache \
  -v "$target:/model:ro" -v "$draft:/draft/dflash_n36_bolt_litetree_prq2:ro" \
  --entrypoint vllm "$image" serve /model --host 0.0.0.0 --served-model-name bolt \
  --trust-remote-code --language-model-only --max-num-seqs 1 --seed 42 \
  --no-enable-prefix-caching --max-model-len 37000 --gpu-memory-utilization 0.8 \
  --kv-cache-dtype fp8 --attention-backend FLASHINFER --mamba-backend flashinfer \
  --use-replayssm --replayssm-buffer-len 16 --mamba-cache-dtype bfloat16 \
  --mamba-ssm-cache-dtype bfloat16 --moe-backend b12x --linear-backend b12x \
  --speculative-config '{"method":"bolt36_litetree","model":"/draft/dflash_n36_bolt_litetree_prq2","num_speculative_tokens":7,"attention_backend":"TRITON_ATTN"}' \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --max-num-batched-tokens 8192
