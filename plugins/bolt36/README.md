# Nemotron 3.6 Bolt on DGX Spark (GB10)

Use Linux ARM64, Docker, NVIDIA Container Toolkit, Python 3 and the Hugging Face CLI.
Both options require access to the two Hugging Face checkpoints for inference.

The image uses the unchanged vLLM 0.35.0 wheel, [FlashInfer](https://github.com/askliar/flashinfer/tree/cd0779bcdc0c3b4e8b5a0c477c85f5090a0efebf) with JIT cache and cubins, and vllm-bolt36 0.1.1.
See [plugin registration](src/vllm_bolt36/__init__.py), [LiteTree](src/vllm_bolt36/litetree) and [Bolt megakernels](https://github.com/askliar/flashinfer/tree/cd0779bcdc0c3b4e8b5a0c477c85f5090a0efebf/flashinfer/experimental/bolt).

## Get the plugin sources

```bash
git clone --depth 1 --branch codex/bolt36-day0 https://github.com/askliar/vllm.git
cd vllm/plugins/bolt36
```

## Option 1 — Pull the prebuilt image

Request NGC read access and enter your API key at the Docker password prompt.

```bash
docker login nvcr.io -u '$oauthtoken'
export IMAGE=nvcr.io/0767305323357365/nemotron-rtx-edge/bolt36-vllm@sha256:7ee9059a151c3130feb14028dc9e6d915add1aa4691bedab8b3391adc56a4051
docker pull "$IMAGE"
```

## Option 2 — Build from public sources

The [Dockerfile](Dockerfile) uses `vllm/vllm-openai:v0.35.0` from Docker Hub. No NGC login or model weights required.
Allow access to Docker Hub, GitHub, Ubuntu mirrors, PyPI and NVIDIA’s cubin host (`edge.urm.nvidia.com`).
Build on GB10 with Docker BuildKit. Compiling the SM121a cache can take several hours.

```bash
export IMAGE=bolt36:standalone
docker build --platform linux/arm64 --network host --progress plain -t "$IMAGE" .
```

The build compiles Marlin from [pinned vLLM sources](https://github.com/askliar/vllm/tree/a1829ac69e6bc888c89a7770902c320ed5e979de) and packages the FlashInfer JIT cache and cubins.

## Run either image

Keep `IMAGE` set in the same terminal.

```bash
hf auth login
export TARGET="$HOME/bolt36/target" DRAFT="$HOME/bolt36/draft"
hf download nvidia/NVIDIA-Nemotron-3.6-Bolt-74B-A12B-24GB --revision 82ae7d10129e5ad5e61e0914b9d85fc35a315cb0 --local-dir "$TARGET"
hf download nvidia/NVIDIA-Nemotron-3.6-Bolt-74B-A12B-24GB-LiteTree --revision ec0f892dfcef2cbda514260f304a496a722e31aa --local-dir "$DRAFT"
```

Start the container on the host.

```bash
docker run --rm -it --gpus all --ipc host -p 127.0.0.1:8000:8000 \
  -e VLLM_PLUGINS=bolt36 -e BOLT36_INT8_STATE=1 -e VLLM_USE_V2_MODEL_RUNNER=1 -e HF_HUB_OFFLINE=1 \
  -e PRQ2_GB10_DECODE=1 -e VLLM_B12X_BF16_PREFILL_GATE=1 \
  -e VLLM_DISABLE_SHARED_EXPERTS_STREAM=1 \
  -v bolt36-day0-24c66b2325bd:/root/.cache \
  -v "$TARGET:/model:ro" -v "$DRAFT:/draft/dflash_n36_bolt_litetree_prq2:ro" \
  --entrypoint /bin/bash "$IMAGE"
```

Run this command inside the container.

```bash
vllm serve /model --host 0.0.0.0 --served-model-name bolt \
  --trust-remote-code --language-model-only --max-num-seqs 1 --seed 42 \
  --no-enable-prefix-caching --max-model-len 37000 --gpu-memory-utilization 0.8 \
  --kv-cache-dtype fp8 --attention-backend FLASHINFER --mamba-backend flashinfer \
  --use-replayssm --replayssm-buffer-len 16 --mamba-cache-dtype bfloat16 \
  --mamba-ssm-cache-dtype bfloat16 --moe-backend b12x --linear-backend b12x \
  --speculative-config '{"method":"bolt36_litetree","model":"/draft/dflash_n36_bolt_litetree_prq2","num_speculative_tokens":7,"attention_backend":"TRITON_ATTN"}' \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --max-num-batched-tokens 8192
```

The Docker command sets `VLLM_PLUGINS=bolt36` and uses the checkpoint architecture without an override.
Leave `VLLM_PLUGINS` unset for stock vLLM.
The server uses one GPU, one request at a time, seven draft tokens, FP8 KV and INT8 ReplaySSM.
The first launch can take 20 minutes.

## Check generation

In another terminal, run these commands from `plugins/bolt36` after startup.

```bash
curl -fsS http://127.0.0.1:8000/health
python3 smoke.py
```

Check that `num_drafts` and `num_accepted_tokens` exceed zero.

## Optional checks

Stop the server first. Run these checks in the original terminal.

```bash
docker run --rm -i --entrypoint python3 "$IMAGE" - <check-wheel.py
docker run --rm --gpus all -i --entrypoint python3 "$IMAGE" - <verify-cache.py
docker run --rm --gpus all -i --entrypoint python3 "$IMAGE" - stock <activation.py
docker run --rm --gpus all -i -e VLLM_PLUGINS=bolt36 --entrypoint python3 "$IMAGE" - enabled <activation.py
```
