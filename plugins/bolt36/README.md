# Nemotron 3.6 Bolt on DGX Spark (GB10)

Use Linux ARM64, Docker, NVIDIA Container Toolkit, Python 3 and the Hugging Face CLI.
Inference requires access to both Hugging Face checkpoints.

The image uses the unchanged vLLM 0.36.0 wheel, [FlashInfer](https://github.com/askliar/flashinfer/tree/cd0779bcdc0c3b4e8b5a0c477c85f5090a0efebf) with JIT cache and cubins, and vllm-bolt36 0.2.0.
See [plugin registration](src/vllm_bolt36/__init__.py), [LiteTree](src/vllm_bolt36/litetree) and [Bolt megakernels](https://github.com/askliar/flashinfer/tree/cd0779bcdc0c3b4e8b5a0c477c85f5090a0efebf/flashinfer/experimental/bolt).

## Option 1 — Download the prebuilt image

Request separate access to [nvidia/bolt36-vllm](https://huggingface.co/nvidia/bolt36-vllm). The archive is 18.8 GB.
Skip the build if you use this image.

Run these commands in an empty directory. Continue only if both checks pass.

```bash
hf auth login
hf download nvidia/bolt36-vllm bolt36-vllm.tar.gz SHA256SUMS --local-dir .
export IMAGE=bolt36:day0-8abd3e7701ba
sha256sum --check SHA256SUMS &&
  docker load --input bolt36-vllm.tar.gz &&
  test "$(docker image inspect --format '{{.Id}}' "$IMAGE")" = "sha256:8abd3e7701bae5a2e2ac199ba3e499fced1e272faf5575a00a7b9503564e4df9" &&
  echo "Image verified"
```

## Option 2 — Build from public sources

```bash
git clone --depth 1 --branch codex/bolt36-day0 https://github.com/askliar/vllm.git
cd vllm/plugins/bolt36
```

The [Dockerfile](Dockerfile) uses `vllm/vllm-openai:v0.36.0` from Docker Hub. The build requires no model weights.
Allow access to Docker Hub, GitHub, Ubuntu mirrors, PyPI and NVIDIA’s cubin host (`edge.urm.nvidia.com`).
Build on GB10 with Docker BuildKit. Compiling the SM121a cache can take several hours.

```bash
export IMAGE=bolt36:standalone
docker build --platform linux/arm64 --network host --progress plain -t "$IMAGE" .
```

The build compiles Marlin from [pinned vLLM sources](https://github.com/askliar/vllm/tree/a1829ac69e6bc888c89a7770902c320ed5e979de) and packages the FlashInfer JIT cache and cubins.

## Run Bolt with LiteTree

Keep `IMAGE` set in the same terminal. If you built the image, run `hf auth login` first.

```bash
export TARGET="$HOME/bolt36/target" DRAFT="$HOME/bolt36/draft"
hf download nvidia/NVIDIA-Nemotron-3.6-Bolt-74B-A12B-24GB --revision 82ae7d10129e5ad5e61e0914b9d85fc35a315cb0 --local-dir "$TARGET"
hf download nvidia/NVIDIA-Nemotron-3.6-Bolt-74B-A12B-24GB-LiteTree --revision ec0f892dfcef2cbda514260f304a496a722e31aa --local-dir "$DRAFT"
```

Start the container on the host.

```bash
docker run --rm -it --gpus all --ipc host -p 127.0.0.1:8000:8000 \
  -e VLLM_PLUGINS=bolt36 \
  -v bolt36-day0-v036:/root/.cache \
  -v "$TARGET:/model:ro" -v "$DRAFT:/draft/dflash_n36_bolt_litetree_prq2:ro" \
  --entrypoint /bin/bash "$IMAGE"
```

Run this command inside the container.

```bash
vllm serve /model --host 0.0.0.0 --served-model-name bolt \
  --trust-remote-code --max-num-seqs 1 --seed 42 \
  --max-model-len 37000 --gpu-memory-utilization 0.8 \
  --kv-cache-dtype fp8 --attention-backend FLASHINFER --mamba-backend flashinfer \
  --use-replayssm --replayssm-buffer-len 16 --mamba-cache-dtype bfloat16 \
  --mamba-ssm-cache-dtype int8 --moe-backend b12x --linear-backend b12x \
  --speculative-config '{"method":"bolt36_litetree","model":"/draft/dflash_n36_bolt_litetree_prq2","num_speculative_tokens":7,"attention_backend":"TRITON_ATTN"}' \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --max-num-batched-tokens 8192
```

Set `VLLM_PLUGINS=bolt36` only for Bolt. Leave it unset for stock vLLM.
The server uses native INT8 ReplaySSM with BF16 convolution state, FP8 KV and seven LiteTree draft tokens.
The target uses FlashInfer. The drafter uses Triton.
Allow about 40 minutes for the first launch on GB10.

## Check generation

Run in another terminal after startup.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"bolt","prompt":"The capital of France is","temperature":0,"max_tokens":16}'
```
