# Nemotron 3.6 Bolt on DGX Spark (GB10)

Use Linux ARM64, Docker, NVIDIA Container Toolkit, Python 3 and the Hugging Face CLI.
Request NGC image access and access to both Hugging Face checkpoints separately.

The image uses the unchanged vLLM 0.35.0 wheel, [FlashInfer](https://github.com/askliar/flashinfer/tree/cd0779bcdc0c3b4e8b5a0c477c85f5090a0efebf) with JIT cache and cubins, and vllm-bolt36 0.1.1.
See [plugin registration](src/vllm_bolt36/__init__.py), [LiteTree](src/vllm_bolt36/litetree) and [Bolt megakernels](https://github.com/askliar/flashinfer/tree/cd0779bcdc0c3b4e8b5a0c477c85f5090a0efebf/flashinfer/experimental/bolt).

## Run

Enter your NGC API key at the Docker password prompt.

```bash
git clone --depth 1 --branch codex/bolt36-day0 https://github.com/askliar/vllm.git
cd vllm/plugins/bolt36
docker login nvcr.io -u '$oauthtoken'
docker build -t bolt36:local .
hf auth login
export TARGET="$HOME/bolt36/target" DRAFT="$HOME/bolt36/draft"
hf download nvidia/NVIDIA-Nemotron-3.6-Bolt-74B-A12B-24GB --revision 82ae7d10129e5ad5e61e0914b9d85fc35a315cb0 --local-dir "$TARGET"
hf download nvidia/NVIDIA-Nemotron-3.6-Bolt-74B-A12B-24GB-LiteTree --revision ec0f892dfcef2cbda514260f304a496a722e31aa --local-dir "$DRAFT"
bash run.sh "$TARGET" "$DRAFT"
```

The launcher sets `VLLM_PLUGINS=bolt36` and uses the checkpoint architecture without an override.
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

## Verify the installation

Stop the server first. The build reuses the previous NGC image for its compiled dependencies.

```bash
docker run --rm -i --entrypoint python3 bolt36:local - <check-wheel.py
docker run --rm --gpus all -i --entrypoint python3 bolt36:local - <verify-cache.py
docker run --rm --gpus all -i --entrypoint python3 bolt36:local - stock <activation.py
docker run --rm --gpus all -i -e VLLM_PLUGINS=bolt36 --entrypoint python3 bolt36:local - enabled <activation.py
```
