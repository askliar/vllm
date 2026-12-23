# Reuse the tested FlashInfer, Marlin and vLLM installation.
FROM nvcr.io/0767305323357365/nemotron-rtx-edge/bolt36-vllm@sha256:5fdbe2b4faf85a1ab1a3fb57aeb5f5f2d2d07a8f48499e9273268ce22fd979bb
# The previous image enabled the plugin by default. Require an explicit choice.
ENV VLLM_PLUGINS=""
COPY pyproject.toml README.md /opt/bolt36-plugin/
COPY src /opt/bolt36-plugin/src
RUN uv pip install --system --no-deps --reinstall /opt/bolt36-plugin
