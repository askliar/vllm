FROM vllm/vllm-openai:v0.36.0@sha256:690e6f539ad5745f0637f6eb0aff180733778e80c3a15fbed66952b131456aa2 AS runtime

ARG FLASHINFER_COMMIT=cd0779bcdc0c3b4e8b5a0c477c85f5090a0efebf
LABEL org.opencontainers.image.title="Bolt 3.6 day-0"
LABEL bolt36.vllm.source="a1829ac69e6bc888c89a7770902c320ed5e979de"
LABEL bolt36.flashinfer.source="${FLASHINFER_COMMIT}"

USER root
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN git init /opt/flashinfer && \
    git -C /opt/flashinfer remote add origin https://github.com/askliar/flashinfer.git && \
    git -C /opt/flashinfer fetch --depth 1 origin ${FLASHINFER_COMMIT} && \
    git -C /opt/flashinfer checkout --detach FETCH_HEAD && \
    git -C /opt/flashinfer submodule update --init --recursive 3rdparty/cutlass 3rdparty/cccl 3rdparty/spdlog

# Single-GPU inference does not use the distributed EP extension.
# The fork replaces the wheel's declared FlashInfer dependency intentionally.
RUN uv pip install --system setuptools==80.10.2 packaging==26.4 build==1.6.1 wheel && \
    cd /opt/flashinfer && \
    BUILD_NVEP=0 FLASHINFER_BUILD_NO_PIP=1 python3 -m build --wheel --no-isolation --outdir /opt/flashinfer-wheel && \
    uv pip install --system --no-deps --reinstall /opt/flashinfer-wheel/*.whl

# The stock cache wheels target a different FlashInfer revision.
RUN uv pip uninstall --system $(python3 -c "import importlib.metadata as m; print(*(d.name for d in m.distributions() if d.name.startswith(('flashinfer-jit-cache','flashinfer-cubin'))))")

FROM runtime AS cache-arm64
ENV FLASHINFER_JIT_CACHE_PROVIDER_ARCHS=12.1a
FROM runtime AS cache-amd64
ENV FLASHINFER_JIT_CACHE_PROVIDER_ARCHS=12.0a

FROM cache-${TARGETARCH} AS provider
ENV CPLUS_INCLUDE_PATH=/usr/local/lib/python3.14/dist-packages/nvidia/cu13/include:/usr/local/lib/python3.14/dist-packages/nvidia/cusparselt/include:/usr/local/lib/python3.14/dist-packages/nvidia/nccl/include
ENV FLASHINFER_JIT_CACHE_PROVIDER_ARCH=${FLASHINFER_JIT_CACHE_PROVIDER_ARCHS} MAX_JOBS=7 FLASHINFER_NVCC_THREADS=1
RUN --mount=type=cache,target=/opt/flashinfer/build/aot-providers,sharing=locked \
    mkdir /out && cd /opt/flashinfer/flashinfer-jit-cache-provider && \
    python3 -c 'import build_backend; build_backend.build_wheel("/out")'

FROM cache-${TARGETARCH} AS cache
RUN mkdir /out && cd /opt/flashinfer/flashinfer-jit-cache && \
    python3 -c 'import build_backend; build_backend.build_wheel("/out")' && \
    cd ../flashinfer-cubin && python3 -c 'import build_backend; build_backend.build_wheel("/out")'

FROM runtime AS marlin
COPY build_marlin.py /build/
COPY src/vllm_bolt36/source_versions.json /build/src/vllm_bolt36/
RUN git init /build/repo && \
    git -C /build/repo fetch --depth 1 https://github.com/askliar/vllm.git a1829ac69e6bc888c89a7770902c320ed5e979de && \
    python3 /build/build_marlin.py stage /build/repo /build/marlin-src && \
    python3 /build/build_marlin.py build /build/marlin-src /opt/bolt36/marlin.so

# Only the SM121 path loads the custom Marlin extension.
FROM runtime AS base-arm64
COPY --from=marlin /opt/bolt36/marlin.so /opt/bolt36/marlin.so
FROM runtime AS base-amd64

FROM base-${TARGETARCH} AS day0
RUN --mount=type=bind,from=provider,source=/out,target=/provider \
    --mount=type=bind,from=cache,source=/out,target=/cache \
    uv pip install --system --no-deps /provider/*.whl /cache/*.whl
ENV VLLM_PLUGINS="" VLLM_DISABLE_SHARED_EXPERTS_STREAM=1
COPY pyproject.toml /opt/bolt36-plugin/
COPY src /opt/bolt36-plugin/src
RUN uv pip install --system --no-deps /opt/bolt36-plugin && \
    python3 -c "import flashinfer.experimental.bolt; assert flashinfer.__git_commit__ == '${FLASHINFER_COMMIT}'; import vllm_bolt36.marlin"
