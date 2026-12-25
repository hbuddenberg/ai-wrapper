# Build Betelgeuse v0.10.1 from source with CUDA QSA host-KV enabled.
# The prebuilt release gates GGML_CUDA_QSA_SELECTOR on CUB_VERSION == 300304, so
# the released binary fails with "BEL_QSA_HOST_MIB requires a CUDA backend with
# tiled QSA support" when using -ctk nvfp4 -ctv nvfp4 --kv-host-mib. Pinning
# CCCL v3.3.4 (CUB 3.3.4 = 300304) enables tiled host-backed NVFP4 KV on SM86.
FROM docker.io/nvidia/cuda:13.0.3-devel-ubuntu24.04 AS builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends git cmake build-essential python3 \
       ca-certificates libcurl4-openssl-dev libssl-dev liburing-dev pkg-config \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs

ARG BEL_REF=2e978aafe3319ac1bcd1f229f055f7f6fd884932
COPY extract_flags.py /tmp/extract_flags.py
# Local fix: output_ids was sized once to the initial n_batch, but enter_prefill_phase()
# raises cparams.n_batch (e.g. 512 -> 1024) for long prompts, so the next batch wrote and
# read past the map (heap corruption with DFlash2, GGML_ASSERT in sampling without it).
# If a BEL_REF bump makes `git apply --check` fail, re-port or drop it if fixed upstream.
COPY patches/output-ids-grow-with-n-batch.patch /tmp/output-ids.patch
RUN git clone --quiet https://github.com/zellige-ai/basinkv /basinkv \
    && git -C /basinkv checkout --quiet b57cbb9e32d259c71356d2ab4ae47db08f2a8854 \
    && test -f /basinkv/LICENSE
WORKDIR /src
RUN git init -q . \
    && git remote add origin https://github.com/Betelgeuse-AI/Betelgeuse.git \
    && git fetch --depth 1 origin "$BEL_REF" \
    && git checkout -q FETCH_HEAD \
    && git submodule update --init --recursive --depth 1 \
    && git apply --check /tmp/output-ids.patch \
    && git apply /tmp/output-ids.patch

RUN cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON \
    -DGGML_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DGGML_CUDA_CCCL_VERSION=v3.3.4 \
    -DBEL_GLIMMER_BASINKV=/basinkv \
    -DGGML_NATIVE=OFF \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/lib64/stubs \
    && cmake --build build --config Release --target bel-server -j"$(nproc)" \
    && mkdir -p /etc/llama-engine \
    && LD_LIBRARY_PATH=/src/build/bin:/usr/local/cuda/lib64/stubs \
       /src/build/bin/bel-server --help 2>/dev/null | python3 /tmp/extract_flags.py /etc/llama-engine/flags.toml

FROM docker.io/nvidia/cuda:13.0.3-runtime-ubuntu24.04
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libcurl4 libssl3t64 liburing2 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /src/build/bin/bel-server /opt/betelgeuse/bin/bel-server
COPY --from=builder /src/build/bin/*.so* /opt/betelgeuse/lib/
COPY --from=builder /etc/llama-engine/flags.toml /etc/llama-engine/flags.toml
RUN ln -sf /opt/betelgeuse/bin/bel-server /usr/local/bin/llama-server
ENV LD_LIBRARY_PATH=/opt/betelgeuse/lib
EXPOSE 8080
ENTRYPOINT []
CMD ["llama-server", "--host", "0.0.0.0", "--port", "8080"]
