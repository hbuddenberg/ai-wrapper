# llama-basalt-3060: ildargiv/basalt-3060-12gb (giocom/basalt-3060X2 sm86 base, engine
# 0.6.2, two-stage Dockerfile from the repo, CUDA_ARCH=86, BASALT_MODELS=qwen4exp).
# ptxas needs ~6 GiB/job: build with JOBS=1 on this 15 GiB host (BASALT_LOW_MEMORY_BUILD
# if the fork supports it). Serves its own Q4_K_M-MTP pack (33.65 GiB, not included).
FROM docker.io/nvidia/cuda:13.0.3-devel-ubuntu24.04 AS builder
ARG SOURCE_REF=6b354c3
ARG JOBS=1
RUN apt-get update && apt-get install -y --no-install-recommends git cmake ninja-build build-essential python3 python3-venv curl ca-certificates && rm -rf /var/lib/apt/lists/*
RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs
WORKDIR /src
RUN git clone --depth 1 https://github.com/ildargiv/basalt-3060-12gb.git . && git fetch --depth 1 origin $SOURCE_REF 2>/dev/null || true
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=qwen4exp -DGGML_NATIVE=OFF \
    && cmake --build build -j"$JOBS" --target basalt
FROM docker.io/nvidia/cuda:13.0.3-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 python3 && rm -rf /var/lib/apt/lists/*
COPY --from=builder /src/build/bin/ /opt/basalt3060/bin/
COPY --from=builder /src/configs/ /opt/basalt3060/configs/
ENV PATH=/opt/basalt3060/bin:$PATH HOME=/data
RUN mkdir -p /data
EXPOSE 8080
ENTRYPOINT []
CMD ["basalt", "serve", "--help"]
