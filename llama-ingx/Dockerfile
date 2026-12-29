# llama-ingx: sudoingX/llama.cpp branch qwen4-rtx3060 (one commit on master b580dc116e)
# with CUDA kernels/fusions for Qwen4-35B-A3B on a 12 GB RTX 3060 (experts in RAM,
# MoE cache on the card, MTP draft tuning). Switches come from env.sh of
# sudoingX/qwen4-35b-mtp rtx-3060/, sourced by the llama-server shim.
FROM docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04 AS builder
RUN apt-get update \
    && apt-get install -y --no-install-recommends git cmake build-essential python3 curl \
       ca-certificates libcurl4-openssl-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*
RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs

ARG SOURCE_REF=8326b562193de2755c46e908ac4809fec089aa58
ARG RECIPE_REF=649abf0c5b60149034f8558efc8561bd0c250afc
COPY ui.stub.h /tmp/ui.stub.h
COPY extract_flags.py /tmp/extract_flags.py
RUN git init -q /recipe \
    && git -C /recipe remote add origin https://github.com/sudoingX/qwen4-35b-mtp.git \
    && git -C /recipe fetch --depth 1 origin "$RECIPE_REF" \
    && git -C /recipe checkout -q FETCH_HEAD \
    && test -f /recipe/rtx-3060/env.sh && test -f /recipe/rtx-3060/draft_vocab.txt
WORKDIR /src
RUN git init -q . \
    && git remote add origin https://github.com/sudoingX/llama.cpp.git \
    && git fetch --depth 1 origin "$SOURCE_REF" \
    && git checkout -q FETCH_HEAD \
    && git submodule update --init --recursive --depth 1 \
    && sed -i 's/ llama-ui / /' tools/server/CMakeLists.txt \
    && cp /tmp/ui.stub.h tools/server/ui.h
# GGML_NATIVE=OFF: the NUC i3-8109U lacks the build host's AVX512.
ARG JOBS=4
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_NATIVE=OFF \
    -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/lib64/stubs \
    && cmake --build build --config Release --target llama-server -j"$JOBS" \
    && mkdir -p /etc/llama-engine \
    && LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs /src/build/bin/llama-server --help 2>/dev/null \
       | python3 /tmp/extract_flags.py /etc/llama-engine/flags.toml

FROM docker.io/nvidia/cuda:12.8.1-runtime-ubuntu24.04
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libcurl4 libssl3t64 curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /src/build/bin/llama-server /opt/ingx/bin/llama-server
COPY --from=builder /recipe/rtx-3060/env.sh /recipe/rtx-3060/draft_vocab.txt /opt/ingx/
COPY --from=builder /etc/llama-engine/flags.toml /etc/llama-engine/flags.toml
COPY llama-server.sh /usr/local/bin/llama-server
EXPOSE 8080
ENTRYPOINT []
CMD ["llama-server", "--host", "0.0.0.0", "--port", "8080"]
