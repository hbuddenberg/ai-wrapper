FROM docker.io/nvidia/cuda:12.4.1-devel-ubuntu22.04 AS builder

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    git cmake build-essential patch ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# CUDA driver stub for the link step (libggml-cuda needs libcuda.so.1).
RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs

WORKDIR /src
RUN git clone --recursive --depth 1 --shallow-submodules https://github.com/rodrigomatta/s2.cpp.git .

RUN cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DS2_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DGGML_NATIVE=OFF \
    -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/lib64/stubs \
    && cmake --build build --target s2 -j"$(nproc)" \
    && mkdir -p /opt/s2-libs \
    && find /src/build -name '*.so*' -exec cp -P {} /opt/s2-libs/ \;

FROM docker.io/nvidia/cuda:12.4.1-runtime-ubuntu22.04

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    python3 python3-pip ffmpeg libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir \
    fastapi \
    "uvicorn[standard]" \
    soundfile \
    numpy

COPY --from=builder /src/build/s2 /usr/local/bin/s2
COPY --from=builder /opt/s2-libs/ /usr/local/lib/
RUN ldconfig

ENV LD_LIBRARY_PATH=/usr/local/lib

WORKDIR /app
COPY server.py /app/server.py

EXPOSE 8080

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
