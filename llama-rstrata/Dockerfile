# llama-rstrata: RustingStudio/RustingStrata, pure-Rust GGUF engine (CUDA via NVRTC,
# kernels compiled at first start and cached in /cache). Models are mmap'd through
# the page cache and the PLE table is read from disk (--ple-rows disk), so it fits
# the 15 GiB host. Prebuilt release binary, pinned by sha256.
FROM docker.io/nvidia/cuda:12.9.1-base-ubuntu24.04
ARG RSTRATA_VERSION=v1.9.1
ARG RSTRATA_SHA256=34d0b4ede304ce5f68183fc4b908d89a8a2f3165d9f3dd4b3ca996224cb22e1c
RUN apt-get update \
    && apt-get install -y --no-install-recommends cuda-nvrtc-12-9 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL -o /usr/local/bin/rustingstrata \
       "https://github.com/RustingStudio/RustingStrata/releases/download/${RSTRATA_VERSION}/rustingstrata-linux-x86_64" \
    && echo "${RSTRATA_SHA256}  /usr/local/bin/rustingstrata" | sha256sum -c - \
    && chmod +x /usr/local/bin/rustingstrata
ENV STRATA_NVRTC=libnvrtc.so.12 XDG_CACHE_HOME=/cache
VOLUME /cache
EXPOSE 8080
ENTRYPOINT []
CMD ["rustingstrata", "serve", "--help"]
