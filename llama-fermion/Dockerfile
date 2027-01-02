# llama-fermion: Fermion Research official serving runtime ("phonon", pip package
# fermion-research) for Neutrino-2 (fv51 weights, looped MoE 26.4B/3.4B active).
# Licences: the Neutrino-2 weights are under the Fermion Community License 1.1
# (free for personal non-commercial use; attribution "Powered by Neutrino, Fermion
# Research"; no distillation). The NVIDIA serving runtime inside the wheel is
# proprietary and "governed only by its own terms" (only the CLI is open source).
# This image contains no weights: mount them read-only at /models (e.g.
# /models/neutrino-2 with neutrino-2-server.weights + tokenizer/config/manifest/
# chat template). HOME=/data is a writable volume for ~/.fermion caches.
# fermion-research[cuda]==0.3.46 and its dependencies are installed from
# requirements.txt with --require-hashes (resolved for CPython 3.12 / linux x86_64);
# the wheels bundle cuBLAS + NVRTC, so nothing is downloaded at start.
FROM docker.io/nvidia/cuda:12.9.1-runtime-ubuntu24.04
COPY requirements.txt /tmp/requirements.txt
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/fermion \
    && /opt/fermion/bin/pip install --no-cache-dir --require-hashes -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && mkdir -p /data /models \
    && chown 1000:1000 /data
ENV PATH=/opt/fermion/bin:$PATH HOME=/data
USER 1000:1000
WORKDIR /data
VOLUME /data
EXPOSE 8080
ENTRYPOINT []
CMD ["fermion", "serve", "--help"]
