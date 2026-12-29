# llama-basalt: dunkman/Basalt-Ampere v0.12.0-ampere.1 (sm_86 port of jesdga95/basalt;
# upstream needs a Blackwell main GPU). Base = alhadebe's repackage of the upstream
# Linux release tarball (label io.github.alhadebe.basalt.archive.sha256 =
# a38d2e841b579be35eebb6db79aa1d8c323298afad8f8e53af2cd1be764c5836), pinned by digest.
# Serves a prebuilt .basalt pack (not GGUF): `basalt serve <pack> --alias A --host
# 0.0.0.0 --port 8080 --max-context N --kv int8 --mmap-experts`; /health reports `loaded`.
# HOME=/data holds config/state (base runs as uid 1000).
FROM ghcr.io/alhadebe/basalt-ampere:v0.12.0-ampere.1@sha256:c09ad515ffee0bb437650a218a2a7619449ae22651231619358406e32e2190d2
VOLUME /data
EXPOSE 8080
ENTRYPOINT []
CMD ["basalt", "serve", "--help"]
