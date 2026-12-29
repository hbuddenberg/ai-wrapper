# llama-strata: Niko1221/Strata (engine + Python "Control" server) from the
# upstream image. Needs at run time: --ulimit memlock=-1:-1 --shm-size 2g and a
# /data volume (trunk view + packs prepared on first launch, several GB).
# On 15 GiB RAM run with STRATA_SET="--mmap-experts" (experts mapped, not pinned).
ARG STRATA_TAG=0.2.45-cuda13
FROM ghcr.io/niko1221/strata:${STRATA_TAG}
