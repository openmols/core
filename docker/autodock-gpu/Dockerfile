# AutoDock-GPU: AutoDock4's scoring function on the GPU, with the same Meeko and
# AutoGrid preparation as the CPU image. Everything a docking job needs is here, so
# one container prepares the receptor, writes the grid maps and docks.
#
# AutoDock-GPU is not published on conda-forge or bioconda, so it is built from
# source against the CUDA toolkit in a first stage and only the binary is kept.
# The GPU needs the NVIDIA container toolkit on the host (WSL 2 on Windows);
# without it `docker run --gpus all` refuses and the job never starts, so the app
# checks with jobs::gpu::detect first.
#
# Cite: Santos-Martins et al. 2021 J Chem Theory Comput 17:1060 (AutoDock-GPU);
#       Morris et al. 2009 J Comput Chem 30:2785 (AutoDock4); Meeko (Forli lab).

FROM mambaorg/micromamba:1.5.10 AS build
USER root
# nvcc drives the host compiler, which must be C++17 (GCC >= 9).
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
# The CUDA toolkit from conda-forge, so no second multi-gigabyte base image is pulled.
# cuda-driver-dev is only here for the stub libcuda the configure step links against.
RUN micromamba install -y -n base -c conda-forge \
        cuda-nvcc=12.6 cuda-cudart-dev=12.6 cuda-driver-dev=12.6 libcurand-dev make \
    && micromamba clean -a -y
ENV PATH="/opt/conda/bin:${PATH}"
# test_cuda.sh compiles a probe with `-lcuda`, which resolves against the driver stub.
# The stub exists for linking only and is never copied into the final image: at run
# time the real driver comes from the host through the container toolkit.
RUN ln -sf /opt/conda/targets/x86_64-linux/lib/stubs/libcuda.so /opt/conda/lib/libcuda.so

ARG ADGPU_VERSION=v1.6
RUN git clone --depth 1 --branch ${ADGPU_VERSION} https://github.com/ccsb-scripps/AutoDock-GPU.git /src
WORKDIR /src
ENV GPU_INCLUDE_PATH=/opt/conda/targets/x86_64-linux/include \
    GPU_LIBRARY_PATH=/opt/conda/lib
# The kernels are compiled for each architecture by name — the Makefile emits no PTX,
# so a card outside this list cannot run the binary. Turing (75), Ampere (80, 86),
# Ada (89) and Hopper (90) cover every NVIDIA card from 2018 on.
# NUMWI is the work group size. The app runs the 128 build, which suits every card
# listed above; the 64 build is kept beside it because it is faster for very small
# ligands with many runs, and benchmarking the two needs both in one image.
RUN make DEVICE=CUDA NUMWI=128 TARGETS="75 80 86 89 90" \
    && make DEVICE=CUDA NUMWI=64 TARGETS="75 80 86 89 90" \
    && test -x bin/autodock_gpu_128wi && test -x bin/autodock_gpu_64wi

FROM mambaorg/micromamba:1.5.10
LABEL org.opencontainers.image.source="https://github.com/openmols/core" \
      org.opencontainers.image.description="AutoDock-GPU with Meeko, AutoGrid and RDKit for openmols" \
      org.opencontainers.image.licenses="Apache-2.0 AND GPL-2.0 AND LGPL-2.1 AND BSD-3-Clause"
USER root
# The same preparation as the CPU image (so a GPU job is a drop-in replacement for an
# AutoDock4 one), plus the CUDA runtime libraries the binary needs.
RUN micromamba install -y -n base -c conda-forge -c bioconda \
        python=3.11 vina autodock autogrid meeko rdkit openbabel numpy scipy \
        cuda-cudart=12.6 libcurand \
    && micromamba clean -a -y
ENV PATH="/opt/conda/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/conda/lib"
COPY --from=build /src/bin/autodock_gpu_128wi /src/bin/autodock_gpu_64wi /src/bin/adgpu_analysis /opt/conda/bin/
WORKDIR /work
