# Runs the systems openmols builds: OpenMM and GROMACS with CUDA (CPU fallback),
# martini_openmm for Martini on OpenMM, CALVADOS, and mdtraj to write the
# trajectories the app reads. The GPU needs the NVIDIA container toolkit on the
# host; without it everything runs on the CPU. CUDA 12.9 (GROMACS 2025.3+ builds)
# needs an NVIDIA driver of 525 or newer.
# Cite: Eastman et al. 2024 J Phys Chem B 128:109 (OpenMM 8);
#       Abraham et al. 2015 SoftwareX 1:19 (GROMACS).
FROM mambaorg/micromamba:1.5.10
LABEL org.opencontainers.image.source="https://github.com/openmols/core" \
      org.opencontainers.image.description="OpenMM and GROMACS with CUDA, martini_openmm, CALVADOS and mdtraj to run MD systems for openmols" \
      org.opencontainers.image.licenses="MIT AND LGPL-2.1 AND GPL-3.0 AND BSD-3-Clause"
USER root
ENV CONDA_OVERRIDE_CUDA="12.9"
RUN micromamba install -y -n base -c conda-forge python=3.11 "openmm>=8.2" "cuda-version=12.9" "gromacs=*=nompi_cuda*" \
        mdtraj parmed numpy scipy pandas pyyaml biopython numba pip git curl \
    && micromamba clean -a -y
ENV PATH="/opt/conda/bin:${PATH}"
RUN pip install --no-cache-dir "git+https://github.com/maccallumlab/martini_openmm.git" "git+https://github.com/KULL-Centre/CALVADOS.git"
# CHARMM36m for GROMACS: the topologies pdb2gmx wrote include it from here.
RUN mkdir -p /opt/gmxff && cd /opt/gmxff \
    && curl -fsSL "https://mackerell.umaryland.edu/download.php?filename=CHARMM_ff_params_files/charmm36-jul2022.ff.tgz" -o c36.tgz \
    && tar xzf c36.tgz && rm c36.tgz && test -d charmm36-jul2022.ff
# The micromamba entrypoint activates the environment under `set -ef`, and with
# globbing off GROMACS's activation hook cannot expand `gmx-completion-*.bash`;
# `set -e` then kills the container before the job runs. Turn globbing back on
# inside the hook.
RUN hook=/opt/conda/etc/conda/activate.d/gromacs_activate.sh \
    && sed -i '1a set +f' "$hook" && grep -q 'set +f' "$hook"
ENV GMXLIB="/opt/gmxff" PYTHONUTF8=1
WORKDIR /work
