# All-atom MD systems: OpenMM + openmmforcefields (CHARMM36m, ff19SB, ff14SB,
# OpenFF, GAFF2), PDBFixer, PROPKA via pdb2pqr, ParmEd, RDKit and the GROMACS
# tools (CPU build: only pdb2gmx, grompp and a short minimisation run here).
# CHARMM36m for GROMACS is the official port from the MacKerell lab.
# Cite: Eastman et al. 2024 J Phys Chem B 128:109 (OpenMM 8);
#       Huang et al. 2017 Nat Methods 14:71 (CHARMM36m);
#       Tian et al. 2020 JCTC 16:528 (ff19SB); Boothroyd et al. 2023 JCTC 19:3251 (OpenFF Sage).
FROM mambaorg/micromamba:1.5.10
LABEL org.opencontainers.image.source="https://github.com/openmols/core" \
      org.opencontainers.image.description="OpenMM, openmmforcefields, OpenFF, AmberTools, PDBFixer, PROPKA and GROMACS tools for building MD systems in openmols" \
      org.opencontainers.image.licenses="MIT AND LGPL-2.1 AND GPL-3.0 AND BSD-3-Clause"
USER root
RUN micromamba install -y -n base -c conda-forge python=3.11 "openmm>=8.2" openmmforcefields openff-toolkit ambertools \
        pdbfixer parmed rdkit mdtraj "gromacs=*=nompi*" pdb2pqr propka curl \
    && micromamba clean -a -y
ENV PATH="/opt/conda/bin:${PATH}"
RUN mkdir -p /opt/gmxff && cd /opt/gmxff \
    && curl -fsSL "https://mackerell.umaryland.edu/download.php?filename=CHARMM_ff_params_files/charmm36-jul2022.ff.tgz" -o c36.tgz \
    && tar xzf c36.tgz && rm c36.tgz && test -d charmm36-jul2022.ff
# GROMACS's activation hook cannot expand `gmx-completion-*.bash` under the
# micromamba entrypoint's `set -ef`, and `set -e` then kills the container
# before the job runs. Turn globbing back on inside the hook.
RUN hook=/opt/conda/etc/conda/activate.d/gromacs_activate.sh \
    && sed -i '1a set +f' "$hook" && grep -q 'set +f' "$hook"
ENV GMXLIB="/opt/gmxff" CHARMM_GMX_FF="charmm36-jul2022"
WORKDIR /work
