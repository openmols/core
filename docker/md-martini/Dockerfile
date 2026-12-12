# Martini 3 coarse-grained systems: martinize2 (vermouth) for proteins, insane
# for membranes and solvent, the GROMACS tools to check the topology, and
# martini_openmm to run Martini on OpenMM. The Martini 3 force-field files come
# from the Martini developers' release.
# Cite: Souza et al. 2021 Nat Methods 18:382 (Martini 3);
#       Kroon et al. 2024 eLife 12:RP90627 (martinize2); Wassenaar et al. 2015 JCTC 11:2144 (insane).
FROM mambaorg/micromamba:1.5.10
LABEL org.opencontainers.image.source="https://github.com/openmols/core" \
      org.opencontainers.image.description="martinize2, insane, martini_openmm, Martini 3 and GROMACS tools for coarse-grained systems in openmols" \
      org.opencontainers.image.licenses="Apache-2.0 AND GPL-2.0 AND GPL-3.0 AND LGPL-2.1 AND MIT"
USER root
RUN micromamba install -y -n base -c conda-forge python=3.11 "openmm>=8.2" pdbfixer mdtraj "gromacs=*=nompi*" numpy scipy networkx pip git curl unzip \
    && micromamba clean -a -y
ENV PATH="/opt/conda/bin:${PATH}"
# insane 1.2 imports pkg_resources, which setuptools 81 dropped.
RUN pip install --no-cache-dir "setuptools<81" vermouth insane "git+https://github.com/maccallumlab/martini_openmm.git"
RUN mkdir -p /opt/martini && cd /opt/martini \
    && curl -fsSL "https://github.com/marrink-lab/martini-forcefields/archive/refs/heads/main.zip" -o m.zip \
    && unzip -q m.zip && rm m.zip \
    && cp -r martini-forcefields-main/martini_forcefields/regular/v3.0.0/gmx_files/. /opt/martini/ \
    && rm -rf martini-forcefields-main && test -f /opt/martini/martini_v3.0.0.itp
ENV MARTINI_ITP="/opt/martini" PYTHONUTF8=1
# GROMACS's activation hook cannot expand `gmx-completion-*.bash` under the
# micromamba entrypoint's `set -ef`, and `set -e` then kills the container
# before the job runs. Turn globbing back on inside the hook.
RUN hook=/opt/conda/etc/conda/activate.d/gromacs_activate.sh \
    && sed -i '1a set +f' "$hook" && grep -q 'set +f' "$hook"
WORKDIR /work
