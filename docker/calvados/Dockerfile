# CALVADOS: one bead per residue for disordered and multi-domain proteins
# (CALVADOS 2, and CALVADOS 3 for folded domains with an elastic network), on OpenMM.
# Cite: Tesei & Lindorff-Larsen 2022 Open Res Europe 2:94 (CALVADOS 2);
#       Cao et al. 2024 Protein Sci 33:e5172 (CALVADOS 3).
FROM mambaorg/micromamba:1.5.10
LABEL org.opencontainers.image.source="https://github.com/openmols/core" \
      org.opencontainers.image.description="CALVADOS residue-level coarse-grained model on OpenMM for openmols" \
      org.opencontainers.image.licenses="GPL-3.0 AND MIT"
USER root
RUN micromamba install -y -n base -c conda-forge python=3.11 "openmm>=8.2" pdbfixer mdtraj numpy scipy pandas pyyaml biopython matplotlib numba pip git curl \
    && micromamba clean -a -y
ENV PATH="/opt/conda/bin:${PATH}"
RUN pip install --no-cache-dir "git+https://github.com/KULL-Centre/CALVADOS.git" \
    && mkdir -p /opt/calvados && cd /opt/calvados \
    && curl -fsSL https://raw.githubusercontent.com/KULL-Centre/CALVADOS/main/examples/single_MDP/input/residues_CALVADOS3.csv -o residues_CALVADOS3.csv \
    && curl -fsSL https://raw.githubusercontent.com/KULL-Centre/CALVADOS/main/examples/single_IDR/input/residues_CALVADOS2.csv -o residues_CALVADOS2.csv
ENV CALVADOS_RESIDUES="/opt/calvados"
WORKDIR /work
