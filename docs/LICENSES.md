# Licences

openmols itself is Apache-2.0 ([LICENSE](../LICENSE)).

## Tools openmols runs

Each tool runs as a separate process inside a Docker container. openmols does not link
against them or ship their code.

| Tool | Licence | How it gets into the image |
| --- | --- | --- |
| [AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina) | Apache-2.0 | conda-forge `vina` |
| [AutoDock4 / AutoGrid](https://autodock.scripps.edu/) | GPL-2.0 | bioconda `autodock`, `autogrid` |
| [Meeko](https://github.com/forlilab/Meeko) | LGPL-2.1 | conda-forge `meeko` |
| [RDKit](https://www.rdkit.org/) | BSD-3-Clause | conda-forge `rdkit` |
| [Open Babel](https://openbabel.org/) | GPL-2.0 | conda-forge `openbabel` |
| [pyKVFinder](https://github.com/LBC-LNBio/pyKVFinder) | GPL-3.0 | `docker/pykvfinder/Dockerfile` (pip) |
| [Rosetta](https://rosettacommons.org/) (RosettaDock, InterfaceAnalyzer) | **Non-commercial** licence; commercial use needs a paid licence | pulled by each user from RosettaCommons' own image `rosettacommons/rosetta`, never published by openmols: see below |
| [FRODOCK](https://github.com/chaconlab/FRODOCK) | GPL-2.0-or-later notices in about half the sources; none in the core docking code; no top-level `LICENSE` | image published to ghcr.io while we wait for the authors to confirm: see below |

### Where the images come from

The pyKVFinder and AutoDock images are built by CI from the Dockerfiles in `docker/` and
published to the GitHub Container Registry (`ghcr.io/openmols/pykvfinder`,
`ghcr.io/openmols/autodock`), so users download them instead of building for several minutes.
If a pull fails the app builds the same image locally from the Dockerfile it carries.

Publishing those images distributes GPL software (AutoDock4, Open Babel, pyKVFinder) in
binary form. Each image's `org.opencontainers.image.licenses` and `.source` labels say so and
point here. The exact package versions are the ones the Dockerfile installs; their source
code is available from the upstream projects and the conda-forge / bioconda package recipes
linked above. Anyone redistributing the images should keep this notice with them.

FRODOCK is a special case (see below).

### Rosetta

Rosetta is free for academic and non-commercial use. Commercial use, **including fee-for-service
work by academic groups**, needs a paid licence from the University of Washington
(<https://els2.comotion.uw.edu/product/rosetta>, license@uw.edu). The terms are at
<https://github.com/RosettaCommons/rosetta/blob/main/LICENSE.md>.

openmols does not contain, build or republish Rosetta. The first time you start a docking run that
uses it, the app shows the licence summary and asks you to accept it; only then does it run
`docker pull rosettacommons/rosetta:serial-420` (about 2 GB, pinned to a weekly release so results can
be reproduced). The acceptance is stored in your own settings. The assistant cannot accept it for you.

Other RosettaCommons images are open source and are not used yet: Foundry (RFdiffusion3, RoseTTAFold3,
ProteinMPNN; BSD-3-Clause), ProteinMPNN and LigandMPNN (MIT), RFdiffusion (BSD). AlphaRED, PiCAP and
PatchMAN include Rosetta or PyRosetta and would need the same acceptance.

### FRODOCK

FRODOCK is public on GitHub (<https://github.com/chaconlab/FRODOCK>), but the repository has no
top-level `LICENSE` file. Reading the sources (as of this writing):

- about half the source files (the libraries `libvolume`, `libfrm`, parts of `libpdb`, and
  others) carry **GPL-2.0-or-later** notices, and the bundled TCLAP library carries its own
  permissive notice;
- the core docking programs and libraries (`frodock`, `libfrodock`, `libprotprot`, `libbessel`,
  `frodockcluster`, ...) carry **no licence notice**;
- the bundled `bin/soap.bin` scoring potential has no stated terms.

The intent looks like GPL, but the core files have no explicit grant. We have asked the authors
to confirm the terms (ideally by adding a `LICENSE` file):
<https://github.com/chaconlab/FRODOCK/issues/1>.

- The image `ghcr.io/openmols/frodock` is published by the `frodock` job in
  `.github/workflows/containers.yml`, behind the repository variable `PUBLISH_FRODOCK`.
  It contains FRODOCK's full source tree (`/opt/frodock`), and its licence label is
  `NOASSERTION` because the authors have not stated one.
- **If the authors object, or say no**, we take the image down: set `PUBLISH_FRODOCK` to
  `false`, delete the `frodock` package on GitHub, and update this page.
- Users who prefer to build it themselves can point **Settings -> Tools** at their own copy.

Check the authors' terms before using FRODOCK commercially.

## Please cite what you use

- Eberhardt et al., *J. Chem. Inf. Model.* 61, 3891 (2021), AutoDock Vina 1.2.
- Morris et al., *J. Comput. Chem.* 30, 2785 (2009), AutoDock4.
- Meeko, Forli lab (covalent docking uses its tethered method).
- Gray et al., *J. Mol. Biol.* 331, 281 (2003), and Marze et al., *Bioinformatics* 34, 3461 (2018), RosettaDock.
- Chaudhury and Gray, *J. Mol. Biol.* 381, 1068 (2008), ensemble docking.
- Garzón et al., *Bioinformatics* 25, 2544 (2009), and Ramírez-Aportela et al., *Bioinformatics* 32, 2386 (2016), FRODOCK.
- Karatzas, Brotzakis and Sarimveis, *J. Chem. Theory Comput.* (2025), the ensemble pocket protocol the pocket workflow follows.

## Example data

`assets/1hsg.pdb` is the Protein Data Bank entry 1HSG (HIV-1 protease with indinavir).
PDB data are available under CC0.

## Dependencies

Rust dependencies are listed in `Cargo.lock`. The GUI uses
[GPUI](https://www.gpui.rs/) and `gpui-component` (Apache-2.0).
Run `cargo install cargo-license && cargo license` for the full list.
