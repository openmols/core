//! Building molecular-dynamics systems: proteins, ligands, water, ions and
//! membranes, at all-atom or coarse-grained resolution, for GROMACS or OpenMM.
//!
//! The app writes a [`SystemSpec`] as `spec.json` into the job folder with the
//! input files beside it; a script in the image named by [`SystemSpec::image`]
//! reads it and writes the system into the same folder. [`SystemSpec::check`]
//! refuses combinations that cannot work, with the reason, before any
//! container starts, and returns the warnings worth showing.

use crate::{Licence, ToolImage};
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

pub const TOOL: &str = "mdbuild";
pub const SPEC_FILE: &str = "spec.json";
/// Written by every builder: what was built and what to know about it.
pub const SUMMARY_FILE: &str = "summary.json";
/// Written on failure, in words for the user.
pub const ERROR_FILE: &str = "error.txt";
/// The folder of the finished system, inside the job folder.
pub const OUTPUT_DIR: &str = "system";

pub const SCRIPT_ALL_ATOM: &str = include_str!("md_build.py");
pub const SCRIPT_MARTINI: &str = include_str!("md_martini.py");
pub const SCRIPT_CALVADOS: &str = include_str!("md_calvados.py");
pub const SCRIPT_RUN: &str = include_str!("md_run.py");
/// Helpers shared by the scripts (file names, summary, errors).
pub const SCRIPT_COMMON: &str = include_str!("md_common.py");

pub const MD_BUILD: ToolImage = ToolImage {
    tool: "md-build",
    label: "MD builder (all-atom)",
    tag: "openmols/md-build:1",
    registry: Some("ghcr.io/openmols/md-build:1"),
    dockerfile: include_str!("../../../docker/md-build/Dockerfile"),
    gpu: false,
    gpu_only: false,
    platform: Some("linux/amd64"),
    licence: None,
    download_mb: Some(1200),
    needs_context: false,
    description: "All-atom systems with OpenMM, openmmforcefields, OpenFF, AmberTools, PDBFixer, PROPKA and GROMACS tools (MIT / LGPL / GPL)",
};

pub const MD_MARTINI: ToolImage = ToolImage {
    tool: "md-martini",
    label: "MD builder (Martini 3)",
    tag: "openmols/md-martini:1",
    registry: Some("ghcr.io/openmols/md-martini:1"),
    dockerfile: include_str!("../../../docker/md-martini/Dockerfile"),
    gpu: false,
    gpu_only: false,
    platform: Some("linux/amd64"),
    licence: None,
    download_mb: Some(400),
    needs_context: false,
    description: "Martini 3 coarse-grained systems with martinize2, insane and GROMACS tools (Apache-2.0 / GPL-2.0 / LGPL-2.1)",
};

pub const CALVADOS: ToolImage = ToolImage {
    tool: "calvados",
    label: "CALVADOS",
    tag: "openmols/calvados:1",
    registry: Some("ghcr.io/openmols/calvados:1"),
    dockerfile: include_str!("../../../docker/calvados/Dockerfile"),
    gpu: false,
    gpu_only: false,
    platform: Some("linux/amd64"),
    licence: None,
    download_mb: Some(500),
    needs_context: false,
    description: "CALVADOS residue-level model for disordered and multi-domain proteins, on OpenMM (GPL-3.0)",
};

/// Runs the systems: GROMACS and OpenMM with CUDA.
pub const MD_RUN: ToolImage = ToolImage {
    tool: "md-run",
    label: "MD engines (GPU)",
    tag: "openmols/md-run:1",
    registry: Some("ghcr.io/openmols/md-run:1"),
    dockerfile: include_str!("../../../docker/md-run/Dockerfile"),
    gpu: true,
    gpu_only: false,
    platform: Some("linux/amd64"),
    licence: None,
    download_mb: Some(2500),
    needs_context: false,
    description: "GROMACS and OpenMM with CUDA, to run the systems openmols builds (LGPL-2.1 / MIT)",
};

/// CGenFF parameters come only from the user's own licensed program.
pub const CGENFF_LICENCE: Licence = Licence {
    key: "cgenff",
    name: "CGenFF program licence (SilcsBio)",
    summary: "The CGenFF program that assigns CHARMM parameters to small molecules is licensed by SilcsBio. \
              openmols never downloads it: give it the .str file CGenFF wrote for your ligand.",
    url: "https://cgenff.com",
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Resolution {
    #[default]
    AllAtom,
    Martini3,
    Calvados,
}

impl Resolution {
    pub fn name(self) -> &'static str {
        match self {
            Resolution::AllAtom => "all-atom",
            Resolution::Martini3 => "Martini 3",
            Resolution::Calvados => "CALVADOS",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Engine {
    #[default]
    Gromacs,
    Openmm,
}

impl Engine {
    pub fn name(self) -> &'static str {
        match self {
            Engine::Gromacs => "GROMACS",
            Engine::Openmm => "OpenMM",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ProteinFf {
    #[default]
    Charmm36m,
    Amber19sb,
    Amber14sb,
}

impl ProteinFf {
    /// The water model the force field was made with.
    pub fn native_water(self) -> Water {
        match self {
            ProteinFf::Charmm36m => Water::Tip3pCharmm,
            ProteinFf::Amber19sb => Water::Opc,
            ProteinFf::Amber14sb => Water::Tip3p,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ProteinFf::Charmm36m => "CHARMM36m",
            ProteinFf::Amber19sb => "AMBER ff19SB",
            ProteinFf::Amber14sb => "AMBER ff14SB",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Water {
    Tip3p,
    /// CHARMM's TIP3P, with Lennard-Jones on hydrogens.
    Tip3pCharmm,
    Opc,
    Tip4pEw,
    Spce,
}

impl Water {
    pub fn name(self) -> &'static str {
        match self {
            Water::Tip3p => "TIP3P",
            Water::Tip3pCharmm => "TIP3P (CHARMM)",
            Water::Opc => "OPC",
            Water::Tip4pEw => "TIP4P-Ew",
            Water::Spce => "SPC/E",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LigandFf {
    /// OpenFF Sage (SMIRNOFF).
    #[default]
    Openff,
    Gaff2,
    Espaloma,
    /// From a CGenFF `.str` the user supplies.
    Cgenff,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BoxShape {
    Cubic,
    /// About 71% of the cube's volume for the same padding: fewer waters.
    #[default]
    Dodecahedron,
    Octahedron,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Protonation {
    /// OpenMM's rules at the given pH (standard pKa values).
    #[default]
    Standard,
    /// PROPKA's pKa estimates for this structure (pdb2pqr).
    Propka,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FillMissing {
    /// Missing atoms only; gaps in the chain stay gaps (capped).
    Atoms,
    /// Also rebuild missing loops inside the chain.
    #[default]
    InternalLoops,
    /// Also rebuild missing termini. Long disordered tails built this way are
    /// extended, not realistic: an AlphaFold model is usually better.
    Everything,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CgProteinModel {
    /// Elastic network keeping the folded structure.
    #[default]
    ElasticNetwork,
    /// GoMartini contact-map model: folded, but able to flex.
    Go,
    /// No structure bias: for wholly disordered chains.
    None,
}

/// What one input is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Component {
    /// A protein (or several chains), as a PDB file in the job folder.
    Protein {
        name: String,
        file: String,
        /// Per-residue confidence in the B-factor column (AlphaFold): used by
        /// CALVADOS and Go models to tell folded domains from disordered parts.
        #[serde(default)]
        plddt: bool,
    },
    /// A small molecule as an SDF with bond orders and hydrogens, or a PDB
    /// with `smiles` giving the bond orders.
    Ligand {
        name: String,
        file: String,
        #[serde(default)]
        smiles: Option<String>,
        /// A CGenFF `.str` the user supplied, for `LigandFf::Cgenff`.
        #[serde(default)]
        cgenff: Option<String>,
        /// Martini 3 topology (`.itp`) and mapping the user supplied.
        #[serde(default)]
        martini_itp: Option<String>,
    },
}

impl Component {
    pub fn name(&self) -> &str {
        match self {
            Component::Protein { name, .. } | Component::Ligand { name, .. } => name,
        }
    }

    pub fn is_ligand(&self) -> bool {
        matches!(self, Component::Ligand { .. })
    }
}

/// Lipids and how many of each, per leaflet ratio.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Membrane {
    /// `[("POPC", 7.0), ("POPE", 3.0)]`.
    pub lipids: Vec<(String, f32)>,
    /// Edge of the square patch, nm. `None`: the protein plus padding.
    #[serde(default)]
    pub size_nm: Option<f32>,
    /// How the protein sits: across the membrane (aligned on z, as in OPM),
    /// or on its surface (peripheral).
    #[serde(default)]
    pub placement: Placement,
    /// Anchor a protein's C-terminal glycine to a lipid head, as LC3/GABARAP
    /// are to phosphatidylethanolamine once lipidated (LC3-II).
    #[serde(default)]
    pub anchor: Option<LipidAnchor>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Placement {
    #[default]
    Transmembrane,
    Peripheral,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LipidAnchor {
    /// The protein component anchored.
    pub protein: String,
    /// Its C-terminal residue number (Gly120 for LC3B once processed).
    pub residue: i64,
    /// `POPE` (phosphatidylethanolamine; LC3-II) or `POPS`.
    pub lipid: String,
}

/// CALVADOS settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalvadosOptions {
    pub temperature_k: f32,
    pub ionic_strength_molar: f32,
    pub ph: f32,
    /// How folded domains are found and restrained (CALVADOS 3).
    pub domains: DomainSource,
    /// pLDDT above which a residue counts as folded.
    pub plddt_cutoff: f32,
}

impl Default for CalvadosOptions {
    fn default() -> Self {
        Self { temperature_k: 293.0, ionic_strength_molar: 0.15, ph: 7.0, domains: DomainSource::default(), plddt_cutoff: 70.0 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DomainSource {
    /// From pLDDT in the B-factor column (AlphaFold models).
    #[default]
    Plddt,
    /// From secondary structure (DSSP).
    SecondaryStructure,
    /// Residue ranges given by the user, e.g. `[[1, 120]]`.
    Ranges(Vec<(i64, i64)>),
    /// Fully disordered: no restraints.
    None,
}

/// Everything about the system to build.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SystemSpec {
    pub name: String,
    pub components: Vec<Component>,
    pub resolution: Resolution,
    pub engine: Engine,
    pub protein_ff: ProteinFf,
    /// `None`: the protein force field's own.
    pub water: Option<Water>,
    pub ligand_ff: LigandFf,
    /// Mix CHARMM36m protein with AMBER-family ligand parameters anyway.
    pub allow_mixed: bool,
    pub box_shape: BoxShape,
    /// Smallest distance from the solute to the box edge, nm.
    pub padding_nm: f32,
    pub salt_molar: f32,
    pub ph: f32,
    pub protonation: Protonation,
    pub fill_missing: FillMissing,
    /// Crystal waters kept from the inputs.
    pub keep_crystal_water: bool,
    pub membrane: Option<Membrane>,
    pub cg_protein: CgProteinModel,
    pub calvados: CalvadosOptions,
    /// Steps of energy minimisation run to check the system.
    pub check_steps: u32,
}

impl Default for SystemSpec {
    fn default() -> Self {
        Self {
            name: "system".into(),
            components: Vec::new(),
            resolution: Resolution::AllAtom,
            engine: Engine::Gromacs,
            protein_ff: ProteinFf::Charmm36m,
            water: None,
            ligand_ff: LigandFf::Openff,
            allow_mixed: false,
            box_shape: BoxShape::Dodecahedron,
            padding_nm: 1.2,
            salt_molar: 0.15,
            ph: 7.0,
            protonation: Protonation::Standard,
            fill_missing: FillMissing::InternalLoops,
            keep_crystal_water: false,
            membrane: None,
            cg_protein: CgProteinModel::ElasticNetwork,
            calvados: CalvadosOptions::default(),
            check_steps: 500,
        }
    }
}

/// Lipids each route can build.
/// Those OpenMM's Modeller.addMembrane can build (one lipid per membrane).
pub const AA_LIPIDS: &[&str] = &["POPC", "POPE", "DOPC", "DPPC", "DMPC", "DLPC", "DLPE"];
/// Those in the Martini 3.0.0 phospholipid release (no sterols or PIPs there yet).
/// In Martini, DLPC/DLPE stand for both C12 and C14 tails (DMPC maps onto DLPC).
pub const MARTINI_LIPIDS: &[&str] = &["POPC", "POPE", "POPS", "POPG", "POPA", "DOPC", "DOPE", "DOPS", "DOPG", "DPPC", "DPPE", "DLPC", "DLPE"];

impl SystemSpec {
    pub fn water_model(&self) -> Water {
        self.water.unwrap_or(self.protein_ff.native_water())
    }

    /// The image that builds this system.
    pub fn image(&self) -> ToolImage {
        match self.resolution {
            Resolution::AllAtom => MD_BUILD,
            Resolution::Martini3 => MD_MARTINI,
            Resolution::Calvados => CALVADOS,
        }
    }

    /// The script that builds it, and its file name in the job folder.
    pub fn script(&self) -> (&'static str, &'static str) {
        match self.resolution {
            Resolution::AllAtom => ("md_build.py", SCRIPT_ALL_ATOM),
            Resolution::Martini3 => ("md_martini.py", SCRIPT_MARTINI),
            Resolution::Calvados => ("md_calvados.py", SCRIPT_CALVADOS),
        }
    }

    pub fn command(&self) -> String {
        format!("python {} {SPEC_FILE}", self.script().0)
    }

    /// Refuse what cannot be built; return what the user should know.
    pub fn check(&self) -> Result<Vec<String>> {
        let mut warnings = Vec::new();
        ensure!(!self.components.is_empty(), "nothing to build: add at least one protein or molecule");
        let proteins = self.components.iter().filter(|c| !c.is_ligand()).count();
        let ligands: Vec<&Component> = self.components.iter().filter(|c| c.is_ligand()).collect();
        let mut names: Vec<&str> = self.components.iter().map(Component::name).collect();
        names.sort();
        ensure!(names.windows(2).all(|w| w[0] != w[1]), "two inputs share a name: rename one");
        ensure!((0.5..=5.0).contains(&self.padding_nm), "padding must be between 0.5 and 5 nm, not {}", self.padding_nm);
        ensure!((0.0..=2.0).contains(&self.salt_molar), "salt must be between 0 and 2 M, not {}", self.salt_molar);
        ensure!((0.0..=14.0).contains(&self.ph), "pH must be between 0 and 14, not {}", self.ph);
        ensure!(self.check_steps <= 50_000, "check_steps is at most 50000");
        if self.padding_nm < 1.0 {
            warnings.push(format!("padding {:.1} nm is thin: with a 1.0-1.2 nm cut-off a protein can meet its own image", self.padding_nm));
        }

        match self.resolution {
            Resolution::AllAtom => {
                let water = self.water_model();
                if water != self.protein_ff.native_water() {
                    warnings.push(format!(
                        "{} was parameterised with {:?} water, not {water:?}: fine for testing, but not the validated combination",
                        self.protein_ff.name(),
                        self.protein_ff.native_water()
                    ));
                }
                if water == Water::Tip3pCharmm && self.protein_ff != ProteinFf::Charmm36m {
                    bail!("CHARMM's TIP3P belongs with CHARMM36m; use TIP3P or OPC with AMBER");
                }
                if self.engine == Engine::Gromacs {
                    // AMBER systems reach GROMACS through ParmEd, which keys CMAP grids by atom
                    // type (ff19SB's 13 residue-specific grids collapse into one) and drops
                    // four-site water's virtual site. Both were seen on 1UGM.
                    ensure!(
                        self.protein_ff != ProteinFf::Amber19sb,
                        "ff19SB's residue-specific CMAP terms do not survive conversion to GROMACS: use the OpenMM engine for ff19SB, \
                         or ff14SB / CHARMM36m for GROMACS"
                    );
                    ensure!(
                        !matches!(water, Water::Opc | Water::Tip4pEw),
                        "four-site water ({water:?}) is not written for GROMACS here: use the OpenMM engine, or a three-site water"
                    );
                    if self.protein_ff == ProteinFf::Charmm36m {
                        ensure!(
                            self.membrane.is_none(),
                            "CHARMM36m membranes are built for OpenMM here: choose the OpenMM engine, or AMBER Lipid21 for GROMACS"
                        );
                        ensure!(
                            matches!(water, Water::Tip3pCharmm | Water::Tip3p),
                            "with GROMACS, CHARMM36m is built with CHARMM's TIP3P"
                        );
                    }
                }
                if !ligands.is_empty() {
                    match (self.protein_ff, self.ligand_ff) {
                        (ProteinFf::Charmm36m, LigandFf::Cgenff) => {}
                        (ProteinFf::Charmm36m, _) if !self.allow_mixed => bail!(
                            "CHARMM36m with ligands needs CGenFF parameters (from your licensed CGenFF, as a .str file per ligand). \
                             Use AMBER ff19SB or ff14SB with OpenFF or GAFF2, or allow mixing CHARMM36m with {:?} (not a validated combination)",
                            self.ligand_ff
                        ),
                        (ProteinFf::Charmm36m, f) => {
                            warnings.push(format!("CHARMM36m protein with {f:?} ligands mixes force-field families: use for exploration, not production"))
                        }
                        (_, LigandFf::Cgenff) => bail!("CGenFF ligands belong with CHARMM36m, not {}", self.protein_ff.name()),
                        _ => {}
                    }
                    if self.ligand_ff == LigandFf::Cgenff {
                        for l in &ligands {
                            if let Component::Ligand { name, cgenff: None, .. } = l {
                                bail!("{name} has no CGenFF .str file: run your CGenFF on it and give the file");
                            }
                        }
                        bail!("reading CGenFF .str files is not built yet: use AMBER with OpenFF or GAFF2, or allow mixing CHARMM36m with OpenFF");
                    }
                    ensure!(
                        self.ligand_ff != LigandFf::Espaloma,
                        "Espaloma needs PyTorch, which the builder image leaves out to stay small: use OpenFF or GAFF2"
                    );
                    for l in &ligands {
                        if let Component::Ligand { name, file, smiles: None, .. } = l
                            && !file.to_lowercase().ends_with(".sdf")
                        {
                            bail!("{name} is a PDB residue without bond orders: give its SMILES (or its PDB ligand code) so the bonds can be assigned");
                        }
                    }
                }
                if let Some(m) = &self.membrane {
                    check_lipids(m, AA_LIPIDS)?;
                    ensure!(
                        m.lipids.len() == 1,
                        "all-atom membranes are one lipid in this version ({}); build mixed membranes in Martini 3",
                        AA_LIPIDS.join(", ")
                    );
                }
                if self.protonation == Protonation::Propka && self.ph != 7.0 {
                    warnings.push("PROPKA's estimates are approximate; check histidines near the binding site by hand".into());
                }
            }
            Resolution::Martini3 => {
                if self.engine == Engine::Openmm {
                    warnings.push("OpenMM runs Martini through martini_openmm; GROMACS is the reference engine for Martini 3".into());
                }
                for l in &ligands {
                    if let Component::Ligand { name, martini_itp: None, .. } = l {
                        bail!(
                            "{name} has no Martini 3 model: give its .itp (from the Martini small-molecule database or your own mapping). \
                             Automatic mapping of new molecules is not reliable enough to build on"
                        );
                    }
                }
                if let Some(m) = &self.membrane {
                    check_lipids(m, MARTINI_LIPIDS)?;
                }
                if self.cg_protein == CgProteinModel::None && proteins > 0 {
                    warnings.push("no elastic network or Go model: folded domains will unfold in Martini 3".into());
                }
                if self.protonation == Protonation::Propka {
                    warnings.push("Martini 3 uses fixed charges per bead: PROPKA is not used".into());
                }
            }
            Resolution::Calvados => {
                ensure!(ligands.is_empty(), "CALVADOS models proteins one bead per residue: it has no small molecules. Use Martini 3 or all-atom");
                ensure!(self.membrane.is_none(), "CALVADOS has no lipids: use Martini 3 or all-atom for a membrane");
                ensure!(self.engine == Engine::Openmm, "CALVADOS runs on OpenMM only");
                let c = &self.calvados;
                ensure!((250.0..=400.0).contains(&c.temperature_k), "temperature must be 250-400 K");
                ensure!((0.0..=1.0).contains(&c.ionic_strength_molar), "CALVADOS ionic strength must be 0-1 M");
                if c.domains == DomainSource::Plddt {
                    let without: Vec<&str> = self
                        .components
                        .iter()
                        .filter_map(|c| match c {
                            Component::Protein { name, plddt: false, .. } => Some(name.as_str()),
                            _ => None,
                        })
                        .collect();
                    ensure!(
                        without.is_empty(),
                        "{} has no pLDDT (not an AlphaFold model): define domains from secondary structure or by residue ranges",
                        without.join(", ")
                    );
                }
            }
        }
        if let Some(anchor) = self.membrane.as_ref().and_then(|m| m.anchor.as_ref()) {
            ensure!(
                self.components.iter().any(|c| !c.is_ligand() && c.name() == anchor.protein),
                "the anchored protein '{}' is not among the inputs",
                anchor.protein
            );
            ensure!(matches!(anchor.lipid.as_str(), "POPE" | "POPS" | "DOPE"), "a C-terminal glycine is anchored to PE or PS, not {}", anchor.lipid);
            bail!(
                "anchoring {} to {} (the LC3-II Gly-PE amide) is not built yet: it needs parameters for that link. \
                 For now place {} on the membrane as peripheral, without the anchor",
                anchor.protein,
                anchor.lipid,
                anchor.protein
            );
        }
        Ok(warnings)
    }
}

fn check_lipids(m: &Membrane, known: &[&str]) -> Result<()> {
    ensure!(!m.lipids.is_empty(), "a membrane needs at least one lipid");
    for (lipid, ratio) in &m.lipids {
        ensure!(known.contains(&lipid.as_str()), "{lipid} is not available here; choose from {}", known.join(", "));
        ensure!(*ratio > 0.0, "{lipid}: the ratio must be positive");
    }
    if let Some(s) = m.size_nm {
        ensure!((4.0..=40.0).contains(&s), "membrane size must be 4-40 nm, not {s}");
    }
    Ok(())
}

/// What a finished build reports (`summary.json`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    pub atoms: u64,
    #[serde(default)]
    pub waters: u64,
    #[serde(default)]
    pub ions: std::collections::BTreeMap<String, u64>,
    #[serde(default)]
    pub lipids: std::collections::BTreeMap<String, u64>,
    /// Charge of the solute before ions were added.
    #[serde(default)]
    pub solute_charge: f64,
    /// Box vectors' lengths, nm.
    #[serde(default)]
    pub box_nm: [f64; 3],
    /// Force fields actually used, file by file.
    #[serde(default)]
    pub force_fields: Vec<String>,
    /// Potential energy after the check minimisation, kJ/mol.
    #[serde(default)]
    pub energy_kj: Option<f64>,
    /// The largest force left, kJ/mol/nm: a huge value means clashes.
    #[serde(default)]
    pub max_force: Option<f64>,
    /// What the builder changed or assumed (missing atoms added, protonation…).
    #[serde(default)]
    pub notes: Vec<String>,
    /// The files to run with, relative to the job folder.
    #[serde(default)]
    pub files: Vec<String>,
}

impl Summary {
    pub fn describe(&self) -> String {
        let mut out = format!("{} atoms/beads", self.atoms);
        if self.waters > 0 {
            out.push_str(&format!(", {} waters", self.waters));
        }
        if !self.ions.is_empty() {
            out.push_str(&format!(", ions {}", self.ions.iter().map(|(k, v)| format!("{v} {k}")).collect::<Vec<_>>().join(" + ")));
        }
        if !self.lipids.is_empty() {
            out.push_str(&format!(", lipids {}", self.lipids.iter().map(|(k, v)| format!("{v} {k}")).collect::<Vec<_>>().join(" + ")));
        }
        if self.box_nm[0] > 0.0 {
            out.push_str(&format!("; box {:.1} × {:.1} × {:.1} nm", self.box_nm[0], self.box_nm[1], self.box_nm[2]));
        }
        out.push_str(&format!("; solute charge {:+.0}", self.solute_charge));
        if let (Some(e), Some(f)) = (self.energy_kj, self.max_force) {
            out.push_str(&format!("; after minimisation E = {e:.0} kJ/mol, largest force {f:.0} kJ/mol/nm"));
        }
        out
    }
}

/// How a built system is run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunSpec {
    /// The build job's system folder, relative to the run job folder.
    pub system_dir: String,
    pub engine: Engine,
    pub resolution: Resolution,
    pub temperature_k: f32,
    /// Equilibration with positional restraints on the solute, ns.
    pub equilibration_ns: f32,
    pub production_ns: f32,
    /// Frames written per ns.
    pub frames_per_ns: u32,
    pub timestep_fs: f32,
}

impl RunSpec {
    pub fn check(&self) -> Result<Vec<String>> {
        let mut warnings = Vec::new();
        ensure!((250.0..=450.0).contains(&self.temperature_k), "temperature must be 250-450 K");
        ensure!(self.production_ns > 0.0 && self.production_ns <= 10_000.0, "production must be 0-10000 ns");
        ensure!(self.equilibration_ns >= 0.0 && self.equilibration_ns <= 100.0, "equilibration must be 0-100 ns");
        ensure!((1..=1000).contains(&self.frames_per_ns), "frames_per_ns must be 1-1000");
        let (low, high, usual) = match self.resolution {
            Resolution::AllAtom => (0.5, 4.0, "2 fs (4 fs with hydrogen mass repartitioning)"),
            Resolution::Martini3 => (5.0, 30.0, "20 fs"),
            // CALVADOS fixes its integrator's step.
            Resolution::Calvados => (10.0, 10.0, "10 fs, fixed by CALVADOS"),
        };
        ensure!((low..=high).contains(&self.timestep_fs), "a {:?} time step must be {low}-{high} fs (usually {usual})", self.resolution);
        let frames = (self.production_ns * self.frames_per_ns as f32) as u64;
        if frames > 50_000 {
            warnings.push(format!("{frames} frames is a large trajectory: fewer frames per ns load faster"));
        }
        if self.resolution == Resolution::Calvados && self.engine != Engine::Openmm {
            bail!("CALVADOS runs on OpenMM only");
        }
        Ok(warnings)
    }

    pub fn command(&self) -> String {
        format!("python md_run.py {}", RUN_SPEC_FILE)
    }
}

impl Default for RunSpec {
    fn default() -> Self {
        Self {
            system_dir: String::new(),
            engine: Engine::Gromacs,
            resolution: Resolution::AllAtom,
            temperature_k: 300.0,
            equilibration_ns: 1.0,
            production_ns: 100.0,
            frames_per_ns: 10,
            timestep_fs: 2.0,
        }
    }
}

pub const RUN_TOOL: &str = "mdrun";
pub const RUN_SPEC_FILE: &str = "run.json";
/// Written as the run goes: `{"ns": 12.5, "of": 100, "ns_per_day": 210}`.
pub const PROGRESS_FILE: &str = "progress.json";

/// `md_run.py` exits with this when a stop signal cut the run short after the engine
/// checkpointed: the folder is ready to be taken up again, so it is not a failure.
pub const PAUSED_EXIT: i32 = 7;
/// The trajectory and its topology, relative to the run job folder.
pub const TRAJECTORY: &str = "trajectory.dcd";
pub const TRAJECTORY_TOPOLOGY: &str = "trajectory_top.pdb";

#[cfg(test)]
mod tests {
    use super::*;

    fn protein(name: &str) -> Component {
        Component::Protein { name: name.into(), file: format!("{name}.pdb"), plddt: false }
    }

    fn ligand(name: &str, file: &str) -> Component {
        Component::Ligand { name: name.into(), file: file.into(), smiles: None, cgenff: None, martini_itp: None }
    }

    fn spec(components: Vec<Component>) -> SystemSpec {
        SystemSpec { components, ..Default::default() }
    }

    #[test]
    fn a_protein_in_water_builds_with_the_defaults() {
        let s = spec(vec![protein("LC3B")]);
        assert!(s.check().unwrap().is_empty());
        assert_eq!(s.water_model(), Water::Tip3pCharmm);
        assert_eq!(s.image().tool, "md-build");
        assert_eq!(s.command(), "python md_build.py spec.json");
        // The spec round-trips as the script reads it.
        let back: SystemSpec = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(back, s);
    }

    #[test]
    fn ligands_need_a_consistent_force_field_and_bond_orders() {
        let mut s = spec(vec![protein("LC3B"), ligand("drug", "drug.sdf")]);
        assert!(s.check().unwrap_err().to_string().contains("CGenFF"));
        s.protein_ff = ProteinFf::Amber19sb;
        // ff19SB's CMAPs and OPC's virtual site do not survive conversion to GROMACS.
        assert!(s.check().unwrap_err().to_string().contains("CMAP"));
        s.engine = Engine::Openmm;
        assert!(s.check().unwrap().is_empty());
        assert_eq!(s.water_model(), Water::Opc);
        s.ligand_ff = LigandFf::Espaloma;
        assert!(s.check().unwrap_err().to_string().contains("PyTorch"));
        s.ligand_ff = LigandFf::Openff;
        s.protein_ff = ProteinFf::Charmm36m;
        s.allow_mixed = true;
        assert!(s.check().unwrap()[0].contains("mixes force-field families"));
        s.ligand_ff = LigandFf::Cgenff;
        s.allow_mixed = false;
        assert!(s.check().unwrap_err().to_string().contains(".str"));
        let Component::Ligand { cgenff, .. } = &mut s.components[1] else { unreachable!() };
        *cgenff = Some("drug.str".into());
        assert!(s.check().unwrap_err().to_string().contains("not built yet"));
        let mut pdb = spec(vec![protein("p"), ligand("JO4", "JO4.pdb")]);
        pdb.protein_ff = ProteinFf::Amber14sb;
        assert!(pdb.check().unwrap_err().to_string().contains("SMILES"));
    }

    #[test]
    fn unusual_water_is_allowed_with_a_warning_or_refused() {
        let mut s = spec(vec![protein("p")]);
        s.protein_ff = ProteinFf::Amber14sb;
        s.water = Some(Water::Opc);
        assert!(s.check().unwrap_err().to_string().contains("four-site"));
        s.engine = Engine::Openmm;
        assert!(s.check().unwrap()[0].contains("not the validated combination"));
        s.water = Some(Water::Tip3pCharmm);
        assert!(s.check().is_err());
    }

    #[test]
    fn coarse_grained_models_refuse_what_they_cannot_model() {
        let mut s = spec(vec![protein("p"), ligand("drug", "drug.sdf")]);
        s.resolution = Resolution::Calvados;
        s.engine = Engine::Openmm;
        assert!(s.check().unwrap_err().to_string().contains("no small molecules"));
        s.components = vec![protein("p")];
        assert!(s.check().unwrap_err().to_string().contains("pLDDT"));
        s.calvados.domains = DomainSource::SecondaryStructure;
        assert!(s.check().is_ok());
        assert_eq!(s.image().tool, "calvados");
        s.engine = Engine::Gromacs;
        assert!(s.check().unwrap_err().to_string().contains("OpenMM only"));

        let mut m = spec(vec![protein("p"), ligand("drug", "drug.sdf")]);
        m.resolution = Resolution::Martini3;
        assert!(m.check().unwrap_err().to_string().contains("Martini 3 model"));
        m.components = vec![protein("p")];
        m.cg_protein = CgProteinModel::None;
        assert!(m.check().unwrap()[0].contains("unfold"));
    }

    #[test]
    fn membranes_and_anchors_are_checked() {
        let mut s = spec(vec![protein("LC3B")]);
        s.membrane = Some(Membrane {
            lipids: vec![("POPC".into(), 7.0), ("POPE".into(), 3.0)],
            size_nm: Some(10.0),
            placement: Placement::Peripheral,
            anchor: Some(LipidAnchor { protein: "LC3B".into(), residue: 120, lipid: "POPE".into() }),
        });
        // CHARMM36m membranes are built for OpenMM; all-atom membranes are one lipid.
        assert!(s.check().unwrap_err().to_string().contains("OpenMM"));
        s.engine = Engine::Openmm;
        assert!(s.check().unwrap_err().to_string().contains("Martini 3"));
        s.membrane.as_mut().unwrap().lipids = vec![("POPE".into(), 1.0)];
        // The LC3-II anchor is refused until its link has parameters.
        assert!(s.check().unwrap_err().to_string().contains("Gly-PE"));
        s.membrane.as_mut().unwrap().anchor.as_mut().unwrap().protein = "nobody".into();
        assert!(s.check().unwrap_err().to_string().contains("not among the inputs"));
        s.membrane.as_mut().unwrap().anchor = None;
        assert!(s.check().is_ok());
        // Mixed membranes are built in Martini 3.
        s.resolution = Resolution::Martini3;
        s.engine = Engine::Gromacs;
        s.membrane.as_mut().unwrap().lipids = vec![("POPC".into(), 7.0), ("POPE".into(), 3.0)];
        assert!(s.check().is_ok(), "{:?}", s.check());
        s.membrane.as_mut().unwrap().lipids = vec![("XYZ".into(), 1.0)];
        assert!(s.check().unwrap_err().to_string().contains("not available"));
    }

    #[test]
    fn bad_numbers_are_named() {
        for (s, why) in [
            (SystemSpec { padding_nm: 0.1, ..spec(vec![protein("p")]) }, "padding"),
            (SystemSpec { salt_molar: 5.0, ..spec(vec![protein("p")]) }, "salt"),
            (SystemSpec { ph: 20.0, ..spec(vec![protein("p")]) }, "pH"),
            (spec(vec![]), "nothing to build"),
            (spec(vec![protein("p"), protein("p")]), "share a name"),
        ] {
            let e = s.check().unwrap_err().to_string();
            assert!(e.contains(why), "{why}: {e}");
        }
    }

    #[test]
    fn runs_check_their_time_step() {
        let r = RunSpec::default();
        assert!(r.check().unwrap().is_empty());
        let cg = RunSpec { resolution: Resolution::Martini3, timestep_fs: 2.0, ..r.clone() };
        assert!(cg.check().unwrap_err().to_string().contains("20 fs"));
        let big = RunSpec { production_ns: 1000.0, frames_per_ns: 100, ..r };
        assert!(big.check().unwrap()[0].contains("large trajectory"));
    }

    #[test]
    fn summaries_read_as_a_sentence() {
        let s = Summary {
            atoms: 41_235,
            waters: 12_000,
            ions: [("Na+".to_string(), 35), ("Cl-".to_string(), 33)].into(),
            solute_charge: -2.0,
            box_nm: [8.1, 8.1, 8.1],
            energy_kj: Some(-612_345.0),
            max_force: Some(812.0),
            ..Default::default()
        };
        assert_eq!(
            s.describe(),
            "41235 atoms/beads, 12000 waters, ions 33 Cl- + 35 Na+; box 8.1 × 8.1 × 8.1 nm; solute charge -2; after minimisation E = -612345 kJ/mol, largest force 812 kJ/mol/nm"
        );
    }
}
