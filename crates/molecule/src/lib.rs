//! Molecular data model shared by the renderer and the application.
//!
//! A [`Structure`] is a flat list of atoms plus residue/chain metadata and a
//! bond list. It is deliberately simple and engine-agnostic so that docking
//! (Vina) and MD (OpenMM/GROMACS) wrappers can produce and consume it later.

pub mod assembly;
mod bonds;
pub mod dcd;
pub mod element;
mod pdb;
pub mod sdf;
mod write;
pub mod align;
pub mod complex;
pub mod analysis;
pub mod geometry;
pub mod secondary;
pub mod smallcif;
pub mod fragments;
pub mod topology;
pub mod tether;

use anyhow::{Context, Result, bail};
use glam::Vec3;
use std::path::Path;

pub use bonds::perceive_bonds;
pub use element::Element;
pub use secondary::SecondaryStructure;
pub use write::write_pdb;

#[derive(Clone, Debug)]
pub struct Atom {
    /// Atom name as written in the file, e.g. `CA`, `O1`.
    pub name: String,
    pub element: Element,
    /// Position in Ångström.
    pub position: Vec3,
    /// Index into [`Structure::residues`].
    pub residue: u32,
    /// `HETATM` record (ligands, waters, ions) as opposed to polymer `ATOM`.
    pub hetero: bool,
    pub serial: usize,
    /// Temperature factor (or any per-atom property stored in that column).
    pub b_factor: f32,
}

#[derive(Clone, Debug)]
pub struct Residue {
    pub name: String,
    pub number: isize,
    pub insertion_code: Option<String>,
    pub chain: String,
    /// Indices of this residue's atoms in [`Structure::atoms`] (contiguous).
    pub atoms: std::ops::Range<u32>,
}

impl Residue {
    pub fn is_water(&self) -> bool {
        matches!(self.name.as_str(), "HOH" | "WAT" | "H2O" | "DOD")
    }
}

/// Coarse classification used to target representations, like Mol* presets.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AtomKind {
    /// Protein / nucleic acid chains (`ATOM` records).
    Polymer,
    /// Hetero groups other than water: ligands, cofactors, ions.
    Ligand,
    Water,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Bond {
    pub a: u32,
    pub b: u32,
    /// 1 = single, 2 = double, 3 = triple, 4 = aromatic (SDF convention).
    pub order: u8,
}

#[derive(Clone, Debug, Default)]
pub struct Structure {
    pub name: String,
    pub atoms: Vec<Atom>,
    pub residues: Vec<Residue>,
    pub bonds: Vec<Bond>,
    /// Per-residue secondary structure (same length as `residues`).
    pub secondary: Vec<SecondaryStructure>,
    /// Coordinate sets sharing this topology (ensemble models, trajectory
    /// frames, docking poses). Empty for a single-frame structure; otherwise
    /// `atoms[].position` holds the frame selected with [`Structure::set_frame`].
    pub frames: Vec<Vec<Vec3>>,
}

/// True for PDB-format names: `.pdb`, biological assemblies such as `.pdb1`,
/// plus the older `.ent` and `.brk`. The name must already be lowercase and
/// have any `.gz` stripped.
pub fn is_pdb_like(lower: &str) -> bool {
    if lower.ends_with(".ent") || lower.ends_with(".brk") {
        return true;
    }
    match lower.rsplit_once(".pdb") {
        // ".pdb" itself, or ".pdb1" / ".pdb2" for assemblies.
        Some((_, rest)) => rest.is_empty() || rest.chars().all(|c| c.is_ascii_digit()),
        None => false,
    }
}

/// Largest CIF checked for a small molecule. Crystal files of one molecule are
/// kilobytes; a macromolecule can be hundreds of megabytes.
const SMALL_CIF_MAX_BYTES: u64 = 20 * 1024 * 1024;

/// How much of a CIF is read to tell what it holds. The categories that say so
/// come first in the files the PDB serves.
const CIF_SNIFF_BYTES: usize = 64 * 1024;

/// Does this CIF text hold diffraction data (reflections) rather than atoms?
/// The PDB serves these as `XXXX-sf.cif` ("structure factors"), next to the
/// model's `XXXX.cif`. Model files have `_reflns.` (a summary), never `_refln.`.
pub fn is_reflection_cif(head: &str) -> bool {
    let reflections = ["_refln.index_h", "_diffrn_refln.index_h", "_pdbx_refln"]
        .iter()
        .any(|tag| head.contains(tag));
    reflections && !head.contains("_atom_site.") && !head.contains("_atom_site_")
}

/// The PDB id a reflection file belongs to: `_entry.id`, else the file name
/// (`7GA8-sf.cif`, `r7ga8sf.ent`).
fn reflection_entry_id(head: &str, path: &Path) -> Option<String> {
    let from_entry = head.lines().find_map(|l| {
        let rest = l.trim().strip_prefix("_entry.id")?;
        let id = rest.trim().trim_matches(['\'', '"']);
        (id.len() == 4).then(|| id.to_uppercase())
    });
    let from_name = || {
        let stem = path.file_name()?.to_string_lossy().to_lowercase();
        let id = stem.split(['-', '_', '.']).next()?;
        (id.len() == 4 && id.chars().next()?.is_ascii_digit()).then(|| id.to_uppercase())
    };
    from_entry.or_else(from_name)
}

/// Fail with an explanation when a CIF holds reflections, reading only its start.
fn refuse_reflection_cif(path: &Path) -> Result<()> {
    use std::io::Read;
    let Ok(file) = std::fs::File::open(path) else {
        return Ok(()); // The parser reports a missing file.
    };
    let mut head = Vec::with_capacity(CIF_SNIFF_BYTES);
    file.take(CIF_SNIFF_BYTES as u64).read_to_end(&mut head).ok();
    let head = String::from_utf8_lossy(&head);
    if !is_reflection_cif(&head) {
        return Ok(());
    }
    let fetch = match reflection_entry_id(&head, path) {
        Some(id) => format!(
            " Get the model instead: {id}.cif (\"PDBx/mmCIF\" on the RCSB page), or ask the assistant to fetch_pdb {id}."
        ),
        None => " Get the model's PDBx/mmCIF or PDB file instead.".to_string(),
    };
    bail!(
        "{} holds X-ray reflection data (structure factors), not atomic coordinates, so there is no model to show.{fetch}",
        path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
    )
}

/// Frames kept from a trajectory opened beside its topology: longer ones are
/// thinned by a stride (at most about 1.2 GB for 50 000 atoms).
pub const TRAJECTORY_MAX_FRAMES: usize = 2_000;

impl Structure {
    /// Load a structure, choosing the parser from the file extension.
    ///
    /// Supported: PDB (`.pdb`, biological assemblies `.pdb1`…, `.ent`,
    /// `.brk`), mmCIF (`.cif`, `.mmcif`), each optionally `.gz`; small-molecule
    /// CIF and MDL (`.sdf`, `.mol`), uncompressed.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let lower = path.to_string_lossy().to_lowercase();
        let compressed = lower.ends_with(".gz");
        let lower = lower.strip_suffix(".gz").unwrap_or(&lower);
        let is_cif = lower.ends_with(".cif") || lower.ends_with(".mmcif");
        if is_cif && !compressed {
            refuse_reflection_cif(path)?;
        }
        // A CIF may hold one small molecule rather than a macromolecule. Such
        // files are small: a large CIF is not read twice to find out.
        let small_enough = std::fs::metadata(path).is_ok_and(|m| m.len() <= SMALL_CIF_MAX_BYTES);
        let small_cif = (is_cif && !compressed && small_enough)
            .then(|| std::fs::read_to_string(path).ok())
            .flatten()
            .filter(|text| smallcif::is_small_molecule(text));
        let mut structure = if lower.ends_with(".sdf") || lower.ends_with(".mol") {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("reading {}", path.display()))?;
            sdf::parse(&text)?
        } else if let Some(text) = small_cif {
            smallcif::parse(&text).with_context(|| format!("reading {}", path.display()))?
        } else if is_pdb_like(lower) || lower.ends_with(".cif") || lower.ends_with(".mmcif") {
            pdb::load(path)?
        } else {
            bail!(
                "unsupported file type: {} (expected .pdb, .cif, .sdf or .mol)",
                path.display()
            );
        };
        structure.secondary = secondary::assign(&structure);
        // A trajectory kept beside its topology (`x.pdb` + `x.dcd`) opens as frames.
        let beside = path.with_extension("dcd");
        if is_pdb_like(lower) && !compressed && beside.is_file() {
            let header = dcd::header(&beside)?;
            anyhow::ensure!(
                header.atoms == structure.atoms.len(),
                "{} has {} atoms but its topology {} has {}",
                beside.display(),
                header.atoms,
                path.display(),
                structure.atoms.len()
            );
            let stride = dcd::stride_for(header.frames, TRAJECTORY_MAX_FRAMES);
            let (_, frames) = dcd::read(&beside, dcd::Selection { stride, max_frames: TRAJECTORY_MAX_FRAMES })?;
            structure.frames = frames;
            structure.set_frame(0);
        }
        if structure.name.is_empty() {
            structure.name = path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
        }
        Ok(structure)
    }

    /// A topology (PDB) with a DCD trajectory's frames on it. Long
    /// trajectories are thinned to about `max_frames` by a stride.
    pub fn load_trajectory(topology: impl AsRef<Path>, trajectory: impl AsRef<Path>, max_frames: usize) -> Result<Self> {
        let (topology, trajectory) = (topology.as_ref(), trajectory.as_ref());
        let mut structure = Self::load(topology)?;
        let header = dcd::header(trajectory)?;
        anyhow::ensure!(
            header.atoms == structure.atoms.len(),
            "{} has {} atoms but {} has {}: they are not the same system",
            trajectory.display(),
            header.atoms,
            topology.display(),
            structure.atoms.len()
        );
        let stride = dcd::stride_for(header.frames, max_frames);
        let (_, frames) = dcd::read(trajectory, dcd::Selection { stride, max_frames })?;
        anyhow::ensure!(!frames.is_empty(), "{} holds no frames", trajectory.display());
        structure.frames = frames;
        structure.set_frame(0);
        Ok(structure)
    }

    pub fn frame_count(&self) -> usize {
        self.frames.len().max(1)
    }

    /// Copy frame `index` into the atom positions. Out-of-range indices are clamped.
    pub fn set_frame(&mut self, index: usize) {
        if self.frames.is_empty() {
            return;
        }
        let frame = &self.frames[index.min(self.frames.len() - 1)];
        for (atom, p) in self.atoms.iter_mut().zip(frame) {
            atom.position = *p;
        }
    }

    /// Axis-aligned bounding box `(min, max)`; `None` for an empty structure.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let first = self.atoms.first()?.position;
        Some(self.atoms.iter().fold((first, first), |(lo, hi), a| {
            (lo.min(a.position), hi.max(a.position))
        }))
    }

    /// Centre of the bounding box and radius of the enclosing sphere around it.
    /// Waters are ignored (unless there is nothing else) so stray solvent
    /// molecules don't shrink the view of the protein.
    pub fn bounding_sphere(&self) -> (Vec3, f32) {
        let non_water: Vec<Vec3> = self
            .atoms
            .iter()
            .filter(|a| !self.residues[a.residue as usize].is_water())
            .map(|a| a.position)
            .collect();
        let points = if non_water.is_empty() {
            self.atoms.iter().map(|a| a.position).collect()
        } else {
            non_water
        };
        let Some(&first) = points.first() else {
            return (Vec3::ZERO, 1.0);
        };
        let (lo, hi) = points
            .iter()
            .fold((first, first), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
        let center = (lo + hi) * 0.5;
        let radius = points.iter().map(|p| p.distance(center)).fold(0.0f32, f32::max);
        (center, radius.max(1.0))
    }

    pub fn kind(&self, atom: usize) -> AtomKind {
        let a = &self.atoms[atom];
        if self.residues[a.residue as usize].is_water() {
            AtomKind::Water
        } else if a.hetero {
            AtomKind::Ligand
        } else {
            AtomKind::Polymer
        }
    }

    /// Find an atom of a residue by name (e.g. `"CA"`).
    pub fn residue_atom(&self, residue: usize, name: &str) -> Option<usize> {
        let r = &self.residues[residue];
        (r.atoms.start..r.atoms.end)
            .map(|i| i as usize)
            .find(|&i| self.atoms[i].name == name)
    }

    /// The atom a chain's trace runs through: Cα for a protein, P for a nucleic acid,
    /// or `BB` for a coarse-grained bead model (Martini, CALVADOS), whose residues have
    /// no Cα at all — one bead stands for the whole backbone.
    pub fn trace_atom(&self, residue: usize) -> Option<usize> {
        self.residue_atom(residue, "CA")
            .or_else(|| self.residue_atom(residue, "P"))
            .or_else(|| self.residue_atom(residue, "BB"))
    }

    /// Whether this residue's trace is a coarse-grained bead rather than a real Cα,
    /// which rules out a cartoon: there is no C=O to orient a ribbon by.
    pub fn is_coarse_grained(&self, residue: usize) -> bool {
        self.residue_atom(residue, "CA").is_none()
            && self.residue_atom(residue, "P").is_none()
            && self.residue_atom(residue, "BB").is_some()
    }

    pub fn residue_of(&self, atom: usize) -> &Residue {
        &self.residues[self.atoms[atom].residue as usize]
    }

    /// Human-readable label such as `A/ASP 25/OD1 (O)`.
    pub fn describe_atom(&self, atom: usize) -> String {
        let a = &self.atoms[atom];
        let r = self.residue_of(atom);
        let ins = r.insertion_code.as_deref().unwrap_or("");
        let chain = if r.chain.is_empty() { String::new() } else { format!("{}/", r.chain) };
        format!(
            "{chain}{} {}{ins}/{} ({}) #{}",
            r.name,
            r.number,
            a.name,
            a.element.symbol(),
            a.serial
        )
    }

    pub fn chain_count(&self) -> usize {
        let mut chains: Vec<&str> = self.residues.iter().map(|r| r.chain.as_str()).collect();
        chains.sort_unstable();
        chains.dedup();
        chains.len()
    }
}

#[cfg(test)]
mod trace_tests {
    use super::*;

    /// One residue per name list, each residue holding exactly those atom names.
    fn residues(per_residue: &[&[&str]]) -> Structure {
        let mut atoms = Vec::new();
        let mut residues = Vec::new();
        for (ri, names) in per_residue.iter().enumerate() {
            let start = atoms.len() as u32;
            for name in *names {
                atoms.push(Atom {
                    name: (*name).into(),
                    element: Element::C,
                    position: Vec3::new(atoms.len() as f32 * 3.6, 0.0, 0.0),
                    residue: ri as u32,
                    hetero: false,
                    serial: atoms.len() + 1,
                    b_factor: 0.0,
                });
            }
            residues.push(Residue {
                name: "ALA".into(),
                number: ri as isize + 1,
                insertion_code: None,
                chain: "A".into(),
                atoms: start..atoms.len() as u32,
            });
        }
        Structure { atoms, residues, ..Default::default() }
    }

    #[test]
    fn a_bead_model_traces_through_bb() {
        let s = residues(&[&["BB", "SC1"], &["BB"]]);
        assert_eq!(s.trace_atom(0), Some(0));
        assert_eq!(s.trace_atom(1), Some(2));
        assert!(s.is_coarse_grained(0));
    }

    #[test]
    fn an_all_atom_residue_traces_through_ca_not_bb() {
        // "BB" is only a fallback: a residue with a real Cα is not coarse-grained.
        let s = residues(&[&["N", "CA", "C", "O", "BB"]]);
        assert_eq!(s.trace_atom(0).map(|a| s.atoms[a].name.as_str()), Some("CA"));
        assert!(!s.is_coarse_grained(0));
    }

    #[test]
    fn a_residue_with_no_trace_atom_has_none() {
        let s = residues(&[&["SC1", "SC2"]]);
        assert_eq!(s.trace_atom(0), None);
        assert!(!s.is_coarse_grained(0));
    }
}
