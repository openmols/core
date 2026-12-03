//! CIF files that describe one small molecule. These are not mmCIF
//! macromolecule files, and have no `_atom_site.Cartn_x` for a PDB reader:
//!
//! * chemical component files (`_chem_comp_atom`, as RCSB serves ligands), and
//! * small-molecule crystal files (`_atom_site_fract_x` with a unit cell, as
//!   from the CSD or COD). Only the listed atoms are read: symmetry is not
//!   applied, so a molecule sitting on a symmetry element comes out partial.

use crate::{Atom, Bond, Element, Residue, Structure, perceive_bonds};
use anyhow::{Context, Result, bail};
use glam::Vec3;
use std::collections::HashMap;

/// Does this CIF text need this reader instead of the macromolecular one?
pub fn is_small_molecule(text: &str) -> bool {
    let macromolecular = text.contains("_atom_site.Cartn_x") || text.contains("_atom_site.cartn_x");
    !macromolecular && (text.contains("_chem_comp_atom.") || text.contains("_atom_site_fract_x"))
}

/// CIF words: quoted strings and `;` text blocks are one word. The flag says
/// whether the word was bare, so a quoted `loop_` or `_x` stays a value.
fn tokens(text: &str) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        if let Some(first) = line.strip_prefix(';') {
            let mut block = first.to_string();
            for more in lines.by_ref() {
                if more.starts_with(';') {
                    break;
                }
                block.push('\n');
                block.push_str(more);
            }
            out.push((block, false));
            continue;
        }
        let mut rest = line.trim_start();
        while !rest.is_empty() && !rest.starts_with('#') {
            let quote = rest.chars().next().filter(|c| matches!(c, '"' | '\''));
            if let Some(q) = quote {
                // A quote closes only before white space or the end of the line,
                // so names such as O5' survive inside quotes.
                let body = &rest[1..];
                let end = body
                    .char_indices()
                    .find(|&(i, c)| c == q && body[i + 1..].chars().next().is_none_or(char::is_whitespace))
                    .map(|(i, _)| i);
                match end {
                    Some(i) => {
                        out.push((body[..i].to_string(), false));
                        rest = body[i + 1..].trim_start();
                    }
                    None => {
                        out.push((body.to_string(), false));
                        rest = "";
                    }
                }
            } else {
                let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
                out.push((rest[..end].to_string(), true));
                rest = rest[end..].trim_start();
            }
        }
    }
    out
}

type Row = HashMap<String, String>;

/// The first data block: single tags, and each loop as rows. Tags are
/// lower-cased.
#[derive(Default)]
struct Block {
    tags: Row,
    loops: Vec<Vec<Row>>,
}

impl Block {
    /// The rows of the loop that has `tag`; a file with one atom may write it
    /// as plain tags instead of a loop.
    fn rows(&self, tag: &str) -> Vec<Row> {
        self.loops
            .iter()
            .find(|rows| rows.first().is_some_and(|r| r.contains_key(tag)))
            .cloned()
            .unwrap_or_else(|| if self.tags.contains_key(tag) { vec![self.tags.clone()] } else { Vec::new() })
    }
}

fn first_block(text: &str) -> Block {
    let words = tokens(text);
    let is_tag = |w: &(String, bool)| w.1 && w.0.starts_with('_');
    let is_keyword = |w: &(String, bool)| {
        let lower = w.0.to_ascii_lowercase();
        w.1 && (lower == "loop_" || lower.starts_with("data_") || lower.starts_with("save_"))
    };
    let mut block = Block::default();
    let mut blocks_seen = 0;
    let mut i = 0;
    while i < words.len() {
        let word = &words[i];
        if word.1 && word.0.to_ascii_lowercase().starts_with("data_") {
            // A crystal file may open with a block of publication data only.
            if blocks_seen > 0 && has_atoms(&block) {
                break;
            }
            blocks_seen += 1;
            i += 1;
        } else if word.1 && word.0.eq_ignore_ascii_case("loop_") {
            i += 1;
            let mut names = Vec::new();
            while i < words.len() && is_tag(&words[i]) {
                names.push(words[i].0.to_ascii_lowercase());
                i += 1;
            }
            let mut values = Vec::new();
            while i < words.len() && !is_tag(&words[i]) && !is_keyword(&words[i]) {
                values.push(words[i].0.clone());
                i += 1;
            }
            if !names.is_empty() {
                let rows = values
                    .chunks_exact(names.len())
                    .map(|chunk| names.iter().cloned().zip(chunk.iter().cloned()).collect())
                    .collect();
                block.loops.push(rows);
            }
        } else if is_tag(word) && i + 1 < words.len() {
            block.tags.insert(word.0.to_ascii_lowercase(), words[i + 1].0.clone());
            i += 2;
        } else {
            i += 1;
        }
    }
    block
}

fn has_atoms(block: &Block) -> bool {
    !block.rows("_chem_comp_atom.atom_id").is_empty() || !block.rows("_atom_site_fract_x").is_empty()
}

/// A CIF number: may carry an uncertainty, `1.234(5)`; `.` and `?` are absent.
fn number(value: Option<&String>) -> Option<f32> {
    let v = value?;
    v.split('(').next()?.parse().ok()
}

fn one_residue(name: String, atoms: usize) -> Residue {
    Residue { name, number: 1, insertion_code: None, chain: String::new(), atoms: 0..atoms as u32 }
}

fn atom(name: String, element: Element, position: Vec3, index: usize) -> Atom {
    Atom { name, element, position, residue: 0, hetero: true, serial: index + 1, b_factor: 0.0 }
}

pub fn parse(text: &str) -> Result<Structure> {
    let block = first_block(text);
    if !block.rows("_chem_comp_atom.atom_id").is_empty() {
        component(&block)
    } else if !block.rows("_atom_site_fract_x").is_empty() {
        crystal(&block)
    } else {
        bail!("this CIF lists no atoms this reader knows")
    }
}

fn component(block: &Block) -> Result<Structure> {
    let rows = block.rows("_chem_comp_atom.atom_id");
    // The computed "ideal" shape if complete, else the coordinates as modelled.
    let sets = [
        ["pdbx_model_cartn_x_ideal", "pdbx_model_cartn_y_ideal", "pdbx_model_cartn_z_ideal"],
        ["model_cartn_x", "model_cartn_y", "model_cartn_z"],
        ["x", "y", "z"],
    ];
    let read = |row: &Row, set: &[&str; 3]| -> Option<Vec3> {
        let at = |k: &str| number(row.get(&format!("_chem_comp_atom.{k}")));
        Some(Vec3::new(at(set[0])?, at(set[1])?, at(set[2])?))
    };
    let positions: Vec<Vec3> = sets
        .iter()
        .find_map(|set| rows.iter().map(|r| read(r, set)).collect::<Option<Vec<_>>>())
        .context("the component file has no complete set of 3D coordinates")?;

    let field = |row: &Row, k: &str| row.get(&format!("_chem_comp_atom.{k}")).cloned().unwrap_or_default();
    let name = rows.first().map(|r| field(r, "comp_id")).filter(|s| !s.is_empty()).unwrap_or_else(|| "LIG".into());
    let mut s = Structure { name: name.clone(), residues: vec![one_residue(name, rows.len())], ..Default::default() };
    let mut index = HashMap::new();
    for (i, (row, position)) in rows.iter().zip(positions).enumerate() {
        let id = field(row, "atom_id");
        index.insert(id.clone(), i as u32);
        s.atoms.push(atom(id, Element::from_symbol(&field(row, "type_symbol")), position, i));
    }
    for row in block.rows("_chem_comp_bond.atom_id_1") {
        let end = |k: &str| row.get(k).and_then(|id| index.get(id)).copied();
        let (Some(a), Some(b)) = (end("_chem_comp_bond.atom_id_1"), end("_chem_comp_bond.atom_id_2")) else {
            continue;
        };
        let order = match row.get("_chem_comp_bond.value_order").map(|o| o.to_ascii_uppercase()).as_deref() {
            Some("DOUB") => 2,
            Some("TRIP") => 3,
            Some("AROM") => 4,
            _ => 1,
        };
        s.bonds.push(Bond { a, b, order });
    }
    if s.bonds.is_empty() {
        s.bonds = perceive_bonds(&s.atoms);
    }
    Ok(s)
}

fn crystal(block: &Block) -> Result<Structure> {
    let cell = |k: &str| number(block.tags.get(k)).with_context(|| format!("the unit cell is missing {k}"));
    let (a, b, c) = (cell("_cell_length_a")?, cell("_cell_length_b")?, cell("_cell_length_c")?);
    let (alpha, beta, gamma) = (
        cell("_cell_angle_alpha")?.to_radians(),
        cell("_cell_angle_beta")?.to_radians(),
        cell("_cell_angle_gamma")?.to_radians(),
    );
    // Cartesian axes with a along x and b in the xy plane.
    let va = Vec3::new(a, 0.0, 0.0);
    let vb = Vec3::new(b * gamma.cos(), b * gamma.sin(), 0.0);
    let cx = c * beta.cos();
    let cy = c * (alpha.cos() - beta.cos() * gamma.cos()) / gamma.sin();
    let vc = Vec3::new(cx, cy, (c * c - cx * cx - cy * cy).max(0.0).sqrt());

    let rows = block.rows("_atom_site_fract_x");
    let mut s = Structure::default();
    for row in &rows {
        // Disordered alternatives beyond the first would overlap it.
        if row.get("_atom_site_disorder_group").is_some_and(|g| !matches!(g.as_str(), "." | "?" | "1")) {
            continue;
        }
        let label = row.get("_atom_site_label").cloned().unwrap_or_else(|| "X".into());
        let symbol = row
            .get("_atom_site_type_symbol")
            .cloned()
            .unwrap_or_else(|| label.chars().take_while(|ch| ch.is_alphabetic()).collect());
        // Type symbols can carry a charge, as in `Fe2+`.
        let symbol: String = symbol.chars().take_while(|ch| ch.is_alphabetic()).collect();
        let at = |k: &str| number(row.get(k)).with_context(|| format!("atom {label} has no {k}"));
        let position = va * at("_atom_site_fract_x")? + vb * at("_atom_site_fract_y")? + vc * at("_atom_site_fract_z")?;
        let i = s.atoms.len();
        s.atoms.push(atom(label, Element::from_symbol(&symbol), position, i));
    }
    if s.atoms.is_empty() {
        bail!("the crystal file lists no atoms");
    }
    s.residues = vec![one_residue("LIG".into(), s.atoms.len())];
    s.bonds = perceive_bonds(&s.atoms);
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_rcsb_aspirin_component() {
        let text = include_str!("../tests/fixtures/AIN.cif");
        assert!(is_small_molecule(text));
        let s = parse(text).unwrap();
        assert_eq!((s.name.as_str(), s.atoms.len(), s.bonds.len()), ("AIN", 21, 21));
        // C9H8O4, with a plausible geometry.
        let count = |e: &str| s.atoms.iter().filter(|a| a.element.symbol() == e).count();
        assert_eq!((count("C"), count("H"), count("O")), (9, 8, 4));
        for bond in &s.bonds {
            let d = s.atoms[bond.a as usize].position.distance(s.atoms[bond.b as usize].position);
            assert!((0.9..1.6).contains(&d), "bond length {d}");
        }
        assert!(s.bonds.iter().any(|b| b.order == 2));
    }

    #[test]
    fn crystal_coordinates_use_the_cell() {
        // Two carbons 1.5 Å apart along b in a cell with gamma = 90.
        let text = "data_x\n_cell_length_a 10.0\n_cell_length_b 15.0(2)\n_cell_length_c 8.0\n\
                    _cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n\
                    loop_\n_atom_site_label\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n\
                    C1 0.1 0.2 0.5\nC2 0.1 0.3(1) 0.5\n";
        assert!(is_small_molecule(text));
        let s = parse(text).unwrap();
        assert_eq!(s.atoms.len(), 2);
        assert!((s.atoms[0].position.distance(s.atoms[1].position) - 1.5).abs() < 1e-4);
        assert_eq!(s.atoms[0].element.symbol(), "C");
        assert_eq!(s.bonds.len(), 1);
    }

    #[test]
    fn macromolecule_files_are_left_to_the_pdb_reader() {
        assert!(!is_small_molecule("data_1HSG\nloop_\n_atom_site.group_PDB\n_atom_site.Cartn_x\n_chem_comp_atom.x\n"));
    }

    #[test]
    fn quotes_keep_names_with_primes() {
        let words = tokens("a \"O5'\" 'two words' # comment\n;line one\nline two\n;\n");
        let texts: Vec<&str> = words.iter().map(|w| w.0.as_str()).collect();
        assert_eq!(texts, ["a", "O5'", "two words", "line one\nline two"]);
    }
}
