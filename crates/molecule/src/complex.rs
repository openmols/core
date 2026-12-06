//! Two proteins in one PDB for tools that dock or analyse a complex
//! (Rosetta): each chain gets its own id, and the partner groups come back as
//! the `A_BC` string those tools take.

use crate::{AtomKind, Structure};
use anyhow::{Result, bail, ensure};
use glam::{Mat4, Quat, Vec3};
use std::fmt::Write as _;

/// One partner: a structure as it is placed, optionally one frame and some chains.
pub struct Part<'a> {
    pub structure: &'a Structure,
    pub transform: Mat4,
    /// Coordinates of this frame (an ensemble member), else the current ones.
    pub frame: Option<usize>,
    /// Original chain ids to keep; `None` keeps them all.
    pub chains: Option<Vec<String>>,
}

/// Which chain of the written file came from where.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainMap {
    pub letter: char,
    /// Index of the partner.
    pub part: usize,
    /// The chain id in the source structure.
    pub original: String,
}

#[derive(Clone, Debug)]
pub struct Complex {
    pub pdb: String,
    /// `ABC_DE`: the first group stays put in a docking run, the second moves.
    pub partners: String,
    pub chains: Vec<ChainMap>,
    /// Residues written per partner.
    pub residues: Vec<usize>,
}

/// Chain ids a PDB file can hold.
const ALPHABET: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

/// Write two partners as one complex. Protein atoms only: water, ligands,
/// glycans and hydrogens are left out (docking tools rebuild hydrogens).
pub fn write_complex(parts: &[Part]) -> Result<Complex> {
    ensure!(parts.len() == 2, "a complex has exactly two partners");
    let mut alphabet = ALPHABET.chars();
    let mut out = String::new();
    let mut chains: Vec<ChainMap> = Vec::new();
    let mut residues = vec![0usize; 2];
    let mut serial = 0usize;

    for (index, part) in parts.iter().enumerate() {
        let s = part.structure;
        let frame = part
            .frame
            .filter(|_| !s.frames.is_empty())
            .map(|f| &s.frames[f.min(s.frames.len() - 1)]);
        let mut current: Option<(String, char)> = None;
        let mut last_residue = None;
        for (i, atom) in s.atoms.iter().enumerate() {
            if s.kind(i) != AtomKind::Polymer || matches!(atom.element.symbol(), "H" | "D") {
                continue;
            }
            let residue = &s.residues[atom.residue as usize];
            if part.chains.as_ref().is_some_and(|keep| !keep.contains(&residue.chain)) {
                continue;
            }
            if current.as_ref().map(|c| &c.0) != Some(&residue.chain) {
                if current.is_some() {
                    out.push_str("TER\n");
                }
                let Some(letter) = alphabet.next() else {
                    bail!("a PDB file holds at most {} chains; choose fewer chains", ALPHABET.len());
                };
                chains.push(ChainMap { letter, part: index, original: residue.chain.clone() });
                current = Some((residue.chain.clone(), letter));
            }
            if last_residue != Some(atom.residue) {
                residues[index] += 1;
                last_residue = Some(atom.residue);
            }
            let letter = current.as_ref().map(|c| c.1).unwrap_or('A');
            let p = part.transform.transform_point3(frame.map_or(atom.position, |f| f[i]));
            let symbol = atom.element.symbol();
            let name = if atom.name.len() < 4 && symbol.len() == 1 {
                format!(" {:<3}", atom.name)
            } else {
                format!("{:<4}", atom.name)
            };
            serial += 1;
            let _ = writeln!(
                out,
                "ATOM  {:>5} {:4} {:>3} {}{:>4}{}   {:>8.3}{:>8.3}{:>8.3}{:>6.2}{:>6.2}          {:>2}",
                serial % 100_000,
                name,
                &residue.name[..residue.name.len().min(3)],
                letter,
                residue.number % 10_000,
                residue.insertion_code.as_deref().and_then(|c| c.chars().next()).unwrap_or(' '),
                p.x,
                p.y,
                p.z,
                1.0,
                0.0,
                symbol.to_uppercase(),
            );
        }
        ensure!(residues[index] > 0, "partner {} has no protein residues in the chosen chains", index + 1);
        out.push_str("TER\n");
    }
    out.push_str("END\n");

    let group = |part: usize| -> String { chains.iter().filter(|c| c.part == part).map(|c| c.letter).collect() };
    Ok(Complex { pdb: out, partners: format!("{}_{}", group(0), group(1)), chains, residues })
}

/// Move partner 2 so a region of it faces a region of partner 1: a starting
/// pose for "they should meet here". Each region is described by its
/// centroid and its protein's centre; the regions end up `gap` apart along
/// the outward direction of partner 1's region, with partner 2's region
/// pointing back. Returns the transform to apply to partner 2.
pub fn bring_together(centre1: Vec3, region1: Vec3, centre2: Vec3, region2: Vec3, gap: f32) -> Mat4 {
    let outward1 = (region1 - centre1).try_normalize().unwrap_or(Vec3::X);
    let outward2 = (region2 - centre2).try_normalize().unwrap_or(Vec3::X);
    // Turn partner 2 about its own centre so its region points at partner 1.
    let turn = Quat::from_rotation_arc(outward2, -outward1);
    let turned_region = centre2 + turn * (region2 - centre2);
    let target = region1 + outward1 * gap;
    Mat4::from_translation(target - turned_region)
        * Mat4::from_translation(centre2)
        * Mat4::from_quat(turn)
        * Mat4::from_translation(-centre2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Atom, Element, Residue};
    use glam::Vec3;

    /// A structure with the given chains of `n` one-atom residues each.
    fn structure(chains: &[&str], n: usize) -> Structure {
        let mut s = Structure::default();
        for chain in chains {
            for k in 0..n {
                let index = s.residues.len();
                s.atoms.push(Atom {
                    name: "CA".into(),
                    element: Element::from_symbol("C"),
                    position: Vec3::new(k as f32, s.residues.len() as f32, 0.0),
                    residue: index as u32,
                    hetero: false,
                    serial: index + 1,
                    b_factor: 0.0,
                });
                s.residues.push(Residue {
                    name: "ALA".into(),
                    number: k as isize + 1,
                    insertion_code: None,
                    chain: chain.to_string(),
                    atoms: index as u32..index as u32 + 1,
                });
            }
        }
        s
    }

    fn part(s: &Structure) -> Part<'_> {
        Part { structure: s, transform: Mat4::IDENTITY, frame: None, chains: None }
    }

    #[test]
    fn every_chain_gets_its_own_letter_even_when_ids_repeat() {
        // Both partners call their chains A and B.
        let (a, b) = (structure(&["A", "B"], 2), structure(&["A"], 3));
        let c = write_complex(&[part(&a), part(&b)]).unwrap();
        assert_eq!(c.partners, "AB_C");
        assert_eq!(c.residues, vec![4, 3]);
        assert_eq!(
            c.chains.iter().map(|m| (m.letter, m.part, m.original.as_str())).collect::<Vec<_>>(),
            vec![('A', 0, "A"), ('B', 0, "B"), ('C', 1, "A")]
        );
        assert_eq!(c.pdb.lines().filter(|l| l.starts_with("ATOM")).count(), 7);
        assert_eq!(c.pdb.lines().filter(|l| *l == "TER").count(), 3);
        assert!(c.pdb.ends_with("END\n"));
    }

    #[test]
    fn chain_choice_transform_and_frames_apply() {
        let mut a = structure(&["A", "B"], 2);
        a.frames = vec![
            a.atoms.iter().map(|x| x.position).collect(),
            a.atoms.iter().map(|x| x.position + Vec3::new(100.0, 0.0, 0.0)).collect(),
        ];
        let b = structure(&["A"], 1);
        let moved = Part {
            structure: &a,
            transform: Mat4::from_translation(Vec3::new(0.0, 0.0, 5.0)),
            frame: Some(1),
            chains: Some(vec!["B".into()]),
        };
        let c = write_complex(&[moved, part(&b)]).unwrap();
        assert_eq!(c.partners, "A_B");
        let first = c.pdb.lines().next().unwrap();
        // x = 0 + 100 from the frame, z = 5 from the transform.
        assert_eq!(first[30..54].split_whitespace().collect::<Vec<_>>(), ["100.000", "2.000", "5.000"]);
    }

    #[test]
    fn only_protein_heavy_atoms_are_written() {
        let mut a = structure(&["A"], 2);
        a.atoms[1].element = Element::from_symbol("H");
        a.atoms[1].name = "H".into();
        a.residues[1].name = "HOH".into();
        let b = structure(&["A"], 1);
        let c = write_complex(&[part(&a), part(&b)]).unwrap();
        assert_eq!(c.pdb.lines().filter(|l| l.starts_with("ATOM")).count(), 2);
        assert_eq!(c.residues, vec![1, 1]);
    }

    #[test]
    fn regions_end_up_facing_each_other_at_the_gap() {
        // Partner 1 at the origin with its region on +x; partner 2 far away
        // with its region on its own -y side.
        let (c1, r1) = (Vec3::ZERO, Vec3::new(20.0, 0.0, 0.0));
        let (c2, r2) = (Vec3::new(100.0, 50.0, 0.0), Vec3::new(100.0, 30.0, 0.0));
        let t = bring_together(c1, r1, c2, r2, 6.0);
        let region = t.transform_point3(r2);
        assert!(region.distance(Vec3::new(26.0, 0.0, 0.0)) < 1e-3, "{region}");
        // Partner 2's body is on the far side of its region: further out along +x.
        assert!(t.transform_point3(c2).x > region.x);
        // A rigid motion: sizes do not change.
        assert!((t.transform_point3(c2).distance(region) - c2.distance(r2)).abs() < 1e-3);
    }

    #[test]
    fn refuses_what_a_pdb_cannot_hold() {
        let many: Vec<String> = (0..70).map(|i| format!("c{i}")).collect();
        let refs: Vec<&str> = many.iter().map(String::as_str).collect();
        let (big, small) = (structure(&refs, 1), structure(&["A"], 1));
        let err = write_complex(&[part(&big), part(&small)]).unwrap_err().to_string();
        assert!(err.contains("at most 62 chains"), "{err}");
        let none = Part { chains: Some(vec!["Z".into()]), ..part(&small) };
        assert!(write_complex(&[none, part(&small)]).unwrap_err().to_string().contains("no protein residues"));
        assert!(write_complex(&[part(&small)]).is_err());
    }
}
