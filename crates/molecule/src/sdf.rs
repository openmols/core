//! Minimal MDL MOL / SDF reader (V2000 and V3000). [`parse`] reads one
//! record; [`records`] splits a file that holds several.

use crate::{Atom, Bond, Element, Residue, Structure};
use anyhow::{Context, Result, bail};
use glam::Vec3;

pub fn parse(text: &str) -> Result<Structure> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 4 {
        bail!("MOL/SDF file is too short");
    }
    let name = lines[0].trim().to_string();
    let counts = lines[3];
    if counts.contains("V3000") {
        return parse_v3000(name, &lines);
    }
    let field = |line: &str, range: std::ops::Range<usize>| -> Option<String> {
        line.get(range).map(|s| s.trim().to_string())
    };
    let n_atoms: usize = field(counts, 0..3)
        .and_then(|s| s.parse().ok())
        .context("invalid atom count in counts line")?;
    let n_bonds: usize = field(counts, 3..6)
        .and_then(|s| s.parse().ok())
        .context("invalid bond count in counts line")?;

    if lines.len() < 4 + n_atoms + n_bonds {
        bail!("MOL/SDF file ends before the atom/bond blocks are complete");
    }

    let mut structure = Structure {
        name,
        residues: vec![Residue {
            name: "LIG".into(),
            number: 1,
            insertion_code: None,
            chain: String::new(),
            atoms: 0..n_atoms as u32,
        }],
        ..Default::default()
    };

    for (i, line) in lines[4..4 + n_atoms].iter().enumerate() {
        let mut parts = line.split_whitespace();
        let mut coord = || -> Result<f32> {
            parts
                .next()
                .and_then(|s| s.parse().ok())
                .with_context(|| format!("bad coordinate on atom line {}", i + 1))
        };
        let position = Vec3::new(coord()?, coord()?, coord()?);
        let symbol = parts.next().unwrap_or("X");
        let element = Element::from_symbol(symbol);
        structure.atoms.push(Atom {
            name: format!("{}{}", element.symbol(), i + 1),
            element,
            position,
            residue: 0,
            hetero: true,
            serial: i + 1,
            b_factor: 0.0,
        });
    }

    for (i, line) in lines[4 + n_atoms..4 + n_atoms + n_bonds].iter().enumerate() {
        let parse = |r| -> Result<usize> {
            field(line, r)
                .and_then(|s| s.parse().ok())
                .with_context(|| format!("bad bond line {}", i + 1))
        };
        let (a, b, order) = (parse(0..3)?, parse(3..6)?, parse(6..9)?);
        if a == 0 || b == 0 || a > n_atoms || b > n_atoms {
            bail!("bond line {} references a missing atom", i + 1);
        }
        structure.bonds.push(Bond {
            a: (a - 1) as u32,
            b: (b - 1) as u32,
            order: order as u8,
        });
    }

    Ok(structure)
}

/// The records of an SDF file, each parseable on its own. A plain MOL file is
/// one record.
pub fn records(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut record = String::new();
    for line in text.lines() {
        record.push_str(line);
        record.push('\n');
        if line.trim_end() == "$$$$" {
            out.push(std::mem::take(&mut record));
        }
    }
    if !record.trim().is_empty() {
        out.push(record);
    }
    out
}

/// Replace the coordinates of one MOL/SDF record, leaving every other field
/// exactly as it was written.
///
/// This is how an edited conformation is saved. Rebuilding the file from a
/// [`Structure`] would quietly drop what [`parse`] does not read — formal
/// charges, stereo flags, isotopes and the property block — so the text is
/// kept and only the numbers are replaced. Atom `i` of the record is atom `i`
/// of the structure, in file order, so `positions` lines up with
/// `structure.atoms`.
///
/// V3000 records whose atom lines are split with a trailing `-` are refused
/// rather than guessed at.
pub fn rewrite_coordinates(record: &str, positions: &[Vec3]) -> Result<String> {
    let lines: Vec<&str> = record.lines().collect();
    if lines.len() < 4 {
        bail!("MOL/SDF record is too short to hold coordinates");
    }
    let ends_with_newline = record.ends_with('\n');
    let mut out: Vec<String> = lines.iter().map(|l| (*l).to_string()).collect();

    if lines[3].contains("V3000") {
        rewrite_v3000(&mut out, positions)?;
    } else {
        rewrite_v2000(&mut out, lines[3], positions)?;
    }

    let mut text = out.join("\n");
    if ends_with_newline {
        text.push('\n');
    }
    Ok(text)
}

/// A V2000 coordinate, right-aligned in its ten-column field.
fn coordinate(value: f32) -> String {
    format!("{value:>10.4}")
}

fn rewrite_v2000(lines: &mut [String], counts: &str, positions: &[Vec3]) -> Result<()> {
    let n_atoms: usize = counts
        .get(0..3)
        .map(str::trim)
        .and_then(|s| s.parse().ok())
        .context("invalid atom count in counts line")?;
    if n_atoms != positions.len() {
        bail!("the record holds {n_atoms} atoms but {} positions were given", positions.len());
    }
    if lines.len() < 4 + n_atoms {
        bail!("MOL/SDF record ends before its {n_atoms} atom lines");
    }
    for (i, p) in positions.iter().enumerate() {
        let line = &lines[4 + i];
        // Columns 31 onwards hold the symbol and the atom's other fields.
        let rest = match line.char_indices().nth(30) {
            Some((byte, _)) => line[byte..].to_string(),
            None => {
                // A short line: keep whatever symbol it has.
                let symbol = line.split_whitespace().nth(3).unwrap_or("X");
                format!(" {symbol}")
            }
        };
        lines[4 + i] = format!("{}{}{}{}", coordinate(p.x), coordinate(p.y), coordinate(p.z), rest);
    }
    Ok(())
}

fn rewrite_v3000(lines: &mut [String], positions: &[Vec3]) -> Result<()> {
    let mut inside = false;
    let mut written = 0usize;
    for line in lines.iter_mut() {
        let body = line.strip_prefix("M  V30 ").map(str::trim);
        match body {
            Some("BEGIN ATOM") => inside = true,
            Some("END ATOM") => inside = false,
            Some(atom) if inside => {
                if atom.ends_with('-') {
                    bail!("this V3000 record splits its atom lines, which is not handled; keep the file RDKit wrote");
                }
                let parts: Vec<&str> = atom.split_whitespace().collect();
                if parts.len() < 5 {
                    bail!("bad V3000 atom line: {atom}");
                }
                let p = positions
                    .get(written)
                    .with_context(|| format!("the record holds more than {} atoms", positions.len()))?;
                let rest = parts[6..].join(" ");
                *line = format!(
                    "M  V30 {} {} {} {} {} {}{}{}",
                    parts[0],
                    parts[1],
                    p.x,
                    p.y,
                    p.z,
                    parts.get(5).copied().unwrap_or("0"),
                    if rest.is_empty() { "" } else { " " },
                    rest
                );
                written += 1;
            }
            _ => {}
        }
    }
    if written != positions.len() {
        bail!("the record holds {written} atoms but {} positions were given", positions.len());
    }
    Ok(())
}

/// Is this a flat drawing rather than a 3D shape?
pub fn is_flat(structure: &Structure) -> bool {
    structure.atoms.len() > 3 && structure.atoms.iter().all(|a| a.position.z.abs() < 1e-3)
}

fn parse_v3000(name: String, lines: &[&str]) -> Result<Structure> {
    // `M  V30` lines; one ending in `-` continues on the next.
    let mut joined: Vec<String> = Vec::new();
    let mut open = false;
    for line in lines {
        let Some(body) = line.strip_prefix("M  V30 ") else { continue };
        let (body, more) = match body.strip_suffix('-') {
            Some(b) => (b, true),
            None => (body, false),
        };
        match joined.last_mut() {
            Some(last) if open => last.push_str(body),
            _ => joined.push(body.to_string()),
        }
        open = more;
    }
    let section = |what: &str| -> Vec<&str> {
        joined
            .iter()
            .map(|l| l.trim())
            .skip_while(|l| *l != format!("BEGIN {what}"))
            .skip(1)
            .take_while(|l| *l != format!("END {what}"))
            .collect()
    };

    let mut structure = Structure { name, ..Default::default() };
    // V3000 numbers atoms itself, not necessarily 1..n.
    let mut index = std::collections::HashMap::new();
    for line in section("ATOM") {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let [id, symbol, x, y, z, ..] = parts[..] else { bail!("bad V3000 atom line: {line}") };
        let at = |v: &str| v.parse::<f32>().with_context(|| format!("bad coordinate in: {line}"));
        let element = Element::from_symbol(symbol);
        let i = structure.atoms.len();
        index.insert(id.to_string(), i as u32);
        structure.atoms.push(Atom {
            name: format!("{}{}", element.symbol(), i + 1),
            element,
            position: Vec3::new(at(x)?, at(y)?, at(z)?),
            residue: 0,
            hetero: true,
            serial: i + 1,
            b_factor: 0.0,
        });
    }
    if structure.atoms.is_empty() {
        bail!("the V3000 file lists no atoms");
    }
    for line in section("BOND") {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let [_, order, a, b, ..] = parts[..] else { bail!("bad V3000 bond line: {line}") };
        let (Some(&a), Some(&b)) = (index.get(a), index.get(b)) else {
            bail!("V3000 bond references a missing atom: {line}");
        };
        let order = order.parse().with_context(|| format!("bad bond order in: {line}"))?;
        structure.bonds.push(Bond { a, b, order });
    }
    structure.residues.push(Residue {
        name: "LIG".into(),
        number: 1,
        insertion_code: None,
        chain: String::new(),
        atoms: 0..structure.atoms.len() as u32,
    });
    Ok(structure)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Indinavir, the ligand of the bundled 1HSG example: 92 atoms with
    /// explicit hydrogens, V2000 with a real bond block.
    const MK1: &str = include_str!("../../../assets/MK1_ideal.sdf");

    #[test]
    fn rewriting_coordinates_keeps_everything_else() {
        let before = parse(MK1).unwrap();
        let moved: Vec<Vec3> = before.atoms.iter().map(|a| a.position + Vec3::new(1.5, -0.25, 0.125)).collect();
        let text = rewrite_coordinates(MK1, &moved).unwrap();
        let after = parse(&text).unwrap();

        // The coordinates are the new ones, to the precision the format holds.
        assert_eq!(after.atoms.len(), before.atoms.len());
        for (a, want) in after.atoms.iter().zip(&moved) {
            assert!(a.position.distance(*want) < 1e-3, "{:?} != {want:?}", a.position);
        }
        // Everything else survived: elements, bonds and their orders, name.
        assert_eq!(after.name, before.name);
        assert_eq!(after.bonds, before.bonds);
        let elements: Vec<_> = after.atoms.iter().map(|a| a.element).collect();
        let was: Vec<_> = before.atoms.iter().map(|a| a.element).collect();
        assert_eq!(elements, was);
        // Every line that is not an atom line is untouched, including the
        // counts line, the bond block and the terminator.
        let old_other: Vec<&str> = MK1.lines().enumerate().filter(|(i, _)| !(4..4 + 92).contains(i)).map(|(_, l)| l).collect();
        let new_other: Vec<&str> = text.lines().enumerate().filter(|(i, _)| !(4..4 + 92).contains(i)).map(|(_, l)| l).collect();
        assert_eq!(old_other, new_other);
    }

    #[test]
    fn rewriting_with_the_same_coordinates_changes_nothing_that_matters() {
        let s = parse(MK1).unwrap();
        let same: Vec<Vec3> = s.atoms.iter().map(|a| a.position).collect();
        let text = rewrite_coordinates(MK1, &same).unwrap();
        let again = parse(&text).unwrap();
        for (a, b) in again.atoms.iter().zip(&s.atoms) {
            assert!(a.position.distance(b.position) < 1e-4);
        }
        // Atom lines keep the fixed-column layout: the symbol stays in place.
        for line in text.lines().skip(4).take(92) {
            assert_eq!(line.len(), MK1.lines().nth(4).unwrap().len(), "column layout kept: {line}");
        }
    }

    #[test]
    fn a_wrong_number_of_positions_is_refused() {
        let s = parse(MK1).unwrap();
        let mut short: Vec<Vec3> = s.atoms.iter().map(|a| a.position).collect();
        short.pop();
        let e = rewrite_coordinates(MK1, &short).unwrap_err().to_string();
        assert!(e.contains("92 atoms") && e.contains("91"), "{e}");
        assert!(rewrite_coordinates("too
short
", &[]).unwrap_err().to_string().contains("too short"));
    }

    #[test]
    fn v3000_coordinates_are_rewritten_too() {
        let v3000 = "mol
  test

  0  0  0  0  0  0  0  0  0  0999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 2 1 0 0 0
M  V30 BEGIN ATOM
M  V30 1 C 0.0 0.0 0.0 0
M  V30 2 O 1.4 0.0 0.0 0
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 1 1 2
M  V30 END BOND
M  V30 END CTAB
M  END
";
        let moved = vec![Vec3::new(2.0, 3.0, 4.0), Vec3::new(5.0, 6.0, 7.0)];
        let text = rewrite_coordinates(v3000, &moved).unwrap();
        let after = parse(&text).unwrap();
        assert_eq!(after.atoms.len(), 2);
        assert!(after.atoms[0].position.distance(moved[0]) < 1e-4);
        assert!(after.atoms[1].position.distance(moved[1]) < 1e-4);
        assert_eq!(after.bonds.len(), 1);
        assert!(text.contains("BEGIN BOND"), "the rest of the record survived");
        // A split atom line is refused rather than mangled.
        let split = v3000.replace("M  V30 1 C 0.0 0.0 0.0 0", "M  V30 1 C 0.0 0.0 -");
        assert!(rewrite_coordinates(&split, &moved).unwrap_err().to_string().contains("splits its atom lines"));
    }

    // Ethanol, hydrogens suppressed.
    const ETHANOL: &str = "ethanol
  test

  3  2  0  0  0  0  0  0  0  0999 V2000
   -0.0187    1.5258    0.0104 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0021   -0.0041    0.0020 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.3234   -0.4558   -0.0026 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  2  3  1  0
M  END
$$$$
";

    #[test]
    fn splits_a_file_with_several_molecules() {
        let two = format!("{ETHANOL}{ETHANOL}");
        let found = records(&two);
        assert_eq!(found.len(), 2);
        assert!(found.iter().all(|r| parse(r).unwrap().atoms.len() == 3));
        assert_eq!(records(ETHANOL.trim_end_matches("$$$$\n")).len(), 1);
    }

    #[test]
    fn parses_v3000_with_a_continued_line() {
        let text = "mol\n  test\n\n  0  0  0     0  0            999 V3000\n\
M  V30 BEGIN CTAB\nM  V30 COUNTS 3 2 0 0 0\nM  V30 BEGIN ATOM\n\
M  V30 1 C 0.0 1.5 0.5 0\nM  V30 2 C 0.0 0.0 0.0 0\nM  V30 7 O 1.3 -0.4 -\nM  V30 0.2 0\n\
M  V30 END ATOM\nM  V30 BEGIN BOND\nM  V30 1 1 1 2\nM  V30 2 2 2 7\nM  V30 END BOND\n\
M  V30 END CTAB\nM  END\n";
        let s = parse(text).unwrap();
        assert_eq!((s.atoms.len(), s.bonds.len()), (3, 2));
        assert_eq!(s.bonds[1], Bond { a: 1, b: 2, order: 2 });
        assert!((s.atoms[2].position.z - 0.2).abs() < 1e-6);
        assert!(!is_flat(&s));
    }

    #[test]
    fn parses_ethanol() {
        let s = parse(ETHANOL).unwrap();
        assert_eq!(s.name, "ethanol");
        assert_eq!(s.atoms.len(), 3);
        assert_eq!(s.bonds.len(), 2);
        assert_eq!(s.atoms[2].element.symbol(), "O");
        assert_eq!(s.bonds[1], Bond { a: 1, b: 2, order: 1 });
    }
}
