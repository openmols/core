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
