//! Biological assemblies: the copies a deposited model stands for.
//!
//! An entry often stores one copy (an asymmetric unit, or one layer of a
//! fibril) and says how to make the rest: rotations and translations, each
//! applied to a list of chains. PDB files say it in `REMARK 350` (`BIOMT`),
//! mmCIF files in `_pdbx_struct_assembly_gen` and `_pdbx_struct_oper_list`.

use crate::{Residue, Structure, perceive_bonds};
use anyhow::{Context, Result, bail};
use glam::{Mat4, Vec3, Vec4};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

/// One way of building the biological unit.
#[derive(Clone, Debug, PartialEq)]
pub struct Assembly {
    pub id: String,
    /// What the depositors call it, e.g. "trimeric" or
    /// "author_and_software_defined_assembly".
    pub details: Option<String>,
    pub parts: Vec<Part>,
}

/// Operators applied to a set of chains.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    /// Chain ids as the structure has them (author chain ids).
    pub chains: Vec<String>,
    pub operators: Vec<Mat4>,
}

impl Assembly {
    /// How many times the chains are placed, counting the original.
    pub fn copies(&self) -> usize {
        self.parts.iter().map(|p| p.operators.len()).max().unwrap_or(0)
    }

    /// Nothing more than the deposited model: one identity operator per part.
    pub fn is_trivial(&self) -> bool {
        self.parts
            .iter()
            .all(|p| p.operators.len() <= 1 && p.operators.iter().all(|m| m.abs_diff_eq(Mat4::IDENTITY, 1e-4)))
    }
}

/// The assemblies a structure file describes, by its format.
pub fn read(path: impl AsRef<Path>) -> Result<Vec<Assembly>> {
    let path = path.as_ref();
    let lower = path.to_string_lossy().to_lowercase();
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let text = if lower.ends_with(".gz") {
        use std::io::Read;
        let mut plain = String::new();
        flate2::read::GzDecoder::new(bytes.as_slice())
            .read_to_string(&mut plain)
            .with_context(|| format!("decompressing {}", path.display()))?;
        plain
    } else {
        String::from_utf8_lossy(&bytes).into_owned()
    };
    let lower = lower.strip_suffix(".gz").unwrap_or(&lower);
    Ok(if lower.ends_with(".cif") || lower.ends_with(".mmcif") { from_cif(&text) } else { from_pdb(&text) })
}

// ------------------------------------------------------------------- PDB

/// Assemblies from `REMARK 350`.
pub fn from_pdb(text: &str) -> Vec<Assembly> {
    let mut assemblies: Vec<Assembly> = Vec::new();
    // Rows of the operator being read: serial → [row1, row2, row3].
    let mut rows: BTreeMap<String, [Option<[f32; 4]>; 3]> = BTreeMap::new();
    fn flush(assemblies: &mut [Assembly], rows: &mut BTreeMap<String, [Option<[f32; 4]>; 3]>) {
        let Some(part) = assemblies.last_mut().and_then(|a| a.parts.last_mut()) else {
            rows.clear();
            return;
        };
        for r in std::mem::take(rows).into_values() {
            if let [Some(a), Some(b), Some(c)] = r {
                part.operators.push(matrix(a, b, c));
            }
        }
    }
    for line in text.lines().filter(|l| l.starts_with("REMARK 350")) {
        let body = line.get(10..).unwrap_or("").trim();
        if let Some(id) = body.strip_prefix("BIOMOLECULE:") {
            flush(&mut assemblies, &mut rows);
            assemblies.push(Assembly { id: id.trim().to_string(), details: None, parts: Vec::new() });
        } else if let Some(unit) = body
            .strip_prefix("AUTHOR DETERMINED BIOLOGICAL UNIT:")
            .or_else(|| body.strip_prefix("SOFTWARE DETERMINED QUATERNARY STRUCTURE:"))
        {
            if let Some(a) = assemblies.last_mut()
                && a.details.is_none()
            {
                a.details = Some(unit.trim().to_lowercase());
            }
        } else if let Some(list) = body.strip_prefix("APPLY THE FOLLOWING TO CHAINS:") {
            flush(&mut assemblies, &mut rows);
            if let Some(a) = assemblies.last_mut() {
                a.parts.push(Part { chains: chain_list(list), operators: Vec::new() });
            }
        } else if let Some(list) = body.strip_prefix("AND CHAINS:") {
            if let Some(part) = assemblies.last_mut().and_then(|a| a.parts.last_mut()) {
                part.chains.extend(chain_list(list));
            }
        } else if body.starts_with("BIOMT") {
            let fields: Vec<&str> = body.split_whitespace().collect();
            let row = fields[0].strip_prefix("BIOMT").and_then(|n| n.parse::<usize>().ok());
            let numbers: Vec<f32> = fields.iter().skip(2).filter_map(|f| f.parse().ok()).collect();
            if let (Some(row @ 1..=3), [a, b, c, t], Some(serial)) = (row, numbers.as_slice(), fields.get(1)) {
                rows.entry(serial.to_string()).or_default()[row - 1] = Some([*a, *b, *c, *t]);
            }
        }
    }
    flush(&mut assemblies, &mut rows);
    assemblies.retain(|a| a.parts.iter().any(|p| !p.operators.is_empty() && !p.chains.is_empty()));
    assemblies
}

fn chain_list(list: &str) -> Vec<String> {
    list.split(',').map(str::trim).filter(|c| !c.is_empty()).map(str::to_string).collect()
}

/// A transform from three rows of `[r1 r2 r3 t]`.
fn matrix(a: [f32; 4], b: [f32; 4], c: [f32; 4]) -> Mat4 {
    Mat4::from_cols(
        Vec4::new(a[0], b[0], c[0], 0.0),
        Vec4::new(a[1], b[1], c[1], 0.0),
        Vec4::new(a[2], b[2], c[2], 0.0),
        Vec4::new(a[3], b[3], c[3], 1.0),
    )
}

// ----------------------------------------------------------------- mmCIF

/// Assemblies from `_pdbx_struct_assembly_gen` and `_pdbx_struct_oper_list`,
/// with chains given as the author chain ids the atoms are read with.
pub fn from_cif(text: &str) -> Vec<Assembly> {
    let mut operators: HashMap<String, Mat4> = HashMap::new();
    let tags = [
        "id", "matrix[1][1]", "matrix[1][2]", "matrix[1][3]", "vector[1]", "matrix[2][1]", "matrix[2][2]",
        "matrix[2][3]", "vector[2]", "matrix[3][1]", "matrix[3][2]", "matrix[3][3]", "vector[3]",
    ];
    each_row(text, "_pdbx_struct_oper_list", &tags, |v| {
        let n: Vec<f32> = v[1..].iter().filter_map(|x| x.as_deref()?.parse().ok()).collect();
        if let (Some(id), [a1, a2, a3, at, b1, b2, b3, bt, c1, c2, c3, ct]) = (&v[0], n.as_slice()) {
            operators.insert(id.to_string(), matrix([*a1, *a2, *a3, *at], [*b1, *b2, *b3, *bt], [*c1, *c2, *c3, *ct]));
        }
    });

    let mut details: HashMap<String, String> = HashMap::new();
    each_row(text, "_pdbx_struct_assembly", &["id", "oligomeric_details", "details"], |v| {
        if let Some(id) = &v[0]
            && let Some(d) = v[1].as_deref().or(v[2].as_deref())
        {
            details.insert(id.to_string(), d.to_lowercase());
        }
    });

    // Label chain ids (used by the assembly) → the author ids atoms carry.
    let mut auth: HashMap<String, Vec<String>> = HashMap::new();
    each_row(text, "_atom_site", &["label_asym_id", "auth_asym_id"], |v| {
        if let (Some(label), Some(author)) = (&v[0], &v[1]) {
            let list = auth.entry(label.to_string()).or_default();
            if !list.iter().any(|a| a == author.as_ref()) {
                list.push(author.to_string());
            }
        }
    });

    let mut assemblies: Vec<Assembly> = Vec::new();
    each_row(text, "_pdbx_struct_assembly_gen", &["assembly_id", "oper_expression", "asym_id_list"], |v| {
        let (Some(id), Some(expression), Some(list)) = (&v[0], &v[1], &v[2]) else { return };
        let Some(ops) = expand_expression(expression, &operators) else { return };
        let mut chains: Vec<String> = Vec::new();
        for label in chain_list(list) {
            let ids = auth.get(&label).cloned().unwrap_or_else(|| vec![label.clone()]);
            for c in ids {
                if !chains.contains(&c) {
                    chains.push(c);
                }
            }
        }
        let part = Part { chains, operators: ops };
        match assemblies.iter_mut().find(|a| a.id == id.as_ref()) {
            Some(a) => a.parts.push(part),
            None => assemblies.push(Assembly {
                id: id.to_string(),
                details: details.get(id.as_ref()).cloned(),
                parts: vec![part],
            }),
        }
    });
    assemblies
}

/// `1,2,3`, `1-60`, `(1-5)(6-10)`: the operators, a product taken for each
/// combination of the groups (the right-hand one is applied first).
fn expand_expression(expression: &str, operators: &HashMap<String, Mat4>) -> Option<Vec<Mat4>> {
    let mut groups: Vec<&str> = Vec::new();
    if expression.contains('(') {
        for piece in expression.split('(').map(|p| p.trim_end_matches(')').trim()).filter(|p| !p.is_empty()) {
            groups.push(piece);
        }
    } else {
        groups.push(expression.trim());
    }
    let mut result = vec![Mat4::IDENTITY];
    for group in groups {
        let mut ids: Vec<String> = Vec::new();
        for item in group.split(',').map(str::trim).filter(|i| !i.is_empty()) {
            match item.split_once('-') {
                Some((a, b)) => {
                    let (a, b): (i64, i64) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
                    ids.extend((a..=b).map(|i| i.to_string()));
                }
                None => ids.push(item.to_string()),
            }
        }
        let mats: Vec<Mat4> = ids.iter().map(|i| operators.get(i).copied()).collect::<Option<_>>()?;
        result = result.iter().flat_map(|left| mats.iter().map(move |right| *left * *right)).collect();
    }
    Some(result)
}

/// Call `f` with the `wanted` columns of each row of a category, in either
/// the `loop_` form or the one-row `_tag value` form. Missing columns and
/// the `?` and `.` placeholders come through as `None`.
fn each_row(text: &str, category: &str, wanted: &[&str], mut f: impl FnMut(&[Option<Cow<str>>])) {
    let prefix = format!("{category}.");
    let mut lines = text.lines().peekable();
    // The one-row form collects its tags here.
    let mut single: Vec<Option<Cow<str>>> = vec![None; wanted.len()];
    let mut single_seen = false;
    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if trimmed == "loop_" {
            let mut tags: Vec<&str> = Vec::new();
            while let Some(next) = lines.peek() {
                let t = next.trim();
                if t.starts_with('_') {
                    tags.push(t.split_whitespace().next().unwrap_or(t));
                    lines.next();
                } else {
                    break;
                }
            }
            if !tags.first().is_some_and(|t| t.starts_with(&prefix)) {
                continue;
            }
            let columns: Vec<Option<usize>> = wanted
                .iter()
                .map(|w| tags.iter().position(|t| t.strip_prefix(&prefix) == Some(*w)))
                .collect();
            let mut row: Vec<Cow<str>> = Vec::with_capacity(tags.len());
            while let Some(next) = lines.peek() {
                let t = next.trim_start();
                if t.starts_with('_') || t.starts_with("loop_") || t.starts_with("data_") || t.starts_with('#') {
                    break;
                }
                let next = lines.next().unwrap_or("");
                if next.starts_with(';') {
                    row.push(Cow::Owned(text_field(next, &mut lines)));
                } else {
                    row.extend(tokens(next).into_iter().map(Cow::Borrowed));
                }
                while row.len() >= tags.len() {
                    let values: Vec<Option<Cow<str>>> =
                        columns.iter().map(|c| c.and_then(|c| present(&row[c]))).collect();
                    f(&values);
                    row.drain(..tags.len());
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix(&prefix) {
            let (tag, value) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
            let value: Cow<str> = if !value.trim().is_empty() {
                Cow::Owned(tokens(value).first().copied().unwrap_or("").to_string())
            } else if lines.peek().is_some_and(|l| l.starts_with(';')) {
                let first = lines.next().unwrap_or("");
                Cow::Owned(text_field(first, &mut lines))
            } else {
                Cow::Owned(lines.next().map(|l| tokens(l).first().copied().unwrap_or("").to_string()).unwrap_or_default())
            };
            if let Some(i) = wanted.iter().position(|w| *w == tag) {
                single[i] = present(&value);
            }
            single_seen = true;
        }
    }
    if single_seen {
        f(&single);
    }
}

fn present<'a>(value: &Cow<'a, str>) -> Option<Cow<'a, str>> {
    (value != "?" && value != ".").then(|| value.clone())
}

/// A `;`-delimited text field starting on `first`, joined into one line.
fn text_field<'a>(first: &'a str, lines: &mut std::iter::Peekable<std::str::Lines<'a>>) -> String {
    let mut out = first[1..].trim().to_string();
    for line in lines.by_ref() {
        if line.starts_with(';') {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(line.trim());
    }
    out
}

/// Whitespace-separated values, with `'...'` and `"..."` quoting.
fn tokens(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let quote = bytes[i];
        if quote == b'\'' || quote == b'"' {
            // A quote ends a value only when whitespace or the line end follows.
            let start = i + 1;
            let mut j = start;
            while j < bytes.len() && !(bytes[j] == quote && bytes.get(j + 1).is_none_or(|b| b.is_ascii_whitespace())) {
                j += 1;
            }
            out.push(&line[start..j.min(bytes.len())]);
            i = j + 1;
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(&line[start..i]);
        }
    }
    out
}

// ----------------------------------------------------------------- build

/// Chain ids a PDB file can hold, in the order new copies take them.
const CHAIN_IDS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

/// The assembly as one structure: each copy placed by its operator, then by
/// `transform` (where the deposited model sits in the scene). The first
/// copy of a chain keeps its id; the others take free ones.
pub fn build(structure: &Structure, assembly: &Assembly, transform: Mat4) -> Result<Structure> {
    let present: HashSet<&str> = structure.residues.iter().map(|r| r.chain.as_str()).collect();
    let total: usize = assembly
        .parts
        .iter()
        .map(|p| p.operators.len() * p.chains.iter().filter(|c| present.contains(c.as_str())).count())
        .sum();
    if total == 0 {
        bail!("none of the chains assembly {} uses ({}) are in this structure", assembly.id, assembly_chains(assembly));
    }
    if total > CHAIN_IDS.len() {
        bail!(
            "assembly {} has {total} chains, more than a PDB file can name ({}); open RCSB's assembly file instead",
            assembly.id,
            CHAIN_IDS.len()
        );
    }
    let mut free: Vec<char> = CHAIN_IDS.chars().filter(|c| !present.contains(c.to_string().as_str())).collect();
    free.reverse();
    let mut kept: HashSet<String> = HashSet::new();

    let mut out = Structure { name: structure.name.clone(), ..Default::default() };
    // Copy by copy, so a fibril comes out layer after layer.
    for part in &assembly.parts {
        for op in &part.operators {
            let placement = transform * *op;
            for chain in part.chains.iter().filter(|c| present.contains(c.as_str())) {
                let id = if kept.insert(chain.clone()) {
                    chain.clone()
                } else {
                    free.pop().context("ran out of chain ids")?.to_string()
                };
                for residue in structure.residues.iter().filter(|r| &r.chain == chain) {
                    let first = out.atoms.len() as u32;
                    let index = out.residues.len() as u32;
                    for atom in &structure.atoms[residue.atoms.start as usize..residue.atoms.end as usize] {
                        let mut atom = atom.clone();
                        atom.position = placement.transform_point3(atom.position);
                        atom.residue = index;
                        out.atoms.push(atom);
                    }
                    out.residues.push(Residue {
                        chain: id.clone(),
                        atoms: first..out.atoms.len() as u32,
                        ..residue.clone()
                    });
                }
            }
        }
    }
    out.bonds = perceive_bonds(&out.atoms);
    Ok(out)
}

fn assembly_chains(assembly: &Assembly) -> String {
    assembly.parts.iter().flat_map(|p| p.chains.iter().cloned()).collect::<Vec<_>>().join(", ")
}

/// For a helical assembly such as a fibril: the rise (Å, along the screw
/// axis) and twist (degrees) of the first operator that moves anything.
pub fn screw(assembly: &Assembly) -> Option<(f32, f32)> {
    let op = assembly.parts.iter().flat_map(|p| p.operators.iter()).find(|m| !m.abs_diff_eq(Mat4::IDENTITY, 1e-4))?;
    let (x, y, z) = (op.x_axis, op.y_axis, op.z_axis);
    let translation = op.w_axis.truncate();
    // The rotation axis is the antisymmetric part of the rotation matrix.
    let axis = Vec3::new(y.z - z.y, z.x - x.z, x.y - y.x);
    let trace = x.x + y.y + z.z;
    let twist = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees();
    let rise = if axis.length() < 1e-6 { translation.length() } else { translation.dot(axis.normalize()).abs() };
    Some((rise, twist))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PDB: &str = "\
REMARK 350 BIOMOLECULE: 1
REMARK 350 AUTHOR DETERMINED BIOLOGICAL UNIT: TRIMERIC
REMARK 350 APPLY THE FOLLOWING TO CHAINS: A, B
REMARK 350   BIOMT1   1  1.000000  0.000000  0.000000        0.00000
REMARK 350   BIOMT2   1  0.000000  1.000000  0.000000        0.00000
REMARK 350   BIOMT3   1  0.000000  0.000000  1.000000        0.00000
REMARK 350   BIOMT1   2  1.000000  0.000000  0.000000        0.00000
REMARK 350   BIOMT2   2  0.000000  1.000000  0.000000        0.00000
REMARK 350   BIOMT3   2  0.000000  0.000000  1.000000        4.80000
REMARK 350   BIOMT1   3  1.000000  0.000000  0.000000        0.00000
REMARK 350   BIOMT2   3  0.000000  1.000000  0.000000        0.00000
REMARK 350   BIOMT3   3  0.000000  0.000000  1.000000       -4.80000
";

    fn two_chains() -> Structure {
        let text = "\
ATOM      1  CA  GLY A   1       0.000   0.000   0.000  1.00 10.00           C
ATOM      2  CA  GLY A   2       3.800   0.000   0.000  1.00 10.00           C
ATOM      3  CA  GLY B   1       0.000   9.000   0.000  1.00 10.00           C
END
";
        let dir = std::env::temp_dir().join(format!("openmols-assembly-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("two.pdb");
        std::fs::write(&path, text).unwrap();
        let s = Structure::load(&path).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        s
    }

    #[test]
    fn reads_biomt_records() {
        let a = from_pdb(PDB);
        assert_eq!(a.len(), 1);
        assert_eq!(a[0].details.as_deref(), Some("trimeric"));
        assert_eq!(a[0].parts[0].chains, ["A", "B"]);
        assert_eq!(a[0].copies(), 3);
        assert!(!a[0].is_trivial());
        assert!((a[0].parts[0].operators[1].transform_point3(Vec3::ZERO).z - 4.8).abs() < 1e-5);
        let (rise, twist) = screw(&a[0]).unwrap();
        assert!((rise - 4.8).abs() < 1e-5 && twist.abs() < 1e-3);
    }

    #[test]
    fn builds_layers_with_their_own_chains() {
        let assembly = &from_pdb(PDB)[0];
        let built = build(&two_chains(), assembly, Mat4::IDENTITY).unwrap();
        assert_eq!(built.atoms.len(), 9);
        let chains: Vec<&str> = built.residues.iter().map(|r| r.chain.as_str()).collect();
        assert_eq!(chains, ["A", "A", "B", "C", "C", "D", "E", "E", "F"]);
        // The second layer sits 4.8 Å up the axis.
        assert!((built.atoms[3].position.z - 4.8).abs() < 1e-4);
        assert!((built.atoms[6].position.z + 4.8).abs() < 1e-4);
    }

    #[test]
    fn reads_mmcif_with_label_chains_mapped_to_author_chains() {
        let cif = "\
data_TEST
#
_pdbx_struct_assembly.id                   1
_pdbx_struct_assembly.details              author_defined_assembly
_pdbx_struct_assembly.oligomeric_details   trimeric
#
_pdbx_struct_assembly_gen.assembly_id       1
_pdbx_struct_assembly_gen.oper_expression   1,2,3
_pdbx_struct_assembly_gen.asym_id_list      A,B
#
loop_
_pdbx_struct_oper_list.id
_pdbx_struct_oper_list.type
_pdbx_struct_oper_list.name
_pdbx_struct_oper_list.matrix[1][1]
_pdbx_struct_oper_list.matrix[1][2]
_pdbx_struct_oper_list.matrix[1][3]
_pdbx_struct_oper_list.vector[1]
_pdbx_struct_oper_list.matrix[2][1]
_pdbx_struct_oper_list.matrix[2][2]
_pdbx_struct_oper_list.matrix[2][3]
_pdbx_struct_oper_list.vector[2]
_pdbx_struct_oper_list.matrix[3][1]
_pdbx_struct_oper_list.matrix[3][2]
_pdbx_struct_oper_list.matrix[3][3]
_pdbx_struct_oper_list.vector[3]
1 'identity operation' 1_555 1 0 0 0 0 1 0 0 0 0 1 0
2 'helical symmetry operation' ? 1 0 0 0 0 1 0 0 0 0 1 4.8
3 'helical symmetry operation' ? 1 0 0 0 0 1 0 0 0 0 1 -4.8
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.label_asym_id
_atom_site.auth_asym_id
ATOM 1 A A
ATOM 2 B A
#
";
        let a = from_cif(cif);
        assert_eq!(a.len(), 1);
        assert_eq!(a[0].details.as_deref(), Some("trimeric"));
        assert_eq!(a[0].parts[0].chains, ["A"], "label B is a ligand on author chain A");
        assert_eq!(a[0].copies(), 3);
        assert!((a[0].parts[0].operators[2].transform_point3(Vec3::ZERO).z + 4.8).abs() < 1e-5);
    }

    #[test]
    fn expands_ranges_and_products() {
        let ops: HashMap<String, Mat4> = (1..=4)
            .map(|i| (i.to_string(), Mat4::from_translation(Vec3::new(i as f32, 0.0, 0.0))))
            .collect();
        assert_eq!(expand_expression("1-3", &ops).unwrap().len(), 3);
        assert_eq!(expand_expression("(1,2)(3-4)", &ops).unwrap().len(), 4);
        assert!(expand_expression("1,9", &ops).is_none());
    }

    #[test]
    fn deposited_model_alone_is_trivial() {
        let one = "REMARK 350 BIOMOLECULE: 1\nREMARK 350 APPLY THE FOLLOWING TO CHAINS: A\n\
REMARK 350   BIOMT1   1  1.0 0.0 0.0 0.0\nREMARK 350   BIOMT2   1  0.0 1.0 0.0 0.0\nREMARK 350   BIOMT3   1  0.0 0.0 1.0 0.0\n";
        assert!(from_pdb(one)[0].is_trivial());
    }
}
