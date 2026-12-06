//! 3D shapes for small molecules given as SMILES or as a flat drawing, built
//! with RDKit in the AutoDock image (which already carries it).

use anyhow::{Result, ensure};

/// The script run in the job folder.
pub const SCRIPT: &str = include_str!("build_3d.py");
pub const SCRIPT_FILE: &str = "build_3d.py";
pub const SMILES_FILE: &str = "input.smi";
pub const SDF_FILE: &str = "input.sdf";
pub const NAME_FILE: &str = "name.txt";
pub const OUTPUT: &str = "molecule.sdf";
pub const NOTES: &str = "notes.txt";
pub const ERROR: &str = "error.txt";

/// The job's `tool` name in the project.
pub const TOOL: &str = "molbuild";

/// What the molecule is given as.
#[derive(Clone, Debug)]
pub enum Input {
    Smiles(String),
    /// A MOL/SDF record without a usable 3D shape.
    Sdf(String),
}

impl Input {
    pub fn file(&self) -> (&'static str, &str) {
        match self {
            Input::Smiles(s) => (SMILES_FILE, s),
            Input::Sdf(s) => (SDF_FILE, s),
        }
    }

    /// The shell command. The molecule itself only ever travels in a file.
    pub fn command(&self) -> String {
        let kind = match self {
            Input::Smiles(_) => "smiles",
            Input::Sdf(_) => "sdf",
        };
        format!("python {SCRIPT_FILE} {kind}")
    }
}

/// The SMILES in a pasted string, which may be followed by a name as in
/// `.smi` files. Catches obvious slips before a container is started.
pub fn parse_smiles(pasted: &str) -> Result<(&str, Option<&str>)> {
    let line = pasted.trim();
    ensure!(!line.is_empty(), "type or paste a SMILES");
    ensure!(line.lines().count() == 1, "one molecule at a time: paste a single line");
    let (smiles, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    ensure!(smiles.len() <= 2000, "this SMILES is too long");
    let allowed = |c: char| c.is_ascii_alphanumeric() || "()[]=#$:.+-@/\\%*".contains(c);
    if let Some(bad) = smiles.chars().find(|&c| !allowed(c)) {
        anyhow::bail!("'{bad}' is not part of SMILES");
    }
    for (open, close) in [('(', ')'), ('[', ']')] {
        let count = |c| smiles.chars().filter(|&x| x == c).count();
        ensure!(count(open) == count(close), "unbalanced {open}{close}");
    }
    ensure!(smiles.chars().any(|c| c.is_ascii_alphabetic() || c == '*'), "this has no atoms");
    let name = Some(rest.trim()).filter(|n| !n.is_empty());
    Ok((smiles, name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_smiles_with_an_optional_name() {
        assert_eq!(parse_smiles(" CC(=O)Oc1ccccc1C(=O)O ").unwrap(), ("CC(=O)Oc1ccccc1C(=O)O", None));
        assert_eq!(parse_smiles("CCO\tethyl alcohol").unwrap(), ("CCO", Some("ethyl alcohol")));
        assert!(parse_smiles("[C@@H](N)(O)/C=C/Cl.[Na+]").is_ok());
    }

    #[test]
    fn refuses_obvious_mistakes() {
        for bad in ["", "CC(=O", "C[NH3+", "CCO\nCCN", "aspirin!", "123"] {
            assert!(parse_smiles(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_command_never_contains_the_molecule() {
        let input = Input::Smiles("CCO".into());
        assert_eq!(input.command(), "python build_3d.py smiles");
    }
}
