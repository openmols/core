//! Growing a ligand: bonding a fragment onto a chosen hydrogen with RDKit,
//! leaving every atom the ligand already had exactly where it sits in the
//! pocket.
//!
//! Follows the `molbuild` pattern: the molecules only ever travel in files, a
//! failure writes `error.txt` and exits 0 so the log stays readable, and
//! `notes.txt` records what the script had to decide for itself.

use anyhow::{Result, ensure};

/// The script run in the job folder.
pub const SCRIPT: &str = include_str!("attach.py");
pub const SCRIPT_FILE: &str = "attach.py";
/// The ligand as one SDF record, in the coordinates it is being built in.
pub const LIGAND_FILE: &str = "ligand.sdf";
/// The fragment's SMILES, with its one `[*]`.
pub const FRAGMENT_FILE: &str = "fragment.smi";
/// Which hydrogen of the ligand the fragment replaces, 0-based.
pub const ATOM_FILE: &str = "atom.txt";
/// Protein atoms near the site, so the fragment can be turned away from the
/// pocket wall. Absent when the ligand is alone in the scene.
pub const POCKET_FILE: &str = "pocket.pdb";
pub const NAME_FILE: &str = "name.txt";
pub const OUTPUT: &str = "molecule.sdf";
/// One line per atom of the result: the index it had in the ligand, or `-` for
/// an atom the fragment brought.
pub const MAP: &str = "map.txt";
pub const NOTES: &str = "notes.txt";
pub const ERROR: &str = "error.txt";

/// The job's `tool` name in the project.
pub const TOOL: &str = "fragment";

#[derive(Clone, Debug)]
pub struct Input {
    /// One SDF record with explicit hydrogens, in world coordinates.
    pub ligand: String,
    /// Fragment SMILES carrying exactly one `[*]`.
    pub fragment: String,
    /// 0-based index of the hydrogen being replaced.
    pub hydrogen: usize,
    /// Nearby protein atoms as PDB, or empty.
    pub pocket: String,
    /// What to call the result.
    pub name: String,
}

impl Input {
    /// The files written into the job folder before the container starts.
    pub fn files(&self) -> Vec<(&'static str, String)> {
        let mut files = vec![
            (LIGAND_FILE, self.ligand.clone()),
            (FRAGMENT_FILE, self.fragment.clone()),
            (ATOM_FILE, self.hydrogen.to_string()),
            (NAME_FILE, self.name.clone()),
        ];
        if !self.pocket.trim().is_empty() {
            files.push((POCKET_FILE, self.pocket.clone()));
        }
        files
    }

    /// The shell command. Neither molecule ever travels on the command line:
    /// a ligand is thousands of characters and a shell would mangle it.
    pub fn command(&self) -> String {
        format!("python {SCRIPT_FILE}")
    }
}

/// Catch obvious slips before a container is started.
pub fn check(input: &Input) -> Result<()> {
    ensure!(input.ligand.contains("$$$$") || input.ligand.lines().count() > 4, "the ligand is not an SDF record");
    // The same charset and bracket rules every SMILES sent to RDKit must meet.
    let (smiles, _) = crate::molbuild::parse_smiles(&input.fragment)?;
    let stars = smiles.matches('*').count();
    ensure!(
        stars == 1,
        "this fragment has {stars} attachment points: it needs exactly one [*], marking where it bonds to the ligand"
    );
    Ok(())
}

/// Read `map.txt`: for each atom of the result, the index it had in the
/// ligand, or `None` when the fragment brought it.
pub fn parse_map(text: &str) -> Result<Vec<Option<usize>>> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "-" {
            out.push(None);
        } else {
            out.push(Some(line.parse().map_err(|_| {
                anyhow::anyhow!("line {} of {MAP} is '{line}', expected an atom index or '-'", n + 1)
            })?));
        }
    }
    ensure!(!out.is_empty(), "{MAP} is empty, so the new atoms cannot be told apart");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input() -> Input {
        Input {
            ligand: "mol\n\n\n  2  1  0  0  0  0  0  0  0  0999 V2000\n$$$$\n".into(),
            fragment: "[*]c1ccccc1".into(),
            hydrogen: 23,
            pocket: String::new(),
            name: "ligand + phenyl".into(),
        }
    }

    /// The invariant `molbuild` holds to as well: a molecule is far too long
    /// for a command line, and a shell would eat its brackets.
    #[test]
    fn the_command_never_contains_the_molecule() {
        let input = input();
        assert_eq!(input.command(), "python attach.py");
        assert!(!input.command().contains("c1ccccc1"));
    }

    #[test]
    fn the_pocket_is_only_sent_when_there_is_one() {
        let names: Vec<&str> = input().files().iter().map(|(n, _)| *n).collect();
        assert_eq!(names, ["ligand.sdf", "fragment.smi", "atom.txt", "name.txt"]);

        let with = Input { pocket: "ATOM      1  N   ALA A   1\n".into(), ..input() };
        assert!(with.files().iter().any(|(n, _)| *n == "pocket.pdb"));
        // The hydrogen travels as its own file, not as an argument.
        let (_, atom) = with.files().into_iter().find(|(n, _)| *n == "atom.txt").unwrap();
        assert_eq!(atom, "23");
    }

    #[test]
    fn a_fragment_without_one_attachment_point_is_refused() {
        assert!(check(&input()).is_ok());
        for bad in ["c1ccccc1", "[*]C[*]", "", "[*]C(C"] {
            let e = check(&Input { fragment: bad.into(), ..input() }).unwrap_err().to_string();
            assert!(!e.is_empty(), "{bad:?} should be refused");
        }
        assert!(check(&Input { ligand: "x".into(), ..input() }).is_err());
    }

    /// The guarantee the whole feature rests on: a ligand sitting in a pocket
    /// it was docked into must come back in exactly the same place.
    ///
    /// Needs Docker and the image; run with `cargo test -p jobs -- --ignored`.
    #[test]
    #[ignore]
    fn growing_a_ligand_leaves_every_atom_it_had_where_it_was() {
        let root = std::env::temp_dir().join("openmols-attach-test");
        let dir = root.join("jobs/attach");
        std::fs::create_dir_all(&dir).unwrap();
        let ligand = include_str!("../../../assets/MK1_ideal.sdf");
        let input = Input {
            ligand: ligand.to_string(),
            fragment: "[*]c1ccccc1".into(),
            // A hydrogen on a carbon of indinavir.
            hydrogen: 49,
            pocket: String::new(),
            name: "MK1 + phenyl".into(),
        };
        check(&input).unwrap();
        std::fs::write(dir.join(SCRIPT_FILE), SCRIPT).unwrap();
        for (name, body) in input.files() {
            std::fs::write(dir.join(name), body).unwrap();
        }

        let spec = crate::RunSpec {
            limits: crate::Limits::default(),
            image: crate::AUTODOCK,
            project_root: root.clone(),
            job_dir: "jobs/attach".into(),
            command: input.command(),
            name: "openmols-attach-test".into(),
        };
        assert_eq!(crate::run(&spec).unwrap(), 0);
        if let Ok(why) = std::fs::read_to_string(dir.join(ERROR)) {
            panic!("the script refused: {why}");
        }

        let before = molecule::sdf::parse(ligand).unwrap();
        let after = molecule::sdf::parse(&std::fs::read_to_string(dir.join(OUTPUT)).unwrap()).unwrap();
        let map = parse_map(&std::fs::read_to_string(dir.join(MAP)).unwrap()).unwrap();
        assert_eq!(map.len(), after.atoms.len());

        // Phenyl brings 11 atoms and the hydrogen it replaces goes.
        assert_eq!(after.atoms.len(), before.atoms.len() - 1 + 11);
        assert_eq!(map.iter().filter(|m| m.is_none()).count(), 11);

        let mut worst = 0.0f32;
        for (i, source) in map.iter().enumerate() {
            let Some(source) = *source else { continue };
            assert_eq!(after.atoms[i].element, before.atoms[source].element, "atom {i} changed element");
            worst = worst.max(after.atoms[i].position.distance(before.atoms[source].position));
        }
        assert!(worst < 1e-3, "an inherited atom moved {worst} Å; the docked pose was not preserved");

        let notes = std::fs::read_to_string(dir.join(NOTES)).unwrap();
        assert!(notes.contains("added 11 atoms"), "{notes}");
        assert!(notes.contains("about the new bond"), "{notes}");
    }

    #[test]
    fn the_map_says_which_atoms_are_new() {
        let map = parse_map("0\n1\n-\n-\n4\n").unwrap();
        assert_eq!(map, [Some(0), Some(1), None, None, Some(4)]);
        assert_eq!(map.iter().filter(|m| m.is_none()).count(), 2);
        assert!(parse_map("0\nhello\n").is_err());
        assert!(parse_map("").is_err());
    }
}
