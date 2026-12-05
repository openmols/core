//! The fragments a ligand can be grown with: a curated set that ships with
//! openmols, and whatever the user keeps in their own folder.
//!
//! Each fragment is a SMILES carrying exactly one `[*]`, which marks where the
//! bond to the ligand is made. SMILES rather than a 3D file because the
//! fragment's shape is built in the pocket when it is attached, so stored
//! coordinates would only be thrown away; and a text table is something a
//! chemist can add a line to.
//!
//! Nothing here reads the filesystem: [`parse_library`] takes text, so the app
//! decides which files to offer it.

use anyhow::{Result, bail, ensure};

/// The set that ships with openmols.
const BUNDLED: &str = include_str!("../../../assets/fragments.tsv");

/// Characters a SMILES may use, as `jobs::molbuild::parse_smiles` requires of
/// anything sent to RDKit.
const ALLOWED: &str = "()[]=#$:.+-@/\\%*";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fragment {
    pub name: String,
    /// SMILES with exactly one `[*]`: the atom bonded to the ligand.
    pub smiles: String,
    /// `alkyl`, `halogen`, `polar`, `basic`, `acidic`, `aryl`, `heteroaryl`,
    /// `saturated ring`.
    pub class: String,
    /// One line for a chemist: what it is for, or what it costs.
    pub note: String,
}

/// The fragments openmols ships with.
pub fn bundled() -> Vec<Fragment> {
    // The bundled table is covered by a test, so a bad line is a build-time
    // failure rather than something to report at runtime.
    parse_library(BUNDLED).map(|(good, _)| good).unwrap_or_default()
}

/// Read a fragment table: tab-separated `name`, `smiles`, `class`, `note`.
/// Blank lines and lines starting with `#` are ignored.
///
/// Returns the fragments that are usable and a complaint for each line that is
/// not, because one typo in a user's file must not hide the rest of it.
pub fn parse_library(text: &str) -> Result<(Vec<Fragment>, Vec<String>)> {
    let mut good = Vec::new();
    let mut bad = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim_end();
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let mut columns = line.split('\t').map(str::trim);
        let (Some(name), Some(smiles)) = (columns.next(), columns.next()) else {
            bad.push(format!("line {}: expected name and SMILES separated by a tab", n + 1));
            continue;
        };
        let fragment = Fragment {
            name: name.to_string(),
            smiles: smiles.to_string(),
            class: columns.next().unwrap_or("other").to_string(),
            note: columns.next().unwrap_or_default().to_string(),
        };
        match check(&fragment) {
            Ok(()) => good.push(fragment),
            Err(e) => bad.push(format!("line {}: {e:#}", n + 1)),
        }
    }
    if good.is_empty() && bad.is_empty() {
        bail!("this file holds no fragments");
    }
    Ok((good, bad))
}

/// Is this fragment usable? Checked here so a bad one never reaches RDKit,
/// where the failure would come back as a container log.
pub fn check(fragment: &Fragment) -> Result<()> {
    ensure!(!fragment.name.trim().is_empty(), "a fragment needs a name");
    let smiles = fragment.smiles.trim();
    ensure!(!smiles.is_empty(), "'{}' has no SMILES", fragment.name);
    ensure!(smiles.len() <= 200, "'{}' has an improbably long SMILES", fragment.name);

    let stars = smiles.matches('*').count();
    ensure!(
        stars == 1,
        "'{}' has {stars} attachment points ({}): a fragment needs exactly one [*], marking where it bonds to the ligand",
        fragment.name,
        smiles
    );
    if let Some(bad) = smiles.chars().find(|c| !c.is_ascii_alphanumeric() && !ALLOWED.contains(*c)) {
        bail!("'{}' has '{bad}' in its SMILES, which is not valid there", fragment.name);
    }
    for (open, close) in [('(', ')'), ('[', ']')] {
        let mut depth = 0i32;
        for c in smiles.chars() {
            depth += i32::from(c == open) - i32::from(c == close);
            ensure!(depth >= 0, "'{}' closes a '{close}' it never opened", fragment.name);
        }
        ensure!(depth == 0, "'{}' leaves a '{open}' unclosed", fragment.name);
    }
    ensure!(
        smiles.chars().any(|c| c.is_ascii_alphabetic()),
        "'{}' has no atoms besides its attachment point",
        fragment.name
    );
    Ok(())
}

/// Fragments whose name, class, note or SMILES contains every word of the
/// query, ignoring case. An empty query keeps everything.
pub fn search<'a>(all: &'a [Fragment], query: &str) -> Vec<&'a Fragment> {
    let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
    all.iter()
        .filter(|f| {
            let haystack = format!("{} {} {} {}", f.name, f.class, f.note, f.smiles).to_lowercase();
            words.iter().all(|w| haystack.contains(w))
        })
        .collect()
}

/// The classes present, in the order they first appear, for the filter chips.
pub fn classes(all: &[Fragment]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for f in all {
        if !out.contains(&f.class) {
            out.push(f.class.clone());
        }
    }
    out
}

/// Add `extra` to `base`, a fragment of the same name replacing the one
/// already there, so a user's file can correct the bundled set.
pub fn merge(base: Vec<Fragment>, extra: Vec<Fragment>) -> Vec<Fragment> {
    let mut all = base;
    for f in extra {
        match all.iter_mut().find(|b| b.name.eq_ignore_ascii_case(&f.name)) {
            Some(existing) => *existing = f,
            None => all.push(f),
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_bundled_fragment_is_usable() {
        let (good, bad) = parse_library(BUNDLED).expect("the bundled table parses");
        assert!(bad.is_empty(), "the bundled table has bad lines: {bad:?}");
        assert_eq!(good.len(), 43);
        for f in &good {
            check(f).unwrap_or_else(|e| panic!("{}: {e:#}", f.name));
            assert!(!f.note.is_empty(), "{} has no note for the chemist", f.name);
        }
        // No two fragments share a name, or the user's override would be ambiguous.
        let mut names: Vec<&str> = good.iter().map(|f| f.name.as_str()).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(names.len(), before, "two fragments share a name");
        // The classes are the ones the panel offers as filters.
        let known = ["alkyl", "halogen", "polar", "basic", "acidic", "aryl", "heteroaryl", "saturated ring"];
        for f in &good {
            assert!(known.contains(&f.class.as_str()), "{} has an unknown class '{}'", f.name, f.class);
        }
        // The set covers what a chemist reaches for first.
        for wanted in ["Methyl", "Fluoro", "Phenyl", "Morpholin-4-yl", "Carboxylic acid", "Trifluoromethyl"] {
            assert!(good.iter().any(|f| f.name == wanted), "the set is missing {wanted}");
        }
    }

    #[test]
    fn a_bad_line_is_reported_without_losing_the_rest() {
        let text = "# a comment\n\
            Good\t[*]C\talkyl\tfine\n\
            Two stars\t[*]C[*]\talkyl\tno\n\
            No star\tCC\talkyl\tno\n\
            Unbalanced\t[*]C(C\talkyl\tno\n\
            \n\
            Also good\t[*]O\tpolar\tfine\n";
        let (good, bad) = parse_library(text).unwrap();
        assert_eq!(good.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["Good", "Also good"]);
        assert_eq!(bad.len(), 3);
        assert!(bad[0].contains("line 3") && bad[0].contains("2 attachment points"), "{:?}", bad[0]);
        assert!(bad[1].contains("line 4") && bad[1].contains("0 attachment points"), "{:?}", bad[1]);
        assert!(bad[2].contains("line 5") && bad[2].contains("unclosed"), "{:?}", bad[2]);
        assert!(parse_library("").is_err());
    }

    #[test]
    fn searching_and_filtering() {
        let all = bundled();
        assert_eq!(search(&all, "").len(), all.len());
        let f = search(&all, "MORPHOLINE");
        assert!(f.is_empty(), "the name is morpholin-4-yl; search does not guess");
        let f = search(&all, "morpholin");
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].class, "saturated ring");
        // Several words must all match, and a class works as a query.
        assert!(search(&all, "halogen").len() >= 4);
        assert!(search(&all, "pyridin acceptor").iter().all(|f| f.name.contains("Pyridin")));
        assert!(classes(&all).contains(&"heteroaryl".to_string()));
    }

    #[test]
    fn a_user_fragment_can_replace_a_bundled_one() {
        let mine = Fragment {
            name: "methyl".into(), // different case on purpose
            smiles: "[*]C".into(),
            class: "alkyl".into(),
            note: "my own note".into(),
        };
        let merged = merge(bundled(), vec![mine]);
        assert_eq!(merged.len(), 43, "replaced, not added");
        let found = merged.iter().find(|f| f.name.eq_ignore_ascii_case("methyl")).unwrap();
        assert_eq!(found.note, "my own note");

        let new = Fragment { name: "Selenomethyl".into(), smiles: "[*][Se]C".into(), class: "other".into(), note: "x".into() };
        assert_eq!(merge(bundled(), vec![new]).len(), 44);
    }
}
