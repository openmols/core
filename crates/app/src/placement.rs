//! Why an object is where it is.
//!
//! A position in a scene is a claim, and the claims differ enormously in strength:
//! assembly operators from a cryo-EM entry are experiment, a docking pose is a ranked
//! guess, a tidied grid means nothing at all. They look identical on screen.
//!
//! So every object carries where its placement came from, in its own words, and the scene
//! shows it. Without this a docked guess and a deposited assembly are indistinguishable
//! three weeks later, which is how a figure becomes a claim nobody can trace.

use serde::{Deserialize, Serialize};

/// Where a placement came from, strongest first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// As the file has it. Nothing was placed.
    #[default]
    File,
    /// Symmetry or assembly operators from the entry: experiment.
    Assembly,
    /// Superposed onto a homologous complex, so the position is inherited from that
    /// entry's experiment.
    Template,
    /// Superposed onto another object in this scene.
    Superposed,
    /// A docking pose: ranked, not shown to exist.
    Docked,
    /// Found by a linker-reach search: a demonstration that shape does not rule it out.
    Tethered,
    /// Brought into contact by a rule of thumb. A starting pose, not a claim.
    Heuristic,
    /// Moved by hand.
    Manual,
    /// Laid out to be seen. Says nothing about biology.
    Tidied,
}

impl Source {
    pub fn label(self) -> &'static str {
        match self {
            Source::File => "as deposited",
            Source::Assembly => "assembly",
            Source::Template => "homology template",
            Source::Superposed => "superposed",
            Source::Docked => "docked",
            Source::Tethered => "tether search",
            Source::Heuristic => "brought into contact",
            Source::Manual => "moved by hand",
            Source::Tidied => "tidied",
        }
    }

    /// Does this position rest on an experiment? Everything else is a model, and the
    /// scene marks it as one.
    pub fn is_measured(self) -> bool {
        matches!(self, Source::File | Source::Assembly | Source::Template)
    }
}

/// Where an object's position came from, what it rests on, and what it cost.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Placement {
    #[serde(default)]
    pub source: Source,
    /// What the placement rests on: the entry and operators, the template and its
    /// identity, the job and rank. Empty for a file's own coordinates.
    #[serde(default)]
    pub evidence: String,
    /// The numbers that qualify it: interface score, RMSD, clashes and span.
    #[serde(default)]
    pub score: Option<String>,
}

impl Placement {
    pub fn new(source: Source, evidence: impl Into<String>) -> Self {
        Self { source, evidence: evidence.into(), score: None }
    }

    pub fn with_score(mut self, score: impl Into<String>) -> Self {
        self.score = Some(score.into());
        self
    }

    pub fn file() -> Self {
        Self::default()
    }

    pub fn manual() -> Self {
        Self::new(Source::Manual, "")
    }

    pub fn tidied() -> Self {
        Self::new(Source::Tidied, "laid out to be seen, not to mean anything")
    }

    /// One line for the object bar: `docked · FRODOCK job 7, rank 2 · interface -14.2`.
    pub fn describe(&self) -> String {
        let mut out = String::from(self.source.label());
        if !self.evidence.is_empty() {
            out.push_str(" · ");
            out.push_str(&self.evidence);
        }
        if let Some(score) = &self.score {
            out.push_str(" · ");
            out.push_str(score);
        }
        out
    }

    /// For a written-out pose, so the provenance survives the file leaving openmols.
    pub fn remarks(&self) -> String {
        let mut out = format!("REMARK   placement: {}\n", self.describe());
        if !self.source.is_measured() {
            out.push_str("REMARK   this position is a model, not an experimental observation\n");
        }
        out
    }
}

/// What a project structure's `source` says about where its coordinates sit.
///
/// This is about position, not about how the coordinates themselves were obtained: an MD
/// frame is a model of a molecule, but it sits in its own box and nothing placed it, so
/// its placement is the file's. The distinction is the point — placement provenance
/// answers "who decided where this is", and only that.
pub fn from_source(source: Option<&str>) -> Placement {
    let Some(source) = source else { return Placement::file() };
    let (kind, rest) = source.split_once(':').unwrap_or((source, ""));
    match kind {
        "assembly" => Placement::new(Source::Assembly, format!("the entry's own operators ({rest})")),
        "superpose" => Placement::new(Source::Superposed, rest.to_string()),
        "tether" => Placement::new(Source::Tethered, rest.to_string()),
        "frodock" | "rosetta" | "autodock" => Placement::new(Source::Docked, format!("{kind} {rest}")),
        "pose" => Placement::new(Source::Manual, format!("exported after being posed ({rest})")),
        _ => Placement::file(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_is_not_a_claim_and_says_nothing_more() {
        let p = Placement::file();
        assert_eq!(p.describe(), "as deposited");
        assert!(p.source.is_measured());
        assert!(!p.remarks().contains("is a model"));
    }

    #[test]
    fn a_guess_is_written_out_as_a_guess() {
        let p = Placement::new(Source::Docked, "FRODOCK job 7, rank 2").with_score("interface -14.2");
        assert_eq!(p.describe(), "docked · FRODOCK job 7, rank 2 · interface -14.2");
        assert!(p.remarks().contains("is a model"), "{}", p.remarks());
    }

    #[test]
    fn every_source_has_its_own_words() {
        let all = [
            Source::File,
            Source::Assembly,
            Source::Template,
            Source::Superposed,
            Source::Docked,
            Source::Tethered,
            Source::Heuristic,
            Source::Manual,
            Source::Tidied,
        ];
        let mut labels: Vec<&str> = all.iter().map(|s| s.label()).collect();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), all.len());
        // Only the three that rest on an experiment say so.
        assert_eq!(all.iter().filter(|s| s.is_measured()).count(), 3);
    }

    #[test]
    fn a_structures_source_says_who_placed_it() {
        assert_eq!(from_source(None), Placement::file());
        assert_eq!(from_source(Some("rcsb:8Q53")), Placement::file());
        // An MD frame is a model of a molecule, but nothing placed it: that is the file's.
        assert_eq!(from_source(Some("md:job10-so-far")).source, Source::File);
        assert_eq!(from_source(Some("assembly:2:1")).source, Source::Assembly);
        assert_eq!(from_source(Some("superpose:8A9L-core-chainA")).source, Source::Superposed);
        assert_eq!(from_source(Some("frodock:job7-pose2")).source, Source::Docked);
        assert_eq!(from_source(Some("tether:KAA-18A")).source, Source::Tethered);
        assert!(from_source(Some("assembly:2:1")).evidence.contains("2:1"));
    }

    #[test]
    fn a_placement_survives_a_round_trip_and_an_older_view_without_one() {
        let p = Placement::new(Source::Tethered, "site KAA, linker 18 Å").with_score("0 clashes");
        let json = serde_json::to_string(&p).unwrap();
        assert_eq!(serde_json::from_str::<Placement>(&json).unwrap(), p);
        // A view saved before placements existed reads as "as deposited", not as an error.
        assert_eq!(serde_json::from_str::<Placement>("{}").unwrap(), Placement::file());
    }
}
