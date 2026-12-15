//! What a structure is, and why it is in the project.
//!
//! A structure file on its own says almost nothing: open `8a9l.pdb` a month
//! later and the name is all there is. The databases these files come from
//! know a great deal more — what the entry is called, how it was measured and
//! to what resolution, which organism, which proteins the chains are, what was
//! bound — and a simulation knows its engine, force field and conditions. None
//! of that survived the download. This module is the record that does.
//!
//! Three questions, deliberately separate:
//!
//! - **What is it?** [`Kind`] and [`Metadata::title`]: an experiment, a
//!   prediction, a simulation frame, a docked pose. Whether anyone *measured*
//!   this geometry is the first thing to know about it, so it is a field and
//!   not a sentence in a description.
//! - **Where did it come from?** [`Origin`]: the database, the accession, the
//!   URL and the date it was retrieved — enough to go back to the source, and
//!   enough to know how stale the copy is.
//! - **Why is it here?** [`Metadata::purpose`]: the one thing no database can
//!   supply. A project accumulates structures for reasons that are obvious the
//!   day they are added and gone a fortnight later.
//!
//! [`Metadata::facts`] is an ordered list rather than a struct of known fields,
//! because each source has its own vocabulary — a resolution for a crystal, a
//! pLDDT for a prediction, a thermostat for a simulation — and inventing a
//! common schema for them would either lose most of it or be mostly empty.

use serde::{Deserialize, Serialize};

/// What kind of thing a structure is. The distinction that matters is
/// [`Kind::is_measured`]: whether an instrument saw this geometry, or a
/// computer proposed it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Measured: X-ray, cryo-EM, NMR, as deposited.
    Experiment,
    /// Experimental coordinates expanded by the deposited symmetry operators.
    /// Still measured — only the operator count is a choice.
    Assembly,
    /// A structure prediction: AlphaFold, ESMFold, a homology model.
    Prediction,
    /// A frame or average from a simulation.
    Simulation,
    /// A pose from docking.
    Docked,
    /// Built or edited here: a ligand grown in the Build tab, a chain deleted,
    /// a system assembled.
    Built,
    /// Made from another structure in this project by superposition, selection
    /// or another transform.
    Derived,
    /// A file the user brought in, origin unknown to us.
    #[default]
    Imported,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Kind::Experiment => "experiment",
            Kind::Assembly => "assembly",
            Kind::Prediction => "prediction",
            Kind::Simulation => "simulation",
            Kind::Docked => "docked pose",
            Kind::Built => "built here",
            Kind::Derived => "derived",
            Kind::Imported => "imported file",
        }
    }

    /// Did an instrument see this geometry? Only an experiment and its
    /// deposited assembly did. Everything else is a model, however good.
    pub fn is_measured(self) -> bool {
        matches!(self, Kind::Experiment | Kind::Assembly)
    }
}

/// Where a file came from, and when.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Origin {
    /// `RCSB PDB`, `AlphaFold DB`, `ChEMBL`, `PubChem`, or a local path.
    #[serde(default)]
    pub database: String,
    /// The accession there: `8A9L`, `P37840`.
    #[serde(default)]
    pub id: String,
    /// The URL it was downloaded from, so the claim can be checked.
    #[serde(default)]
    pub url: String,
    /// Unix seconds when it was retrieved. A database entry can be superseded;
    /// without this there is no way to know the copy is old.
    #[serde(default)]
    pub retrieved: i64,
}

impl Origin {
    pub fn new(database: &str, id: &str, url: &str, retrieved: i64) -> Self {
        Self { database: database.into(), id: id.into(), url: url.into(), retrieved }
    }

    /// `RCSB PDB 8A9L, retrieved 2026-12-13`
    pub fn describe(&self) -> String {
        let mut s = self.database.clone();
        if !self.id.is_empty() {
            if !s.is_empty() {
                s.push(' ');
            }
            s.push_str(&self.id);
        }
        if self.retrieved > 0 {
            s.push_str(&format!(", retrieved {}", iso_date(self.retrieved)));
        }
        s
    }
}

/// One labelled thing worth knowing, in the source's own vocabulary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fact {
    pub label: String,
    pub value: String,
}

/// Everything known about one structure in the project.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Metadata {
    #[serde(default)]
    pub kind: Kind,
    /// The entry's own one-line description, as the source gives it.
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub origin: Option<Origin>,
    /// Ordered, printable: method, resolution, organism, chains, ligands,
    /// force field, temperature — whatever the source knows.
    #[serde(default)]
    pub facts: Vec<Fact>,
    /// Why this is in the project, in a sentence. Written by whoever or
    /// whatever added it; the user can change it.
    #[serde(default)]
    pub purpose: String,
}

impl Metadata {
    pub fn new(kind: Kind, title: impl Into<String>) -> Self {
        Self { kind, title: title.into(), ..Default::default() }
    }

    pub fn with_origin(mut self, origin: Origin) -> Self {
        self.origin = Some(origin);
        self
    }

    /// Add a fact, ignoring it when the value is empty — so a caller can pass
    /// an optional field straight through without a conditional at every site.
    pub fn fact(mut self, label: &str, value: impl AsRef<str>) -> Self {
        let value = value.as_ref().trim();
        if !value.is_empty() {
            self.facts.push(Fact { label: label.into(), value: value.into() });
        }
        self
    }

    /// Why it is here.
    pub fn because(mut self, purpose: impl Into<String>) -> Self {
        self.purpose = purpose.into();
        self
    }

    pub fn get(&self, label: &str) -> Option<&str> {
        self.facts.iter().find(|f| f.label.eq_ignore_ascii_case(label)).map(|f| f.value.as_str())
    }

    /// One line for a list or a title bar: the kind, then the two or three
    /// facts that place it, then where it came from.
    /// `experiment · cryo-EM 2.3 Å · Homo sapiens · RCSB PDB 8A9L`
    pub fn describe(&self) -> String {
        let mut parts = vec![self.kind.label().to_string()];
        for label in ["method", "resolution", "organism", "engine", "force field"] {
            if let Some(v) = self.get(label) {
                parts.push(v.to_string());
            }
        }
        if let Some(o) = &self.origin {
            let d = o.describe();
            if !d.is_empty() {
                parts.push(d.split(", retrieved").next().unwrap_or(&d).to_string());
            }
        }
        parts.join(" · ")
    }

    /// The full record, for the assistant and the details panel.
    pub fn report(&self) -> String {
        let mut out = String::new();
        if !self.title.is_empty() {
            out.push_str(&self.title);
            out.push('\n');
        }
        out.push_str(self.kind.label());
        if !self.kind.is_measured() {
            out.push_str("  (a model, not an observation)");
        }
        out.push('\n');
        if let Some(o) = &self.origin {
            let d = o.describe();
            if !d.is_empty() {
                out.push_str(&format!("from: {d}\n"));
            }
            if !o.url.is_empty() {
                out.push_str(&format!("url: {}\n", o.url));
            }
        }
        for f in &self.facts {
            out.push_str(&format!("{}: {}\n", f.label, f.value));
        }
        if !self.purpose.is_empty() {
            out.push_str(&format!("why it is in the project: {}\n", self.purpose));
        } else {
            out.push_str("why it is in the project: not recorded\n");
        }
        out
    }

    /// PDB `REMARK` lines, so an exported file carries its own history.
    pub fn remarks(&self) -> String {
        let mut out = format!("REMARK   kind: {}\n", self.kind.label());
        if !self.title.is_empty() {
            out.push_str(&format!("REMARK   title: {}\n", self.title));
        }
        if let Some(o) = &self.origin {
            let d = o.describe();
            if !d.is_empty() {
                out.push_str(&format!("REMARK   from: {d}\n"));
            }
        }
        for f in &self.facts {
            out.push_str(&format!("REMARK   {}: {}\n", f.label, f.value));
        }
        if !self.purpose.is_empty() {
            out.push_str(&format!("REMARK   purpose: {}\n", self.purpose));
        }
        if !self.kind.is_measured() {
            out.push_str("REMARK   these coordinates are a model, not an experimental observation\n");
        }
        out
    }

    /// The best record that can be made for a structure that predates this
    /// module, from its `source` string alone. Thin by construction — the
    /// title and the facts were never kept — but it gets the *kind* right,
    /// which is the field that matters most, so an old project reads honestly
    /// instead of reading as "imported file, origin unknown".
    pub fn from_source(source: Option<&str>, added_at: i64) -> Self {
        let Some(source) = source.map(str::trim).filter(|s| !s.is_empty()) else {
            return Metadata::new(Kind::Imported, "");
        };
        let (scheme, rest) = source.split_once(':').unwrap_or((source, ""));
        let rest = rest.trim();
        match scheme {
            "rcsb" => Metadata::new(Kind::Experiment, "")
                .with_origin(Origin::new("RCSB PDB", rest, &format!("https://www.rcsb.org/structure/{rest}"), added_at))
                .fact("recovered", "details not kept when this was added; Refresh metadata fetches them"),
            "alphafold" => Metadata::new(Kind::Prediction, "")
                .with_origin(Origin::new("AlphaFold DB", rest, &format!("https://alphafold.ebi.ac.uk/entry/{rest}"), added_at)),
            "assembly" => Metadata::new(Kind::Assembly, "").fact("built from", format!("deposited symmetry operators ({rest})")),
            "md" => Metadata::new(Kind::Simulation, "").fact("from job", rest),
            "superpose" => Metadata::new(Kind::Derived, "").fact("superposed onto", rest),
            "tether" => Metadata::new(Kind::Derived, "").fact("placed by", format!("tether-reach search ({rest})")),
            "frodock" | "rosetta" | "autodock" | "pose" => {
                Metadata::new(Kind::Docked, "").fact("docking", format!("{scheme} {rest}"))
            }
            "kvfinder" => Metadata::new(Kind::Derived, "").fact("from job", rest).fact("what this is", "a grid of cavity points, not atoms"),
            "chembl" | "pubchem" | "drugbank" => Metadata::new(Kind::Built, "")
                .with_origin(Origin::new(scheme, rest, "", added_at))
                .fact("coordinates", "generated from the database's chemistry, not measured"),
            "smiles" => Metadata::new(Kind::Built, "")
                .fact("SMILES", rest)
                .fact("coordinates", "one computed 3D shape, not a measured or docked conformation"),
            "3d" => Metadata::new(Kind::Built, "")
                .fact("from job", rest)
                .fact("coordinates", "one computed 3D shape, not a measured or docked conformation"),
            "fragment" => Metadata::new(Kind::Built, "").fact("fragment attached", rest),
            "build" | "attach" | "twist" | "minimise" | "split" => {
                Metadata::new(Kind::Built, "").fact("edit", format!("{scheme} {rest}").trim())
            }
            "example" => Metadata::new(Kind::Experiment, "").fact("note", "shipped with the app as an example"),
            // Some other `scheme:rest`: something this version does not know
            // about made it, which is still worth saying — and is not the same
            // as a file somebody brought in. A Windows path (`C:/...`) splits
            // on a colon too, so a scheme has to be longer than one letter.
            _ if scheme.len() > 1 && !rest.is_empty() && !source.contains(['/', '\\']) => {
                Metadata::new(Kind::Built, "").fact("made by", format!("{scheme} ({rest})"))
            }
            _ => Metadata::new(Kind::Imported, "").with_origin(Origin::new("file", source, "", added_at)),
        }
    }
}

/// `1765584000` → `2026-12-13`. Howard Hinnant's civil-from-days, so no date
/// dependency is pulled in for one line of output.
pub fn iso_date(unix_seconds: i64) -> String {
    let days = unix_seconds.div_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_are_civil() {
        assert_eq!(iso_date(0), "1970-01-01");
        assert_eq!(iso_date(1_797_120_000), "2026-12-13");
        // A leap day, and the day after, so the month rollover is exercised.
        assert_eq!(iso_date(1_709_164_800), "2024-02-29");
        assert_eq!(iso_date(1_709_251_200), "2024-03-01");
        // Before the epoch: div_euclid, not truncating division.
        assert_eq!(iso_date(-86_400), "1969-12-31");
    }

    #[test]
    fn only_experiments_are_measured() {
        let measured: Vec<&str> = [
            Kind::Experiment,
            Kind::Assembly,
            Kind::Prediction,
            Kind::Simulation,
            Kind::Docked,
            Kind::Built,
            Kind::Derived,
            Kind::Imported,
        ]
        .into_iter()
        .filter(|k| k.is_measured())
        .map(|k| k.label())
        .collect();
        assert_eq!(measured, ["experiment", "assembly"]);
    }

    #[test]
    fn empty_facts_are_dropped() {
        let m = Metadata::new(Kind::Experiment, "Thing").fact("resolution", "2.3 Å").fact("r_free", "").fact("organism", "  ");
        assert_eq!(m.facts.len(), 1);
        assert_eq!(m.get("resolution"), Some("2.3 Å"));
        assert_eq!(m.get("organism"), None);
    }

    #[test]
    fn describe_leads_with_the_kind_and_the_placing_facts() {
        let m = Metadata::new(Kind::Experiment, "Alpha-synuclein fibril")
            .with_origin(Origin::new("RCSB PDB", "8A9L", "https://x", 1_797_120_000))
            .fact("method", "cryo-EM")
            .fact("resolution", "2.3 Å")
            .fact("organism", "Homo sapiens")
            .fact("ligands", "none");
        // Ligands are in the record but not in the one-liner, and the
        // retrieval date is left for the full report.
        assert_eq!(m.describe(), "experiment · cryo-EM · 2.3 Å · Homo sapiens · RCSB PDB 8A9L");
    }

    #[test]
    fn a_model_says_so_in_its_report_and_its_remarks() {
        let m = Metadata::new(Kind::Prediction, "AlphaFold model").because("the monomer, for comparison with the fibril fold");
        let report = m.report();
        assert!(report.contains("a model, not an observation"), "{report}");
        assert!(report.contains("why it is in the project: the monomer"), "{report}");
        assert!(m.remarks().contains("REMARK   these coordinates are a model"));
        assert!(m.remarks().contains("REMARK   purpose: the monomer"));
    }

    #[test]
    fn a_missing_purpose_is_reported_as_missing_not_omitted() {
        assert!(Metadata::new(Kind::Experiment, "X").report().contains("why it is in the project: not recorded"));
        // ...and never invented in the exported file.
        assert!(!Metadata::new(Kind::Experiment, "X").remarks().contains("purpose"));
    }

    #[test]
    fn old_structures_get_their_kind_from_their_source() {
        let cases = [
            (Some("rcsb:8A9L"), Kind::Experiment),
            (Some("alphafold:P37840"), Kind::Prediction),
            (Some("assembly:12:1"), Kind::Assembly),
            (Some("md:10"), Kind::Simulation),
            (Some("superpose:8A9L-core-chainA"), Kind::Derived),
            (Some("tether:cavity-3"), Kind::Derived),
            (Some("frodock:7"), Kind::Docked),
            (Some("pose:3"), Kind::Docked),
            (Some("chembl:CHEMBL25"), Kind::Built),
            (Some("attach:4"), Kind::Built),
            (Some("kvfinder:job7"), Kind::Derived),
            (Some("smiles:CCO"), Kind::Built),
            (Some("3d:job4"), Kind::Built),
            (Some("fragment:c1ccccc1"), Kind::Built),
            (Some("split"), Kind::Built),
            (Some("twist"), Kind::Built),
            (Some("example:1hsg"), Kind::Experiment),
            (Some("C:/data/mine.pdb"), Kind::Imported),
            (Some(r"C:\data\mine.pdb"), Kind::Imported),
            (None, Kind::Imported),
            (Some(""), Kind::Imported),
            // A scheme no version of this knows: something made it here, which
            // is not the same as a file brought in from outside.
            (Some("fibril-model:job4"), Kind::Built),
        ];
        for (source, kind) in cases {
            assert_eq!(Metadata::from_source(source, 0).kind, kind, "{source:?}");
        }
        // A Windows path is not read as a `c:` scheme.
        let imported = Metadata::from_source(Some("C:/data/mine.pdb"), 0);
        assert_eq!(imported.origin.unwrap().id, "C:/data/mine.pdb");
        // A recovered PDB entry points back at the source it can be refetched from.
        let pdb = Metadata::from_source(Some("rcsb:8A9L"), 1_797_120_000);
        let origin = pdb.origin.unwrap();
        assert_eq!(origin.url, "https://www.rcsb.org/structure/8A9L");
        assert_eq!(origin.retrieved, 1_797_120_000);
    }

    #[test]
    fn a_record_survives_a_round_trip_and_an_older_one_still_loads() {
        let m = Metadata::new(Kind::Simulation, "Fibril in water")
            .with_origin(Origin::new("job 10", "", "", 1_797_120_000))
            .fact("engine", "GROMACS")
            .fact("force field", "Martini 3")
            .because("the stability test");
        let json = serde_json::to_string(&m).unwrap();
        assert_eq!(serde_json::from_str::<Metadata>(&json).unwrap(), m);
        // Every field defaulted: a record written before any of them existed.
        let old: Metadata = serde_json::from_str("{}").unwrap();
        assert_eq!(old.kind, Kind::Imported);
        assert!(old.facts.is_empty());
    }
}
