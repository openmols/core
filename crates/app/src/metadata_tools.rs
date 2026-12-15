//! Keeping, and showing, what each structure in the project is.
//!
//! The databases know far more about an entry than its coordinates, and a
//! simulation knows the conditions it ran under. Until now none of it was
//! kept: a project folder held `8a9l.pdb` and a name. This module builds a
//! [`Metadata`] record at each point where a structure enters the project, and
//! gives the assistant and the user a way to read it, refresh it and say why
//! the structure is there.
//!
//! The *why* is the part no database can answer and the part that decays
//! fastest, so it is asked for at the moment a structure is added — `fetch_pdb`
//! and the rest take a `purpose` — rather than left to be reconstructed later.

use anyhow::{Context as _, Result, bail};
use gpui::Context;
use jobs::md;
use project::{Id, Kind, Metadata, Origin};
use serde_json::Value;
use sources::{alphafold, rcsb};

use crate::workspace::Workspace;

/// Everything RCSB knows about an entry, as a record.
pub fn from_rcsb(e: &rcsb::Entry, chains: &[rcsb::ChainProtein], retrieved: i64) -> Metadata {
    let url = format!("https://www.rcsb.org/structure/{}", e.id);
    let method = if e.methods.is_empty() { String::new() } else { e.methods.join(" + ").to_lowercase() };
    let mut m = Metadata::new(Kind::Experiment, e.title.clone())
        .with_origin(Origin::new("RCSB PDB", &e.id, &url, retrieved))
        .fact("method", method)
        .fact("resolution", e.resolution.map(|r| format!("{r:.2} Å")).unwrap_or_default())
        .fact("R-free", e.r_free.map(|r| format!("{r:.3}")).unwrap_or_default())
        .fact(
            "contents",
            format!(
                "{} chains, {} polymer and {} ligand entities, {} residues{}",
                e.chains,
                e.polymer_entities,
                e.ligand_entities,
                e.residues,
                e.composition.as_ref().map(|c| format!(" ({c})")).unwrap_or_default()
            ),
        )
        .fact("keywords", e.keywords.clone().unwrap_or_default())
        .fact("deposited", e.deposited.clone().unwrap_or_default())
        .fact("released", e.released.clone().unwrap_or_default());
    if !chains.is_empty() {
        // One line per protein, with the chains it holds, so a 12-chain fibril
        // of one protein reads as one line and not twelve.
        let mut by_protein: Vec<(String, String, Vec<String>)> = Vec::new();
        for c in chains {
            match by_protein.iter_mut().find(|(acc, _, _)| *acc == c.accession) {
                Some((_, _, list)) => list.push(c.chain.clone()),
                None => by_protein.push((c.accession.clone(), c.name.clone(), vec![c.chain.clone()])),
            }
        }
        let text = by_protein
            .iter()
            .map(|(acc, name, list)| format!("{} = {name} ({acc})", list.join("/")))
            .collect::<Vec<_>>()
            .join("; ");
        m = m.fact("chains", text);
    }
    if let Some(c) = &e.citation {
        let authors = match c.authors.len() {
            0 => String::new(),
            1..=3 => format!(", {}", c.authors.join(", ")),
            _ => format!(", {} et al.", c.authors[0]),
        };
        m = m.fact(
            "paper",
            format!(
                "{}{}{}{}{}{}",
                c.title,
                c.journal.as_ref().map(|j| format!(" — {j}")).unwrap_or_default(),
                c.year.map(|y| format!(" {y}")).unwrap_or_default(),
                authors,
                c.pmid.map(|p| format!(" · PMID {p}")).unwrap_or_default(),
                c.doi.as_ref().map(|d| format!(" · doi:{d}")).unwrap_or_default(),
            ),
        );
    }
    if e.has_experimental_data {
        m = m.fact("experimental data", "reflections or map are public");
    }
    m
}

/// An AlphaFold model. Its pLDDT is the whole story about how much of it to
/// believe, so it goes in as a fact and in words.
pub fn from_alphafold(p: &alphafold::Prediction, retrieved: i64) -> Metadata {
    let url = format!("https://alphafold.ebi.ac.uk/entry/{}", p.accession);
    Metadata::new(Kind::Prediction, p.description.clone())
        .with_origin(Origin::new("AlphaFold DB", &p.accession, &url, retrieved))
        .fact("gene", p.gene.clone().unwrap_or_default())
        .fact("model", format!("{} v{}", p.entry_id, p.version))
        .fact(
            "mean pLDDT",
            p.mean_plddt
                .map(|v| {
                    let how = match v {
                        v if v >= 90.0 => "very high",
                        v if v >= 70.0 => "confident",
                        v if v >= 50.0 => "low",
                        _ => "very low",
                    };
                    format!("{v:.1} ({how}); per-residue values are in the B-factor column")
                })
                .unwrap_or_default(),
        )
}

/// What an MD structure is: the run's conditions, and the system it was built
/// from. `run` is the run job's `params`, `system` the build job's `spec`,
/// `summary` the finished run's `run_summary.json` when there is one.
pub fn from_md(job: Id, run: &Value, system: Option<&Value>, summary: Option<&Value>, retrieved: i64) -> Metadata {
    let spec: Option<md::RunSpec> = serde_json::from_value(run["run"].clone()).ok();
    let system: Option<md::SystemSpec> = system.and_then(|s| serde_json::from_value(s.clone()).ok());
    let mut m = Metadata::new(Kind::Simulation, String::new())
        .with_origin(Origin::new(&format!("MD run, job {job}"), "", "", retrieved));
    if let Some(s) = &spec {
        m = m
            .fact("engine", s.engine.name())
            .fact("resolution", s.resolution.name())
            .fact("temperature", format!("{} K", s.temperature_k))
            .fact("time step", format!("{} fs", s.timestep_fs))
            .fact(
                "length",
                format!("{} ns production after {} ns restrained equilibration", s.production_ns, s.equilibration_ns),
            )
            .fact("frames", format!("{} per ns", s.frames_per_ns));
    }
    if let Some(s) = &system {
        let inputs: Vec<&str> = s.components.iter().map(md::Component::name).collect();
        m = m
            .fact("system", s.name.clone())
            .fact("inputs", inputs.join(", "))
            .fact("force field", match s.resolution {
                md::Resolution::AllAtom => format!("{} protein, {:?} ligands", s.protein_ff.name(), s.ligand_ff),
                md::Resolution::Martini3 => format!("Martini 3 ({:?} protein model)", s.cg_protein),
                md::Resolution::Calvados => "CALVADOS".to_string(),
            })
            .fact("solvent", format!("{}, {} M salt, pH {}", s.water_model().name(), s.salt_molar, s.ph))
            .fact("box", format!("{:?}, {} nm padding", s.box_shape, s.padding_nm));
        if let Some(mem) = &s.membrane {
            let lipids = mem.lipids.iter().map(|(l, r)| format!("{l} {r}")).collect::<Vec<_>>().join(" : ");
            m = m.fact("membrane", format!("{lipids}, {:?}", mem.placement));
        }
    }
    if let Some(r) = summary {
        m = m
            .fact("ran on", r["platform"].as_str().unwrap_or_default())
            .fact("speed", r["ns_per_day"].as_f64().map(|v| format!("{v:.0} ns/day")).unwrap_or_default());
    }
    // A trajectory shows what the force field does with the starting structure.
    // Saying so once here is cheaper than explaining it every time a frame is
    // mistaken for a measurement.
    m.fact("what this is", "coordinates produced by a force field from a starting structure, not an observation")
}

impl Workspace {
    /// Store a record, swallowing a failure: metadata is worth having, and
    /// never worth losing a downloaded structure over.
    pub(crate) fn remember_metadata(&self, structure: Id, data: &Metadata) {
        if let Some(project) = &self.project
            && let Err(e) = project.set_structure_metadata(structure, data)
        {
            eprintln!("could not keep the metadata of structure {structure}: {e:#}");
        }
    }

    /// Keep what an MD structure is: the run's conditions, taken from the run
    /// job, and the system, taken from the build job it came from. Best-effort
    /// like the rest — a trajectory is not lost because a job row is odd.
    pub(crate) fn remember_md_metadata(&self, structure: Id, job: Id, summary: Option<&Value>, purpose: &str) {
        let Some(project) = &self.project else { return };
        let Ok(Some(run_job)) = project.job(job) else { return };
        // The build job holds the system: what was in the box, and in what water.
        let system = run_job.params["build_job"]
            .as_i64()
            .and_then(|b| project.job(b).ok().flatten())
            .map(|b| b.params["spec"].clone());
        let about = from_md(job, &run_job.params, system.as_ref(), summary, project::now_seconds()).because(purpose);
        self.remember_metadata(structure, &about);
    }

    /// `structure_metadata`: what one structure is, or a summary of all of them.
    pub fn structure_metadata_tool(&mut self, args: &Value, cx: &mut Context<Self>) -> Result<String> {
        let project = self.project.as_ref().context("no project is open")?;
        let Some(id) = self.structure_argument(args, cx)? else {
            let mut out = String::from("what each structure in the project is, and why it is there:\n");
            for s in project.structures()? {
                let Some(m) = project.structure_metadata(s.id)? else { continue };
                let kept = if project.has_structure_metadata(s.id)? { "" } else { " [inferred from its source; nothing was kept]" };
                out.push_str(&format!("\nid={} {} — {}{kept}\n", s.id, s.name, m.describe()));
                if !m.title.is_empty() && m.title != s.name {
                    out.push_str(&format!("  title: {}\n", m.title));
                }
                out.push_str(&format!(
                    "  why: {}\n",
                    if m.purpose.is_empty() { "not recorded — ask the user, then set_structure_purpose" } else { &m.purpose }
                ));
            }
            return Ok(out);
        };
        let entry = project.structure(id)?.with_context(|| format!("no structure {id} in the project"))?;
        let m = project.structure_metadata(id)?.context("structure vanished")?;
        let kept = project.has_structure_metadata(id)?;
        Ok(format!(
            "structure id={} '{}' ({})\n{}{}",
            id,
            entry.name,
            entry.file,
            m.report(),
            if kept {
                ""
            } else {
                "\nNothing was kept for this one: the record above is what its source string implies. \
                 refresh_metadata fetches the rest for a database entry.\n"
            }
        ))
    }

    /// `set_structure_purpose`: why a structure is in the project.
    pub fn set_structure_purpose_tool(&mut self, args: &Value, cx: &mut Context<Self>) -> Result<String> {
        let purpose = args["purpose"].as_str().map(str::trim).unwrap_or_default();
        if purpose.is_empty() {
            bail!("purpose is required: one sentence on why this structure is in the project");
        }
        let id = self
            .structure_argument(args, cx)?
            .context("structure is required: the id of the structure, or leave it out with the one meant active in the scene")?;
        let project = self.project.as_ref().context("no project is open")?;
        project.set_structure_purpose(id, purpose)?;
        let name = project.structure(id)?.map(|s| s.name).unwrap_or_default();
        Ok(format!("recorded why '{name}' (id={id}) is in the project: {purpose}"))
    }

    /// `refresh_metadata`: fetch what a database knows about a structure that
    /// was added before any of it was kept.
    ///
    /// `pdb_id` or `accession` say which entry to look up, for a file that was
    /// downloaded by hand and dragged in: its source is then a path on a disk,
    /// which names no database, though the file is a database entry all the
    /// same. Without one, the source string decides.
    pub fn refresh_metadata_tool(&mut self, args: &Value, cx: &mut Context<Self>) -> Result<String> {
        let id = self.structure_argument(args, cx)?.context("structure is required: which structure to look up")?;
        let project = self.project.as_ref().context("no project is open")?;
        let entry = project.structure(id)?.with_context(|| format!("no structure {id} in the project"))?;
        let source = entry.source.clone().unwrap_or_default();
        let kept = project.structure_metadata(id)?.unwrap_or_default();
        let retrieved = project::metadata::iso_date(entry.added_at);
        let told = |key: &str| args[key].as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        let (scheme, rest) = match (told("pdb_id"), told("accession")) {
            (Some(pdb), _) => ("rcsb".to_string(), pdb),
            (None, Some(acc)) => ("alphafold".to_string(), acc),
            (None, None) => {
                let (s, r) = source.split_once(':').unwrap_or((source.as_str(), ""));
                (s.to_string(), r.to_string())
            }
        };
        let mut fresh = match scheme.as_str() {
            "rcsb" => {
                let e = rcsb::entry(&rest)?;
                let chains = rcsb::uniprot_for_chains(&rest).unwrap_or_default();
                from_rcsb(&e, &chains, entry.added_at)
            }
            "alphafold" => from_alphafold(&alphafold::prediction(&rest)?, entry.added_at),
            _ => bail!(
                "'{}' did not come from a database this can look up (its source is '{source}'); \
                 pass pdb_id or accession if you know which entry it is, or use set_structure_purpose \
                 to record what you know about it",
                entry.name
            ),
        };
        // Whatever was already known about *why* it is here was never in the
        // database and must survive the refresh.
        if fresh.purpose.is_empty() {
            fresh.purpose = kept.purpose;
        }
        project.set_structure_metadata(id, &fresh)?;
        Ok(format!(
            "refreshed '{}' (id={id}) from {}, as it stood when the file was downloaded on {retrieved}\n{}",
            entry.name,
            fresh.origin.as_ref().map(|o| o.database.clone()).unwrap_or_default(),
            fresh.report()
        ))
    }

    /// `structure` as an argument: an id, a name, or the scene's active entity
    /// when left out. `None` means "every structure", which only the read tool
    /// allows.
    fn structure_argument(&self, args: &Value, cx: &mut Context<Self>) -> Result<Option<Id>> {
        if let Some(id) = args["structure"].as_i64() {
            return Ok(Some(id));
        }
        if let Some(name) = args["structure"].as_str().map(str::trim).filter(|n| !n.is_empty()) {
            if let Ok(id) = name.parse::<Id>() {
                return Ok(Some(id));
            }
            let project = self.project.as_ref().context("no project is open")?;
            let found = project
                .structures()?
                .into_iter()
                .find(|s| s.name.eq_ignore_ascii_case(name))
                .with_context(|| format!("no structure called '{name}' in the project"))?;
            return Ok(Some(found.id));
        }
        if args["all"].as_bool() == Some(true) {
            return Ok(None);
        }
        Ok(self.viewer.read(cx).active().and_then(|e| e.structure_id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry() -> rcsb::Entry {
        rcsb::Entry {
            id: "8A9L".into(),
            title: "Alpha-synuclein filament from Lewy body dementia".into(),
            methods: vec!["ELECTRON MICROSCOPY".into()],
            resolution: Some(2.34),
            r_free: None,
            keywords: Some("PROTEIN FIBRIL".into()),
            composition: Some("homomeric protein".into()),
            polymer_entities: 1,
            ligand_entities: 0,
            chains: 3,
            residues: 210,
            deposited: Some("2022-06-28".into()),
            released: Some("2022-09-14".into()),
            has_experimental_data: true,
            citation: Some(rcsb::Citation {
                title: "Lewy fold".into(),
                journal: Some("Nature".into()),
                year: Some(2022),
                authors: vec!["Yang".into(), "Shi".into(), "Goedert".into(), "Scheres".into()],
                pmid: Some(36108654),
                doi: Some("10.1038/s41586-022-05319-3".into()),
            }),
        }
    }

    fn chain(chain: &str, accession: &str, name: &str) -> rcsb::ChainProtein {
        rcsb::ChainProtein { chain: chain.into(), accession: accession.into(), name: name.into(), unp_start: None, unp_end: None }
    }

    #[test]
    fn an_entry_keeps_what_the_database_knows() {
        let m = from_rcsb(&entry(), &[], 1_797_120_000);
        assert_eq!(m.kind, Kind::Experiment);
        assert!(m.kind.is_measured());
        assert_eq!(m.get("method"), Some("electron microscopy"));
        assert_eq!(m.get("resolution"), Some("2.34 Å"));
        assert_eq!(m.get("R-free"), None, "an absent R-free is left out, not written as a blank");
        assert!(m.get("paper").unwrap().contains("doi:10.1038/s41586-022-05319-3"));
        let origin = m.origin.clone().unwrap();
        assert_eq!(origin.url, "https://www.rcsb.org/structure/8A9L");
        assert_eq!(origin.describe(), "RCSB PDB 8A9L, retrieved 2026-12-13");
        assert!(m.describe().starts_with("experiment · electron microscopy · 2.34 Å"));
    }

    #[test]
    fn chains_of_one_protein_collapse_to_one_line() {
        let chains = [chain("A", "P37840", "Alpha-synuclein"), chain("B", "P37840", "Alpha-synuclein"), chain("C", "P37840", "Alpha-synuclein")];
        let m = from_rcsb(&entry(), &chains, 0);
        assert_eq!(m.get("chains"), Some("A/B/C = Alpha-synuclein (P37840)"));
        // Two proteins stay two.
        let mixed = [chain("A", "P37840", "Alpha-synuclein"), chain("B", "Q9GZQ8", "MAP1LC3B")];
        let m = from_rcsb(&entry(), &mixed, 0);
        assert_eq!(m.get("chains"), Some("A = Alpha-synuclein (P37840); B = MAP1LC3B (Q9GZQ8)"));
    }

    #[test]
    fn a_prediction_carries_its_confidence_and_says_it_is_a_model() {
        let p = alphafold::Prediction {
            entry_id: "AF-P37840-F1".into(),
            accession: "P37840".into(),
            gene: Some("SNCA".into()),
            description: "Alpha-synuclein".into(),
            version: 4,
            pdb_url: "https://x".into(),
            mean_plddt: Some(61.2),
        };
        let m = from_alphafold(&p, 0);
        assert_eq!(m.kind, Kind::Prediction);
        assert!(!m.kind.is_measured());
        assert!(m.get("mean pLDDT").unwrap().starts_with("61.2 (low)"), "{:?}", m.get("mean pLDDT"));
        assert!(m.report().contains("a model, not an observation"));
    }

    #[test]
    fn a_run_records_the_conditions_it_ran_under() {
        let run = serde_json::json!({
            "build_job": 8,
            "run": { "system_dir": "system", "engine": "gromacs", "resolution": "martini3", "temperature_k": 300.0,
                     "equilibration_ns": 1.0, "production_ns": 1000.0, "frames_per_ns": 1, "timestep_fs": 20.0 },
        });
        let system = serde_json::json!({
            "name": "fibril", "components": [{ "kind": "protein", "name": "aSyn 8-layer", "file": "p.pdb" }],
            "resolution": "martini3", "engine": "gromacs", "protein_ff": "charmm36m", "water": null,
            "ligand_ff": "openff", "allow_mixed": false, "box_shape": "dodecahedron", "padding_nm": 1.2,
            "salt_molar": 0.15, "ph": 7.0, "protonation": "standard", "fill_missing": "internal_loops",
            "keep_crystal_water": false, "membrane": null, "cg_protein": "elastic_network",
            "calvados": { "temperature_k": 293.0, "ionic_strength_molar": 0.15, "ph": 7.0, "domains": "plddt", "plddt_cutoff": 70.0 },
            "check_steps": 500
        });
        let m = from_md(10, &run, Some(&system), None, 0);
        assert_eq!(m.kind, Kind::Simulation);
        assert_eq!(m.get("engine"), Some("GROMACS"));
        assert_eq!(m.get("temperature"), Some("300 K"));
        assert_eq!(m.get("time step"), Some("20 fs"));
        assert_eq!(m.get("inputs"), Some("aSyn 8-layer"));
        assert!(m.get("force field").unwrap().starts_with("Martini 3"));
        assert!(m.get("solvent").unwrap().contains("0.15 M salt"));
        assert!(m.get("what this is").unwrap().contains("not an observation"));
        assert_eq!(m.describe(), "simulation · Martini 3 · GROMACS · Martini 3 (ElasticNetwork protein model) · MD run, job 10");
    }

    #[test]
    fn a_run_with_no_build_still_records_the_run() {
        let run = serde_json::json!({ "run": { "system_dir": "s", "engine": "openmm", "resolution": "all_atom",
            "temperature_k": 310.0, "equilibration_ns": 1.0, "production_ns": 100.0, "frames_per_ns": 10, "timestep_fs": 4.0 } });
        let m = from_md(3, &run, None, None, 0);
        assert_eq!(m.get("engine"), Some("OpenMM"));
        assert_eq!(m.get("system"), None);
        // An unreadable run spec must not lose the fact that it is a simulation.
        let m = from_md(3, &serde_json::json!({ "run": "nonsense" }), None, None, 0);
        assert_eq!(m.kind, Kind::Simulation);
        assert_eq!(m.get("engine"), None);
    }
}
