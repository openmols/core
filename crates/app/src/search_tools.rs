//! The assistant's database tools: PubMed, ChEMBL, UniProt and the AlphaFold
//! database, and `open_url` for links to them. Arguments are checked here, the request is made by the `sources`
//! crate, and the answer comes back as text with the identifiers needed for the
//! next step (a UniProt accession leads to a PDB id, a ChEMBL target, a model).
//!
//! These run off the UI thread; only `fetch_alphafold`'s last step, adding the
//! structure to the project, runs on it.

use crate::workspace::Workspace;
use anyhow::{Context as _, Result, bail, ensure};
use gpui::Context;
use serde_json::Value;
use sources::{alphafold, chembl, links, pubmed, uniprot};

/// Tools that only read a database.
pub const SEARCH_TOOLS: &[&str] = &[
    "search_pubmed",
    "search_chembl_molecules",
    "chembl_activities",
    "search_uniprot",
    "get_uniprot_entry",
    "open_url",
];

/// The `show` list: which of UniProt's long lists to give in full.
fn show(args: &Value) -> Result<Vec<&'static str>> {
    let Some(list) = args.get("show").filter(|v| !v.is_null()) else {
        return Ok(Vec::new());
    };
    let list = list.as_array().context("show must be a list, e.g. [\"variants\"]")?;
    list.iter()
        .map(|v| {
            let name = v.as_str().unwrap_or_default();
            uniprot::LONG_LISTS
                .iter()
                .find(|l| l.eq_ignore_ascii_case(name.trim()))
                .copied()
                .with_context(|| format!("show takes {}, not '{name}'", uniprot::LONG_LISTS.join(", ")))
        })
        .collect()
}

fn text<'a>(args: &'a Value, key: &str) -> Result<Option<&'a str>> {
    match &args[key] {
        Value::Null => Ok(None),
        Value::String(s) if s.trim().is_empty() => Ok(None),
        Value::String(s) => Ok(Some(s.trim())),
        other => bail!("{key} must be text, not {other}"),
    }
}

fn required<'a>(args: &'a Value, key: &str, hint: &str) -> Result<&'a str> {
    text(args, key)?.with_context(|| format!("{key} is required: {hint}"))
}

/// A whole number in `1..=max`, or `default` when absent.
fn count(args: &Value, key: &str, default: usize, max: usize) -> Result<usize> {
    match &args[key] {
        Value::Null => Ok(default),
        v => {
            let n = v.as_u64().with_context(|| format!("{key} must be a whole number"))? as usize;
            ensure!((1..=max).contains(&n), "{key} must be between 1 and {max}, not {n}");
            Ok(n)
        }
    }
}

fn number(args: &Value, key: &str, default: f64, low: f64, high: f64) -> Result<f64> {
    match &args[key] {
        Value::Null => Ok(default),
        v => {
            let n = v.as_f64().with_context(|| format!("{key} must be a number"))?;
            ensure!((low..=high).contains(&n), "{key} must be between {low} and {high}, not {n}");
            Ok(n)
        }
    }
}

/// What a tool call asks of ChEMBL, once checked.
#[derive(Debug, PartialEq)]
enum Molecules {
    Name(String),
    Similar { smiles: String, percent: u32 },
    Substructure(String),
}

fn molecule_request(args: &Value) -> Result<Molecules> {
    let (query, smiles) = (text(args, "query")?, text(args, "smiles")?);
    let mode = text(args, "mode")?;
    Ok(match (query, smiles, mode) {
        (Some(_), Some(_), None) => bail!("give either query (a name) or smiles, not both"),
        (None, None, _) => bail!("give query (a molecule name, e.g. imatinib) or smiles (to search by structure)"),
        (Some(q), None, None | Some("name")) => Molecules::Name(q.to_string()),
        (Some(_), None, Some(other)) => bail!("mode '{other}' needs smiles; a name search has no mode"),
        (None, Some(s), None | Some("similar")) => Molecules::Similar {
            smiles: s.to_string(),
            percent: number(args, "similarity", 70.0, 40.0, 100.0)?.round() as u32,
        },
        (None, Some(s), Some("substructure")) => Molecules::Substructure(s.to_string()),
        (Some(_), Some(_), Some(_)) => bail!("give either query or smiles, not both"),
        (_, _, Some(other)) => bail!("mode must be name, similar or substructure, not '{other}'"),
    })
}

const ACTIVITY_TYPES: [&str; 6] = ["IC50", "Ki", "Kd", "EC50", "AC50", "Potency"];

fn activity_type(args: &Value) -> Result<String> {
    let t = text(args, "activity_type")?.unwrap_or("IC50");
    ACTIVITY_TYPES
        .iter()
        .find(|a| a.eq_ignore_ascii_case(t))
        .map(|a| a.to_string())
        .with_context(|| format!("activity_type must be one of {}, not '{t}'", ACTIVITY_TYPES.join(", ")))
}

/// Run one database tool. Blocking: call it off the UI thread.
pub fn run_search(name: &str, args: &Value) -> Result<String> {
    match name {
        "search_pubmed" => {
            let query = required(args, "query", "words to search PubMed for, e.g. \"covalent KRAS G12C inhibitor\"")?;
            let max = count(args, "max_results", 8, 20)?;
            let recent = match text(args, "sort")? {
                None | Some("relevance") => false,
                Some("recent") => true,
                Some(other) => bail!("sort must be relevance or recent, not '{other}'"),
            };
            Ok(pubmed::format(&pubmed::search(query, max, recent)?, query))
        }
        "search_chembl_molecules" => {
            let max = count(args, "max_results", 8, 25)?;
            match molecule_request(args)? {
                Molecules::Name(q) => {
                    let (total, found) = chembl::search_molecules(&q, max)?;
                    Ok(chembl::format_molecules(total, &found, &format!("\"{q}\"")))
                }
                Molecules::Similar { smiles, percent } => {
                    let (total, found) = chembl::similar(&smiles, percent, max)?;
                    Ok(chembl::format_molecules(total, &found, &format!("structures at least {percent}% similar to {smiles}")))
                }
                Molecules::Substructure(s) => {
                    let (total, found) = chembl::substructure(&s, max)?;
                    Ok(chembl::format_molecules(total, &found, &format!("structures containing {s}")))
                }
            }
        }
        "chembl_activities" => {
            let (target, accession) = (text(args, "target")?, text(args, "uniprot")?);
            let kind = activity_type(args)?;
            let min = number(args, "min_pchembl", 6.0, 0.0, 14.0)?;
            let max = count(args, "max_results", 10, 50)?;
            let target = match (target, accession) {
                (Some(_), Some(_)) => bail!("give target or uniprot, not both"),
                (None, None) => bail!("give target (a ChEMBL id like CHEMBL243) or uniprot (an accession like P03366)"),
                (Some(t), None) => {
                    ensure!(t.to_uppercase().starts_with("CHEMBL"), "target must be a ChEMBL id such as CHEMBL243; for a UniProt accession use uniprot");
                    t.to_uppercase()
                }
                (None, Some(acc)) => {
                    let targets = chembl::targets_for_uniprot(&acc.to_uppercase())?;
                    // A protein can be several targets (single protein, complexes, families): prefer the single protein.
                    let single = targets.iter().find(|t| t.target_type.eq_ignore_ascii_case("SINGLE PROTEIN"));
                    let Some(chosen) = single.or(targets.first()) else {
                        bail!("ChEMBL has no target for UniProt {acc}");
                    };
                    chosen.chembl_id.clone()
                }
            };
            let (total, rows) = chembl::activities(&target, &kind, min, max)?;
            Ok(chembl::format_activities(total, &rows, &target, &kind))
        }
        "search_uniprot" => {
            let query = required(args, "query", "a protein or gene name, an organism, or an accession")?;
            let max = count(args, "max_results", 8, 25)?;
            let reviewed = args["reviewed_only"].as_bool().unwrap_or(true);
            Ok(uniprot::format_hits(&uniprot::search(query, max, reviewed)?, query))
        }
        "get_uniprot_entry" => {
            let accession = required(args, "accession", "a UniProt accession such as P03366 (search_uniprot finds one)")?;
            let show = show(args)?;
            Ok(uniprot::format_entry(&uniprot::entry(accession)?, &show))
        }
        "open_url" => {
            let url = required(args, "url", "the address to read, e.g. https://www.uniprot.org/uniprotkb/P10275/entry")?;
            let show = show(args)?;
            match links::recognise(url) {
                Some(link) => links::open(&link, &show),
                None => bail!(
                    "{} is not a database page open_url knows (UniProt, RCSB PDB, PDBe, AlphaFold DB, ChEMBL, PubMed, Europe PMC, doi.org).                      fetch_url reads other public pages, after the user allows the site.",
                    sources::clip(url, 100)
                ),
            }
        }
        other => bail!("'{other}' is not a database tool"),
    }
}

impl Workspace {
    /// Last step of `fetch_alphafold`: keep the model in the project and show it.
    pub fn add_alphafold_model(
        &mut self,
        p: &alphafold::Prediction,
        pdb: &str,
        purpose: Option<&str>,
        cx: &mut Context<Self>,
    ) -> Result<(String, project::Id)> {
        let project = self.project.as_ref().context("no project is open: ask the user to create one first")?;
        let label = p.gene.clone().unwrap_or_else(|| p.accession.clone());
        let entry = project.add_structure_bytes(
            &format!("{}_alphafold.pdb", p.accession),
            pdb.as_bytes(),
            &format!("{label} (AlphaFold)"),
            Some(&format!("alphafold:{}", p.accession)),
        )?;
        let mut about = crate::metadata_tools::from_alphafold(p, project::now_seconds());
        if let Some(purpose) = purpose.map(str::trim).filter(|p| !p.is_empty()) {
            about.purpose = purpose.to_string();
        }
        self.remember_metadata(entry.id, &about);
        let index = self.add_structure_to_scene(entry.id, cx)?;
        let v = self.viewer.read(cx);
        let s = &v.entities()[index].structure;
        let text = format!(
            "added the AlphaFold model of {} ({}) as structure id={} and to the scene as the active entity.\n\
             {} residues; mean pLDDT {}: {}. The per-residue confidence is in the B-factor column; regions below 50 are usually disordered, \
             so a docking site or interface there should not be trusted.",
            p.description,
            p.accession,
            entry.id,
            s.residues.len(),
            p.mean_plddt.map_or("unknown".to_string(), |x| format!("{x:.1}")),
            p.mean_plddt.map_or("no confidence given", alphafold::confidence_words)
        );
        Ok((text, entry.id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn molecule_searches_say_what_they_need() {
        assert_eq!(molecule_request(&json!({"query": "imatinib"})).unwrap(), Molecules::Name("imatinib".into()));
        assert_eq!(
            molecule_request(&json!({"smiles": "CCO", "similarity": 85})).unwrap(),
            Molecules::Similar { smiles: "CCO".into(), percent: 85 }
        );
        assert_eq!(molecule_request(&json!({"smiles": "c1ccccc1", "mode": "substructure"})).unwrap(), Molecules::Substructure("c1ccccc1".into()));
        for (bad, why) in [
            (json!({}), "query"),
            (json!({"query": "a", "smiles": "C"}), "not both"),
            (json!({"query": "a", "mode": "similar"}), "needs smiles"),
            (json!({"smiles": "C", "mode": "fuzzy"}), "name, similar or substructure"),
            (json!({"smiles": "C", "similarity": 10}), "between 40 and 100"),
            (json!({"query": 5}), "must be text"),
        ] {
            let e = molecule_request(&bad).unwrap_err().to_string();
            assert!(e.contains(why), "{bad}: {e}");
        }
    }

    #[test]
    fn numbers_are_bounded_and_named_in_errors() {
        assert_eq!(count(&json!({}), "max_results", 8, 20).unwrap(), 8);
        assert_eq!(count(&json!({"max_results": 20}), "max_results", 8, 20).unwrap(), 20);
        for bad in [json!({"max_results": 0}), json!({"max_results": 21}), json!({"max_results": "ten"}), json!({"max_results": -1})] {
            let e = count(&bad, "max_results", 8, 20).unwrap_err().to_string();
            assert!(e.contains("max_results"), "{bad}: {e}");
        }
        assert_eq!(activity_type(&json!({"activity_type": "ic50"})).unwrap(), "IC50");
        assert!(activity_type(&json!({"activity_type": "potatoes"})).unwrap_err().to_string().contains("one of IC50"));
        assert_eq!(activity_type(&json!({})).unwrap(), "IC50");
    }

    #[test]
    fn bad_calls_fail_before_any_request() {
        // Nothing here may reach the network: every call is refused on its arguments.
        for (tool, args, why) in [
            ("search_pubmed", json!({}), "query is required"),
            ("search_pubmed", json!({"query": "x", "sort": "newest"}), "relevance or recent"),
            ("search_pubmed", json!({"query": "x", "max_results": 99}), "between 1 and 20"),
            ("chembl_activities", json!({}), "target"),
            ("chembl_activities", json!({"target": "P03366"}), "ChEMBL id"),
            ("chembl_activities", json!({"target": "CHEMBL243", "uniprot": "P03366"}), "not both"),
            ("chembl_activities", json!({"target": "CHEMBL243", "min_pchembl": 40}), "min_pchembl"),
            ("search_uniprot", json!({"query": "  "}), "query is required"),
            ("get_uniprot_entry", json!({"accession": "not an accession"}), "not a UniProt accession"),
            ("get_uniprot_entry", json!({}), "accession is required"),
            ("get_uniprot_entry", json!({"accession": "P10275", "show": ["everything"]}), "show takes"),
            ("get_uniprot_entry", json!({"accession": "P10275", "show": "variants"}), "must be a list"),
            ("open_url", json!({}), "url is required"),
            ("open_url", json!({"url": "https://www.nature.com/articles/x"}), "fetch_url"),
            ("open_url", json!({"url": "https://www.uniprot.org/uniprotkb/P10275", "show": ["x"]}), "show takes"),
            ("search_chembl_molecules", json!({}), "query"),
            ("nope", json!({}), "not a database tool"),
        ] {
            let e = run_search(tool, &args).unwrap_err().to_string();
            assert!(e.contains(why), "{tool} {args}: {e}");
        }
    }

    #[test]
    fn every_database_tool_is_dispatched() {
        for t in SEARCH_TOOLS {
            // An empty call must be refused on its arguments, not as an unknown tool.
            let e = run_search(t, &json!({})).unwrap_err().to_string();
            assert!(!e.contains("not a database tool"), "{t}: {e}");
        }
    }
}
