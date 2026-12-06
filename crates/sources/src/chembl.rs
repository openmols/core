//! ChEMBL: molecules by name, by similarity or substructure, and the
//! measured activities (IC50, Ki, …) of molecules against a target.

use crate::http::{enc, get_json};
use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde_json::Value;

const API: &str = "https://www.ebi.ac.uk/chembl/api/data";

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Molecule {
    pub chembl_id: String,
    pub name: Option<String>,
    pub smiles: Option<String>,
    /// 4 = approved drug, 0 = not in clinical development.
    pub max_phase: Option<f64>,
    pub mol_weight: Option<f64>,
    pub alogp: Option<f64>,
    pub hbd: Option<f64>,
    pub hba: Option<f64>,
    pub psa: Option<f64>,
    pub qed: Option<f64>,
    /// Percent, for similarity searches.
    pub similarity: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Target {
    pub chembl_id: String,
    pub name: String,
    pub target_type: String,
    pub organism: Option<String>,
    pub accessions: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Activity {
    pub molecule_id: String,
    pub smiles: Option<String>,
    pub kind: String,
    pub relation: Option<String>,
    pub value: Option<f64>,
    pub units: Option<String>,
    /// −log10 of the molar value: comparable across IC50, Ki and Kd.
    pub pchembl: Option<f64>,
    pub assay_id: Option<String>,
    pub assay: Option<String>,
    pub document_id: Option<String>,
}

/// ChEMBL writes numbers as strings (`"711.88"`) or numbers, and uses `null`.
fn num(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

fn text(v: &Value) -> Option<String> {
    v.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string)
}

fn total(v: &Value) -> u64 {
    v["page_meta"]["total_count"].as_u64().unwrap_or(0)
}

fn check(v: &Value) -> Result<()> {
    if let Some(e) = v["error_message"].as_str() {
        bail!("ChEMBL says: {e}");
    }
    Ok(())
}

/// `(total matches, molecules)` from a `molecule/search`, `similarity` or
/// `substructure` response.
pub fn parse_molecules(json: &str) -> Result<(u64, Vec<Molecule>)> {
    let v: Value = serde_json::from_str(json).context("ChEMBL's answer is not JSON")?;
    check(&v)?;
    let list = v["molecules"].as_array().context("ChEMBL's answer has no molecules list")?;
    let molecules = list
        .iter()
        .filter_map(|m| {
            let props = &m["molecule_properties"];
            Some(Molecule {
                chembl_id: text(&m["molecule_chembl_id"])?,
                name: text(&m["pref_name"]),
                smiles: text(&m["molecule_structures"]["canonical_smiles"]),
                max_phase: num(&m["max_phase"]),
                mol_weight: num(&props["full_mwt"]),
                alogp: num(&props["alogp"]),
                hbd: num(&props["hbd"]),
                hba: num(&props["hba"]),
                psa: num(&props["psa"]),
                qed: num(&props["qed_weighted"]),
                similarity: num(&m["similarity"]),
            })
        })
        .collect();
    Ok((total(&v), molecules))
}

pub fn parse_targets(json: &str) -> Result<Vec<Target>> {
    let v: Value = serde_json::from_str(json).context("ChEMBL's answer is not JSON")?;
    check(&v)?;
    let list = v["targets"].as_array().context("ChEMBL's answer has no targets list")?;
    Ok(list
        .iter()
        .filter_map(|t| {
            Some(Target {
                chembl_id: text(&t["target_chembl_id"])?,
                name: text(&t["pref_name"]).unwrap_or_default(),
                target_type: text(&t["target_type"]).unwrap_or_default(),
                organism: text(&t["organism"]),
                accessions: t["target_components"]
                    .as_array()
                    .map(|c| c.iter().filter_map(|c| text(&c["accession"])).collect())
                    .unwrap_or_default(),
            })
        })
        .collect())
}

pub fn parse_activities(json: &str) -> Result<(u64, Vec<Activity>)> {
    let v: Value = serde_json::from_str(json).context("ChEMBL's answer is not JSON")?;
    check(&v)?;
    let list = v["activities"].as_array().context("ChEMBL's answer has no activities list")?;
    let rows = list
        .iter()
        .filter_map(|a| {
            Some(Activity {
                molecule_id: text(&a["molecule_chembl_id"])?,
                smiles: text(&a["canonical_smiles"]),
                kind: text(&a["standard_type"]).unwrap_or_default(),
                relation: text(&a["standard_relation"]),
                value: num(&a["standard_value"]),
                units: text(&a["standard_units"]),
                pchembl: num(&a["pchembl_value"]),
                assay_id: text(&a["assay_chembl_id"]),
                assay: text(&a["assay_description"]),
                document_id: text(&a["document_chembl_id"]),
            })
        })
        .collect();
    Ok((total(&v), rows))
}

/// Molecules whose name or synonym matches.
pub fn search_molecules(query: &str, max: usize) -> Result<(u64, Vec<Molecule>)> {
    let url = format!("{API}/molecule/search.json?limit={}&q={}", max.clamp(1, 25), enc(query));
    parse_molecules(&get_json(&url)?.to_string())
}

/// Molecules at least `percent` (40–100) similar to a SMILES (Tanimoto, ECFP4).
pub fn similar(smiles: &str, percent: u32, max: usize) -> Result<(u64, Vec<Molecule>)> {
    let url = format!("{API}/similarity/{}/{}.json?limit={}", enc(smiles), percent.clamp(40, 100), max.clamp(1, 25));
    parse_molecules(&get_json(&url)?.to_string())
}

/// Molecules that contain a substructure given as SMILES.
pub fn substructure(smiles: &str, max: usize) -> Result<(u64, Vec<Molecule>)> {
    let url = format!("{API}/substructure/{}.json?limit={}", enc(smiles), max.clamp(1, 25));
    parse_molecules(&get_json(&url)?.to_string())
}

/// Is this a ChEMBL id (`CHEMBL25`)?
pub fn is_chembl_id(text: &str) -> bool {
    let t = text.trim().to_uppercase();
    t.strip_prefix("CHEMBL").is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
}

/// One molecule by ChEMBL id.
pub fn molecule(id: &str) -> Result<Option<Molecule>> {
    let id = id.trim().to_uppercase();
    if !is_chembl_id(&id) {
        bail!("'{id}' is not a ChEMBL id (like CHEMBL25)");
    }
    let url = format!("{API}/molecule.json?limit=1&molecule_chembl_id={}", enc(&id));
    Ok(parse_molecules(&get_json(&url)?.to_string())?.1.into_iter().next())
}

/// One target by ChEMBL id.
pub fn target(id: &str) -> Result<Option<Target>> {
    let id = id.trim().to_uppercase();
    if !is_chembl_id(&id) {
        bail!("'{id}' is not a ChEMBL id (like CHEMBL243)");
    }
    let url = format!("{API}/target.json?limit=1&target_chembl_id={}", enc(&id));
    Ok(parse_targets(&get_json(&url)?.to_string())?.into_iter().next())
}

/// ChEMBL targets that include a UniProt accession.
pub fn targets_for_uniprot(accession: &str) -> Result<Vec<Target>> {
    let url = format!("{API}/target.json?limit=10&target_components__accession={}", enc(accession));
    parse_targets(&get_json(&url)?.to_string())
}

/// The most potent measured activities against a target, best first.
pub fn activities(target: &str, kind: &str, min_pchembl: f64, max: usize) -> Result<(u64, Vec<Activity>)> {
    let url = format!(
        "{API}/activity.json?limit={}&target_chembl_id={}&standard_type={}&pchembl_value__gte={}&order_by=-pchembl_value",
        max.clamp(1, 50),
        enc(target),
        enc(kind),
        min_pchembl
    );
    parse_activities(&get_json(&url)?.to_string())
}

fn number(v: Option<f64>, digits: usize) -> String {
    v.map_or("-".to_string(), |x| format!("{x:.digits$}"))
}

pub fn format_molecules(total: u64, molecules: &[Molecule], what: &str) -> String {
    if molecules.is_empty() {
        return format!("ChEMBL has no molecules for {what}. Try another spelling or a synonym (a brand or generic name).");
    }
    let mut out = format!("ChEMBL: {total} molecules for {what}; showing {}.\n", molecules.len());
    for m in molecules {
        out.push_str(&format!(
            "\n{} {}{}\n  MW {} · logP {} · HBD {} · HBA {} · PSA {} · QED {}{}\n  SMILES {}\n",
            m.chembl_id,
            m.name.as_deref().unwrap_or("(unnamed)"),
            m.max_phase.filter(|p| *p > 0.0).map(|p| format!(" · clinical phase {p}")).unwrap_or_default(),
            number(m.mol_weight, 1),
            number(m.alogp, 2),
            number(m.hbd, 0),
            number(m.hba, 0),
            number(m.psa, 0),
            number(m.qed, 2),
            m.similarity.map(|s| format!(" · similarity {s:.0}%")).unwrap_or_default(),
            m.smiles.as_deref().unwrap_or("(none)")
        ));
    }
    out.push_str("\nUse add_molecule with a SMILES to put one in the scene as a 3D molecule.");
    out
}

pub fn format_targets(targets: &[Target], what: &str) -> String {
    if targets.is_empty() {
        return format!("ChEMBL has no target for {what}.");
    }
    let mut out = format!("ChEMBL targets for {what}:\n");
    for t in targets {
        out.push_str(&format!(
            "  {} · {} · {}{}{}\n",
            t.chembl_id,
            t.name,
            t.target_type.to_lowercase(),
            t.organism.as_ref().map(|o| format!(" · {o}")).unwrap_or_default(),
            if t.accessions.is_empty() { String::new() } else { format!(" · UniProt {}", t.accessions.join(", ")) }
        ));
    }
    out
}

pub fn format_activities(total: u64, rows: &[Activity], target: &str, kind: &str) -> String {
    if rows.is_empty() {
        return format!("ChEMBL has no {kind} measurements for {target} at that potency. Lower min_pchembl or try another activity type (Ki, Kd, EC50).");
    }
    let mut out = format!(
        "ChEMBL: {total} {kind} measurements against {target} (pChEMBL = −log10 of the molar value; 9 is 1 nM); the {} most potent:\n",
        rows.len()
    );
    for a in rows {
        out.push_str(&format!(
            "\n{} · pChEMBL {} · {}{} {}{}\n  SMILES {}\n",
            a.molecule_id,
            number(a.pchembl, 2),
            a.relation.as_deref().unwrap_or(""),
            a.value.map_or("-".to_string(), |v| format!("{v}")),
            a.units.as_deref().unwrap_or(""),
            a.assay.as_ref().map(|d| format!(" · {}", crate::clip(d, 90))).unwrap_or_default(),
            a.smiles.as_deref().unwrap_or("(none)")
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const BY_NAME: &str = include_str!("../tests/fixtures/chembl_molecule_search.json");
    const SIMILAR: &str = include_str!("../tests/fixtures/chembl_similarity.json");
    const TARGETS: &str = include_str!("../tests/fixtures/chembl_target.json");
    const ACTIVITIES: &str = include_str!("../tests/fixtures/chembl_activities.json");

    #[test]
    fn reads_a_search_by_name() {
        let (total, molecules) = parse_molecules(BY_NAME).unwrap();
        assert!(total >= 3 && molecules.len() == 3, "{total} {}", molecules.len());
        let indinavir = molecules.iter().find(|m| m.chembl_id == "CHEMBL1735").expect("indinavir sulfate");
        assert_eq!(indinavir.name.as_deref(), Some("INDINAVIR SULFATE"));
        assert_eq!(indinavir.max_phase, Some(4.0));
        assert!((indinavir.mol_weight.unwrap() - 711.88).abs() < 0.01);
        assert!(indinavir.smiles.as_deref().unwrap().starts_with("CC(C)(C)NC(=O)"));
    }

    #[test]
    fn reads_a_similarity_search() {
        let (total, molecules) = parse_molecules(SIMILAR).unwrap();
        assert!(total >= 3 && !molecules.is_empty());
        assert!(molecules.iter().all(|m| m.similarity.is_some_and(|s| s >= 80.0)), "{molecules:?}");
    }

    #[test]
    fn reads_targets_with_their_uniprot_accessions() {
        let targets = parse_targets(TARGETS).unwrap();
        assert!(!targets.is_empty());
        assert!(targets.iter().any(|t| t.accessions.iter().any(|a| a == "P03366")), "{targets:?}");
        assert!(targets.iter().all(|t| t.chembl_id.starts_with("CHEMBL")));
    }

    #[test]
    fn reads_measured_activities_best_first() {
        let (total, rows) = parse_activities(ACTIVITIES).unwrap();
        assert!(total > 100 && rows.len() == 4);
        assert!(rows.iter().all(|a| a.pchembl.is_some() && a.smiles.is_some() && a.kind == "IC50"));
        assert!(rows.windows(2).all(|w| w[0].pchembl >= w[1].pchembl), "sorted best first");
        assert!(rows[0].pchembl.unwrap() > 9.0);
    }

    #[test]
    fn refuses_what_is_not_an_answer() {
        assert!(parse_molecules("<html>").is_err());
        assert!(parse_molecules(r#"{"error_message": "bad smiles"}"#).unwrap_err().to_string().contains("bad smiles"));
        assert!(parse_activities(r#"{"nothing": 1}"#).is_err());
    }

    #[test]
    fn formats_what_the_assistant_can_use() {
        let (t, m) = parse_molecules(BY_NAME).unwrap();
        let text = format_molecules(t, &m, "\"indinavir\"");
        assert!(text.contains("CHEMBL1735") && text.contains("SMILES CC(C)(C)NC(=O)") && text.contains("add_molecule"), "{text}");
        assert!(format_molecules(0, &[], "\"x\"").contains("no molecules"));
        let (total, rows) = parse_activities(ACTIVITIES).unwrap();
        let text = format_activities(total, &rows, "CHEMBL243", "IC50");
        assert!(text.contains("pChEMBL 11.00") && text.contains("CHEMBL364376"), "{text}");
    }

    /// Needs the network: `cargo test -p sources -- --ignored`.
    #[test]
    #[ignore]
    fn queries_chembl_for_real() {
        assert!(!search_molecules("indinavir", 2).unwrap().1.is_empty());
        // Awkward characters in a SMILES survive being put in a path.
        assert!(!similar("C[C@@H](N)C(=O)O", 70, 2).unwrap().1.is_empty());
        assert!(!substructure("c1ccccc1C(=O)O", 2).unwrap().1.is_empty());
        assert!(!targets_for_uniprot("P03366").unwrap().is_empty());
        assert!(!activities("CHEMBL243", "IC50", 9.0, 2).unwrap().1.is_empty());
    }
}
