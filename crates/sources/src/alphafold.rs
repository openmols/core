//! The AlphaFold Protein Structure Database: a predicted model for most
//! UniProt entries. Its confidence is in the B-factor column of the file.

use crate::http::{enc, get, get_json};
use anyhow::{Context, Result, bail};
use serde::Serialize;

const API: &str = "https://alphafold.ebi.ac.uk/api/prediction";

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Prediction {
    pub entry_id: String,
    pub accession: String,
    pub gene: Option<String>,
    pub description: String,
    pub version: u32,
    pub pdb_url: String,
    /// Mean pLDDT, 0–100: above 90 very high, 70–90 confident, below 50 very low.
    pub mean_plddt: Option<f64>,
}

pub fn parse_prediction(json: &str) -> Result<Prediction> {
    let v: serde_json::Value = serde_json::from_str(json).context("the AlphaFold database's answer is not JSON")?;
    let p = v.get(0).context("the AlphaFold database has no model for this accession")?;
    let text = |k: &str| p[k].as_str().map(str::to_string);
    Ok(Prediction {
        entry_id: text("entryId").context("the answer has no entry id")?,
        accession: text("uniprotAccession").unwrap_or_default(),
        gene: text("gene"),
        description: text("uniprotDescription").unwrap_or_default(),
        version: p["latestVersion"].as_u64().unwrap_or(0) as u32,
        pdb_url: text("pdbUrl").context("the answer has no PDB file link")?,
        mean_plddt: p["globalMetricValue"].as_f64(),
    })
}

pub fn prediction(accession: &str) -> Result<Prediction> {
    let accession = accession.trim().to_uppercase();
    if !crate::uniprot::is_accession(&accession) {
        bail!("'{accession}' is not a UniProt accession (like Q9BYF1); use search_uniprot to find one");
    }
    parse_prediction(&get_json(&format!("{API}/{}", enc(&accession)))?.to_string())
}

/// The model file as PDB text.
pub fn download(p: &Prediction) -> Result<String> {
    if !p.pdb_url.starts_with("https://alphafold.ebi.ac.uk/") {
        bail!("refusing to download from an unexpected address: {}", p.pdb_url);
    }
    get(&p.pdb_url)
}

/// How much to trust a mean pLDDT.
pub fn confidence_words(plddt: f64) -> &'static str {
    match plddt {
        p if p >= 90.0 => "very high confidence overall",
        p if p >= 70.0 => "confident overall",
        p if p >= 50.0 => "low confidence overall: expect disordered or uncertain regions",
        _ => "very low confidence: mostly disordered or unreliable",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REAL: &str = include_str!("../tests/fixtures/alphafold_prediction.json");

    #[test]
    fn reads_the_prediction_record() {
        let p = parse_prediction(REAL).unwrap();
        assert_eq!((p.entry_id.as_str(), p.accession.as_str(), p.gene.as_deref()), ("AF-Q9BYF1-F1", "Q9BYF1", Some("ACE2")));
        assert_eq!(p.version, 6);
        assert!(p.pdb_url.ends_with("AF-Q9BYF1-F1-model_v6.pdb"));
        assert!((p.mean_plddt.unwrap() - 90.69).abs() < 0.01);
        assert!(parse_prediction("[]").is_err());
        assert!(parse_prediction("nope").is_err());
    }

    #[test]
    fn only_downloads_from_alphafold() {
        let mut p = parse_prediction(REAL).unwrap();
        p.pdb_url = "https://example.com/evil.pdb".into();
        assert!(download(&p).unwrap_err().to_string().contains("unexpected address"));
        assert_eq!(confidence_words(90.69), "very high confidence overall");
        assert!(confidence_words(40.0).contains("very low"));
        assert!(prediction("hello").is_err());
    }

    /// Needs the network: `cargo test -p sources -- --ignored`.
    #[test]
    #[ignore]
    fn fetches_a_model_for_real() {
        let p = prediction("Q9BYF1").unwrap();
        assert!(download(&p).unwrap().contains("ATOM"));
    }
}
