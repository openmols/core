//! The RCSB PDB's description of an entry: what was solved, how well, when,
//! and the paper. The coordinates themselves come through `fetch_pdb`.

use crate::http::get_json;
use crate::one_line;
use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde_json::Value;

const API: &str = "https://data.rcsb.org/rest/v1/core/entry";

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Citation {
    pub title: String,
    pub journal: Option<String>,
    pub year: Option<u64>,
    pub authors: Vec<String>,
    pub pmid: Option<u64>,
    pub doi: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Entry {
    pub id: String,
    pub title: String,
    /// `X-RAY DIFFRACTION`, `ELECTRON MICROSCOPY`, `SOLUTION NMR`…
    pub methods: Vec<String>,
    /// Å.
    pub resolution: Option<f64>,
    pub r_free: Option<f64>,
    pub keywords: Option<String>,
    /// `homomeric protein`, `heteromeric protein`, `protein/NA`…
    pub composition: Option<String>,
    pub polymer_entities: u64,
    pub ligand_entities: u64,
    pub chains: u64,
    pub residues: u64,
    pub deposited: Option<String>,
    pub released: Option<String>,
    /// Reflections (or maps) are public: the `-sf.cif` holds them.
    pub has_experimental_data: bool,
    pub citation: Option<Citation>,
}

/// Is this a PDB id (`1HSG`)? Four characters, the first a digit 1-9.
pub fn is_pdb_id(text: &str) -> bool {
    let b = text.trim().as_bytes();
    b.len() == 4 && (b'1'..=b'9').contains(&b[0]) && b[1..].iter().all(u8::is_ascii_alphanumeric)
}

fn text(v: &Value) -> Option<String> {
    v.as_str().map(|s| one_line(s)).filter(|s| !s.is_empty() && s != "?")
}

fn date(v: &Value) -> Option<String> {
    v.as_str().map(|d| d.chars().take(10).collect())
}

pub fn parse_entry(json: &str) -> Result<Entry> {
    let v: Value = serde_json::from_str(json).context("the RCSB's answer is not JSON")?;
    let id = v["rcsb_id"].as_str().or_else(|| v["entry"]["id"].as_str()).context("the RCSB's answer has no entry id")?;
    let info = &v["rcsb_entry_info"];
    let count = |k: &str| info[k].as_u64().unwrap_or(0);
    let c = &v["rcsb_primary_citation"];
    let citation = text(&c["title"]).map(|title| Citation {
        title,
        journal: text(&c["rcsb_journal_abbrev"]).or_else(|| text(&c["journal_abbrev"])),
        year: c["year"].as_u64(),
        authors: c["rcsb_authors"].as_array().map(|a| a.iter().filter_map(text).collect()).unwrap_or_default(),
        pmid: c["pdbx_database_id_PubMed"].as_u64(),
        doi: text(&c["pdbx_database_id_DOI"]),
    });
    Ok(Entry {
        id: id.to_uppercase(),
        title: text(&v["struct"]["title"]).unwrap_or_default(),
        methods: v["exptl"].as_array().map(|a| a.iter().filter_map(|e| text(&e["method"])).collect()).unwrap_or_default(),
        resolution: info["resolution_combined"][0].as_f64(),
        r_free: v["refine"][0]["ls_R_factor_R_free"].as_f64(),
        keywords: text(&v["struct_keywords"]["pdbx_keywords"]),
        composition: text(&info["polymer_composition"]),
        polymer_entities: count("polymer_entity_count"),
        ligand_entities: count("nonpolymer_entity_count"),
        chains: count("deposited_polymer_entity_instance_count"),
        residues: count("deposited_polymer_monomer_count"),
        deposited: date(&v["rcsb_accession_info"]["deposit_date"]),
        released: date(&v["rcsb_accession_info"]["initial_release_date"]),
        has_experimental_data: v["rcsb_accession_info"]["has_released_experimental_data"] == "Y",
        citation,
    })
}

/// One entry by PDB id.
pub fn entry(id: &str) -> Result<Entry> {
    let id = id.trim().to_uppercase();
    if !is_pdb_id(&id) {
        bail!("'{id}' is not a PDB id (four characters, like 1HSG)");
    }
    parse_entry(&get_json(&format!("{API}/{id}"))?.to_string())
}

pub fn format_entry(e: &Entry) -> String {
    let mut out = format!("PDB {} · {}\n", e.id, e.title);
    let method = if e.methods.is_empty() { "method not given".to_string() } else { e.methods.join(" + ").to_lowercase() };
    out.push_str(&format!(
        "{method}{}{}\n",
        e.resolution.map(|r| format!(" · {r:.2} Å")).unwrap_or_default(),
        e.r_free.map(|r| format!(" · R-free {r:.3}")).unwrap_or_default()
    ));
    out.push_str(&format!(
        "{} chain(s) of {} polymer entit{} ({} residues){}; {} ligand entit{}\n",
        e.chains,
        e.polymer_entities,
        if e.polymer_entities == 1 { "y" } else { "ies" },
        e.residues,
        e.composition.as_ref().map(|c| format!(", {c}")).unwrap_or_default(),
        e.ligand_entities,
        if e.ligand_entities == 1 { "y" } else { "ies" },
    ));
    if let Some(k) = &e.keywords {
        out.push_str(&format!("Keywords: {k}\n"));
    }
    out.push_str(&format!(
        "Deposited {} · released {}{}\n",
        e.deposited.as_deref().unwrap_or("?"),
        e.released.as_deref().unwrap_or("?"),
        if e.has_experimental_data { " · experimental data (reflections or map) public" } else { "" }
    ));
    if let Some(c) = &e.citation {
        let authors = match c.authors.len() {
            0 => String::new(),
            1..=3 => format!(" · {}", c.authors.join(", ")),
            _ => format!(" · {} et al.", c.authors[0]),
        };
        out.push_str(&format!(
            "Paper: {} {}{}{}{}{}\n",
            c.title,
            c.journal.as_deref().unwrap_or(""),
            c.year.map(|y| format!(" {y}")).unwrap_or_default(),
            authors,
            c.pmid.map(|p| format!(" · PMID {p}")).unwrap_or_default(),
            c.doi.as_ref().map(|d| format!(" · doi:{d}")).unwrap_or_default(),
        ));
    }
    out.push_str(&format!("Use fetch_pdb with {} to load the model into the project.", e.id));
    out
}

/// Which UniProt protein a chain of an entry holds, from SIFTS (PDBe).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ChainProtein {
    /// The author's chain id, as the file has it.
    pub chain: String,
    pub accession: String,
    /// `ANDR_HUMAN`.
    pub name: String,
    /// The stretch of the UniProt sequence the chain covers.
    pub unp_start: Option<u64>,
    pub unp_end: Option<u64>,
}

/// The chains of `id` and their UniProt proteins, by chain.
pub fn parse_sifts(json: &str, id: &str) -> Result<Vec<ChainProtein>> {
    let v: Value = serde_json::from_str(json).context("PDBe's answer is not JSON")?;
    let entry = v.get(id.to_lowercase()).or_else(|| v.as_object().and_then(|o| o.values().next())).context("PDBe's answer names no entry")?;
    let mut out: Vec<ChainProtein> = Vec::new();
    for (accession, protein) in entry["UniProt"].as_object().into_iter().flatten() {
        let name = protein["identifier"].as_str().or_else(|| protein["name"].as_str()).unwrap_or_default();
        for m in protein["mappings"].as_array().into_iter().flatten() {
            let Some(chain) = m["chain_id"].as_str() else { continue };
            if out.iter().any(|c| c.chain == chain && &c.accession == accession) {
                continue;
            }
            out.push(ChainProtein {
                chain: chain.to_string(),
                accession: accession.clone(),
                name: name.to_string(),
                unp_start: m["unp_start"].as_u64(),
                unp_end: m["unp_end"].as_u64(),
            });
        }
    }
    out.sort_by(|a, b| a.chain.cmp(&b.chain).then_with(|| a.accession.cmp(&b.accession)));
    Ok(out)
}

/// UniProt proteins of an entry's chains (SIFTS, at PDBe). Only the id is sent.
pub fn uniprot_for_chains(id: &str) -> Result<Vec<ChainProtein>> {
    let id = id.trim().to_lowercase();
    if !is_pdb_id(&id) {
        bail!("'{id}' is not a PDB id (four characters, like 1HSG)");
    }
    let json = get_json(&format!("https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{id}"))?;
    parse_sifts(&json.to_string(), &id)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENTRY: &str = include_str!("../tests/fixtures/rcsb_entry.json");
    /// SIFTS for 2AM9, the androgen receptor's ligand-binding domain.
    const SIFTS: &str = include_str!("../tests/fixtures/pdbe_sifts_uniprot.json");

    #[test]
    fn maps_chains_to_uniprot() {
        let chains = parse_sifts(SIFTS, "2AM9").unwrap();
        assert_eq!(chains.len(), 1);
        let c = &chains[0];
        assert_eq!((c.chain.as_str(), c.accession.as_str(), c.name.as_str()), ("A", "P10275", "ANDR_HUMAN"));
        assert_eq!((c.unp_start, c.unp_end), (Some(655), Some(920)));
        assert!(parse_sifts("{}", "2am9").is_err());
        assert!(uniprot_for_chains("nope").is_err());
    }

    #[test]
    fn reads_an_entry() {
        let e = parse_entry(ENTRY).unwrap();
        assert_eq!(e.id, "1HSG");
        assert!(e.title.starts_with("CRYSTAL STRUCTURE AT 1.9 ANGSTROMS"), "{}", e.title);
        assert_eq!(e.methods, ["X-RAY DIFFRACTION"]);
        assert_eq!((e.resolution, e.chains, e.residues, e.ligand_entities), (Some(2.0), 2, 198, 1));
        assert_eq!((e.deposited.as_deref(), e.released.as_deref()), (Some("1995-03-31"), Some("1996-04-03")));
        assert!(!e.has_experimental_data);
        let c = e.citation.as_ref().unwrap();
        assert_eq!((c.pmid, c.year, c.journal.as_deref()), (Some(7929352), Some(1994), Some("J Biol Chem")));
        let text = format_entry(&e);
        assert!(text.contains("x-ray diffraction · 2.00 Å") && text.contains("PMID 7929352") && text.contains("fetch_pdb with 1HSG"), "{text}");
    }

    #[test]
    fn recognises_pdb_ids() {
        for yes in ["1HSG", "7ga8", "8Q53"] {
            assert!(is_pdb_id(yes), "{yes}");
        }
        for no in ["HSG1", "0ABC", "1HS", "1HSG5", "1H-G"] {
            assert!(!is_pdb_id(no), "{no}");
        }
        assert!(entry("nope").is_err());
    }
}
