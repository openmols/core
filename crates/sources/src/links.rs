//! Links to the databases openmols reads, recognised by their address and
//! answered from the database's own API rather than the web page. Most of these
//! sites build their pages with JavaScript, so the page itself is an empty
//! shell; the API returns the same data as text.
//!
//! Only the identifier taken from the link is sent, to the database it names.

use crate::{alphafold, chembl, pubmed, rcsb, uniprot};
use anyhow::{Result, bail};

/// What a link points at.
#[derive(Clone, Debug, PartialEq)]
pub enum Link {
    Uniprot(String),
    UniprotSearch(String),
    AlphaFold(String),
    Pdb(String),
    ChemblMolecule(String),
    ChemblTarget(String),
    Pubmed(String),
    Doi(String),
}

impl Link {
    /// What it is, for the first line of an answer.
    pub fn describe(&self) -> String {
        match self {
            Link::Uniprot(a) => format!("UniProt entry {a}"),
            Link::UniprotSearch(q) => format!("a UniProt search for \"{q}\""),
            Link::AlphaFold(a) => format!("the AlphaFold model of {a}"),
            Link::Pdb(id) => format!("PDB entry {id}"),
            Link::ChemblMolecule(id) => format!("ChEMBL molecule {id}"),
            Link::ChemblTarget(id) => format!("ChEMBL target {id}"),
            Link::Pubmed(id) => format!("PubMed record {id}"),
            Link::Doi(d) => format!("the article doi:{d}"),
        }
    }
}

/// The parts of an address: host without `www.`, lower-cased; path segments;
/// the query string. `None` for anything but http(s).
pub fn split(url: &str) -> Option<(String, Vec<String>, String)> {
    let url = url.trim();
    let rest = url.strip_prefix("https://").or_else(|| url.strip_prefix("http://")).or_else(|| {
        // A bare "www.uniprot.org/..." pasted without its scheme.
        url.starts_with("www.").then_some(url)
    })?;
    let rest = rest.split('#').next().unwrap_or(rest);
    let (place, query) = rest.split_once('?').unwrap_or((rest, ""));
    let (host, path) = place.split_once('/').unwrap_or((place, ""));
    let host = host.split('@').next_back()?.split(':').next()?.to_lowercase();
    let host = host.strip_prefix("www.").unwrap_or(&host).to_string();
    if host.is_empty() {
        return None;
    }
    let segments = path.split('/').filter(|s| !s.is_empty()).map(decode).collect();
    Some((host, segments, query.to_string()))
}

/// Undo percent-encoding (and `+` for a space in a query).
fn decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok();
                match hex.and_then(|h| u8::from_str_radix(h, 16).ok()).ok_or(()) {
                    Ok(b) => {
                        out.push(b);
                        i += 3;
                        continue;
                    }
                    Err(_) => out.push(b'%'),
                }
            }
            b'+' => out.push(b' '),
            b => out.push(b),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn query_value(query: &str, key: &str) -> Option<String> {
    query.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=')?;
        (k == key).then(|| decode(v)).filter(|v| !v.trim().is_empty())
    })
}

/// `P10275.txt`, `P10275.json` → `P10275`; `AF-P10275-F1` → `P10275`.
fn accession_in(segment: &str) -> Option<String> {
    let stem = segment.split('.').next().unwrap_or(segment).to_uppercase();
    let stem = stem.strip_prefix("AF-").map_or(stem.clone(), |s| s.split('-').next().unwrap_or(s).to_string());
    uniprot::is_accession(&stem).then_some(stem)
}

/// `1hsg.cif`, `1HSG-sf.cif`, `pdb1hsg.ent` → `1HSG`.
fn pdb_id_in(segment: &str) -> Option<String> {
    let s = segment.to_lowercase();
    let s = s.strip_prefix("pdb").filter(|r| r.len() >= 4 && r.starts_with(|c: char| c.is_ascii_digit())).unwrap_or(&s);
    let id: String = s.chars().take(4).collect();
    let rest = &s[id.len()..];
    let clean_end = rest.is_empty() || rest.starts_with(['.', '-', '_']);
    (rcsb::is_pdb_id(&id) && clean_end).then(|| id.to_uppercase())
}

fn chembl_id_in(segment: &str) -> Option<String> {
    let s = segment.split('.').next().unwrap_or(segment).to_uppercase();
    chembl::is_chembl_id(&s).then_some(s)
}

fn pmid_in(segment: &str) -> Option<String> {
    let s = segment.trim();
    (!s.is_empty() && s.len() <= 9 && s.chars().all(|c| c.is_ascii_digit())).then(|| s.to_string())
}

/// Recognise a link to a database openmols reads.
pub fn recognise(url: &str) -> Option<Link> {
    let (host, seg, query) = split(url)?;
    let seg: Vec<&str> = seg.iter().map(String::as_str).collect();
    let at = |i: usize| seg.get(i).copied().unwrap_or("");
    let after = |name: &str| seg.iter().position(|s| s.eq_ignore_ascii_case(name)).map(|i| at(i + 1));
    match host.as_str() {
        "uniprot.org" | "rest.uniprot.org" | "legacy.uniprot.org" => {
            let entry = after("uniprotkb").or_else(|| after("uniprot")).filter(|s| !s.is_empty());
            match entry {
                Some(s) if s.eq_ignore_ascii_case("search") || s.eq_ignore_ascii_case("stream") => {
                    query_value(&query, "query").map(Link::UniprotSearch)
                }
                Some(s) => accession_in(s).map(Link::Uniprot),
                None => query_value(&query, "query").map(Link::UniprotSearch),
            }
        }
        "alphafold.ebi.ac.uk" | "alphafold.com" => {
            after("entry").or_else(|| after("prediction")).or_else(|| after("files")).and_then(accession_in).map(Link::AlphaFold)
        }
        "rcsb.org" | "files.rcsb.org" | "data.rcsb.org" | "files.wwpdb.org" | "pdbj.org" => {
            // /structure/1HSG, /3d-view/1HSG, /download/1HSG.cif, /mine/summary/1hsg…
            seg.iter().rev().find_map(|s| pdb_id_in(s)).map(Link::Pdb)
        }
        "ebi.ac.uk" if at(0) == "pdbe" => after("pdb").or_else(|| seg.last().copied()).and_then(pdb_id_in).map(Link::Pdb),
        "ebi.ac.uk" if at(0) == "chembl" || at(0) == "chembl-api" => {
            let id = seg.iter().find_map(|s| chembl_id_in(s))?;
            let target = seg.iter().any(|s| s.contains("target"));
            Some(if target { Link::ChemblTarget(id) } else { Link::ChemblMolecule(id) })
        }
        "ebi.ac.uk" if at(0) == "alphafold" => None,
        "pubmed.ncbi.nlm.nih.gov" => pmid_in(at(0)).map(Link::Pubmed),
        "ncbi.nlm.nih.gov" if at(0) == "pubmed" => pmid_in(at(1)).map(Link::Pubmed),
        "europepmc.org" => {
            let i = seg.iter().position(|s| s.eq_ignore_ascii_case("MED"))?;
            pmid_in(at(i + 1)).map(Link::Pubmed)
        }
        "doi.org" | "dx.doi.org" => {
            let doi = seg.join("/");
            if doi.starts_with("10.2210/pdb") {
                // The PDB's own DOIs: 10.2210/pdb1hsg/pdb.
                return pdb_id_in(at(1).trim_start_matches("pdb")).map(Link::Pdb);
            }
            doi.starts_with("10.").then_some(Link::Doi(doi))
        }
        _ => None,
    }
}

/// Answer a recognised link from its database. `show` names
/// [`uniprot::LONG_LISTS`] to list in full.
pub fn open(link: &Link, show: &[&str]) -> Result<String> {
    let body = match link {
        Link::Uniprot(a) => uniprot::format_entry(&uniprot::entry(a)?, show),
        Link::UniprotSearch(q) => uniprot::format_hits(&uniprot::search(q, 10, false)?, q),
        Link::AlphaFold(a) => {
            let p = alphafold::prediction(a)?;
            format!(
                "AlphaFold model {} (v{}) of {}{}: mean pLDDT {}{}.\nUse fetch_alphafold with {} to load it; get_uniprot_entry {} gives the protein's annotations.",
                p.entry_id,
                p.version,
                p.description,
                p.gene.as_ref().map(|g| format!(" ({g})")).unwrap_or_default(),
                p.mean_plddt.map_or("unknown".to_string(), |x| format!("{x:.1}")),
                p.mean_plddt.map(|x| format!(", {}", alphafold::confidence_words(x))).unwrap_or_default(),
                p.accession,
                p.accession,
            )
        }
        Link::Pdb(id) => rcsb::format_entry(&rcsb::entry(id)?),
        Link::ChemblMolecule(id) => match chembl::molecule(id)? {
            Some(m) => chembl::format_molecules(1, &[m], id),
            None => bail!("ChEMBL has no molecule {id}; if it is a target, its page is under /target/"),
        },
        Link::ChemblTarget(id) => match chembl::target(id)? {
            Some(t) => format!("{}Use chembl_activities with target {id} for its measured binders.", chembl::format_targets(&[t], id)),
            None => bail!("ChEMBL has no target {id}"),
        },
        Link::Pubmed(id) => {
            let found = pubmed::articles(std::slice::from_ref(id))?;
            if found.is_empty() {
                bail!("PubMed has no record {id}");
            }
            pubmed::format(&pubmed::Search { total: 1, articles: found }, &format!("PMID {id}"))
        }
        Link::Doi(doi) => {
            let found = pubmed::by_doi(doi)?;
            if found.articles.is_empty() {
                format!(
                    "PubMed has no record of doi:{doi}. fetch_url can read the publisher's page (https://doi.org/{doi}) if the user allows that site."
                )
            } else {
                pubmed::format(&found, &format!("doi:{doi}"))
            }
        }
    };
    Ok(format!("{} (read from the database's API, not the web page):\n{body}", link.describe()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(url: &str) -> Option<Link> {
        recognise(url)
    }

    #[test]
    fn database_pages_become_identifiers() {
        use Link::*;
        for (url, want) in [
            ("https://www.uniprot.org/uniprotkb/P10275/entry", Uniprot("P10275".into())),
            ("https://www.uniprot.org/uniprotkb/P10275/entry#function", Uniprot("P10275".into())),
            ("https://rest.uniprot.org/uniprotkb/p10275.json", Uniprot("P10275".into())),
            ("https://www.uniprot.org/uniprot/P10275.txt", Uniprot("P10275".into())),
            ("www.uniprot.org/uniprotkb/A0A0B4J2F0/entry", Uniprot("A0A0B4J2F0".into())),
            ("https://www.uniprot.org/uniprotkb?query=androgen+receptor", UniprotSearch("androgen receptor".into())),
            ("https://alphafold.ebi.ac.uk/entry/P10275", AlphaFold("P10275".into())),
            ("https://alphafold.ebi.ac.uk/entry/AF-P10275-F1", AlphaFold("P10275".into())),
            ("https://www.rcsb.org/structure/1HSG", Pdb("1HSG".into())),
            ("https://www.rcsb.org/3d-view/7ga8", Pdb("7GA8".into())),
            ("https://files.rcsb.org/download/7GA8-sf.cif", Pdb("7GA8".into())),
            ("https://files.rcsb.org/download/1hsg.pdb", Pdb("1HSG".into())),
            ("https://www.ebi.ac.uk/pdbe/entry/pdb/1hsg", Pdb("1HSG".into())),
            ("https://doi.org/10.2210/pdb1hsg/pdb", Pdb("1HSG".into())),
            ("https://www.ebi.ac.uk/chembl/explore/compound/CHEMBL25", ChemblMolecule("CHEMBL25".into())),
            ("https://www.ebi.ac.uk/chembl/compound_report_card/CHEMBL25/", ChemblMolecule("CHEMBL25".into())),
            ("https://www.ebi.ac.uk/chembl/explore/target/CHEMBL1871", ChemblTarget("CHEMBL1871".into())),
            ("https://www.ebi.ac.uk/chembl/target_report_card/CHEMBL1871/", ChemblTarget("CHEMBL1871".into())),
            ("https://pubmed.ncbi.nlm.nih.gov/7929352/", Pubmed("7929352".into())),
            ("https://www.ncbi.nlm.nih.gov/pubmed/7929352", Pubmed("7929352".into())),
            ("https://europepmc.org/article/MED/7929352", Pubmed("7929352".into())),
            ("https://doi.org/10.1021/acs.jcim.3c01234", Doi("10.1021/acs.jcim.3c01234".into())),
        ] {
            assert_eq!(r(url), Some(want), "{url}");
        }
    }

    #[test]
    fn other_addresses_are_not_guessed_at() {
        for url in [
            "https://www.uniprot.org/",
            "https://www.uniprot.org/uniprotkb/not-an-accession/entry",
            "https://www.rcsb.org/",
            "https://www.ebi.ac.uk/chembl/",
            "https://pubmed.ncbi.nlm.nih.gov/?term=androgen",
            "https://www.nature.com/articles/s41586-021-03819-2",
            "ftp://files.rcsb.org/1hsg.pdb",
            "file:///C:/secret.pdb",
            "not a url",
            "",
        ] {
            assert_eq!(r(url), None, "{url}");
        }
    }

    #[test]
    fn addresses_split_into_parts() {
        let (host, seg, query) = split("https://user@WWW.Example.org:8080/a/b%20c/?x=1#frag").unwrap();
        assert_eq!((host.as_str(), seg, query.as_str()), ("example.org", vec!["a".to_string(), "b c".to_string()], "x=1"));
        assert_eq!(decode("50%"), "50%");
        assert_eq!(decode("%zz"), "%zz");
    }

    /// Needs the network: `cargo test -p sources -- --ignored`.
    #[test]
    #[ignore]
    fn opens_links_for_real() {
        let text = open(&r("https://www.uniprot.org/uniprotkb/P10275/entry").unwrap(), &[]).unwrap();
        assert!(text.contains("Disordered regions") && text.contains("NR LBD"), "{text}");
        assert!(open(&r("https://www.rcsb.org/structure/1HSG").unwrap(), &[]).unwrap().contains("PMID 7929352"));
        assert!(open(&r("https://www.ebi.ac.uk/chembl/explore/compound/CHEMBL25").unwrap(), &[]).unwrap().contains("CHEMBL25"));
        assert!(open(&r("https://pubmed.ncbi.nlm.nih.gov/7929352/").unwrap(), &[]).unwrap().contains("7929352"));
    }
}
