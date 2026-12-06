//! UniProt: protein search and entries, with the links onward: PDB structures,
//! the ChEMBL target, and (see [`crate::alphafold`]) a predicted model.

use crate::http::{enc, get_json};
use crate::{clip, one_line};
use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde_json::Value;

const API: &str = "https://rest.uniprot.org/uniprotkb";

/// What an entry is asked for: identity, function and location, the sequence
/// annotations (domains, disorder, sites, modifications, variants) and the
/// links to the PDB and ChEMBL.
const ENTRY_FIELDS: &str = "accession,id,protein_name,gene_names,organism_name,length,reviewed,cc_function,cc_subcellular_location,ft_domain,ft_repeat,ft_zn_fing,ft_dna_bind,ft_region,ft_motif,ft_compbias,ft_signal,ft_transmem,ft_topo_dom,ft_binding,ft_act_site,ft_site,ft_mod_res,ft_carbohyd,ft_disulfid,ft_lipid,ft_crosslnk,ft_variant,ft_mutagen,xref_pdb,xref_chembl,sequence";

/// Domain-like annotations, listed in full.
const DOMAINS: &[&str] = &["Domain", "Repeat", "Zinc finger", "DNA binding", "Motif", "Signal", "Transmembrane", "Topological domain"];
/// Residue-level sites, listed in full.
const SITES: &[&str] = &["Binding site", "Active site", "Site"];
/// Modifications, listed up to a limit.
const MODIFICATIONS: &[&str] = &["Modified residue", "Glycosylation", "Disulfide bond", "Lipidation", "Cross-link"];

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Hit {
    pub accession: String,
    /// `ACE2_HUMAN`.
    pub id: String,
    pub name: String,
    pub genes: Vec<String>,
    pub organism: String,
    /// NCBI taxon id (`9606` for human), as STRING and AlphaFold take it.
    pub taxon: Option<u64>,
    pub length: u64,
    /// Swiss-Prot (curated) rather than TrEMBL (automatic).
    pub reviewed: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PdbRef {
    pub id: String,
    pub method: String,
    pub resolution: Option<f64>,
    /// `A/B=19-615`: chains and the residues of the protein they hold.
    pub chains: String,
}

/// One annotated stretch or residue of the sequence (1-based, inclusive).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Feature {
    /// UniProt's type: `Domain`, `Region`, `Binding site`, `Modified residue`…
    pub kind: String,
    pub start: Option<u64>,
    pub end: Option<u64>,
    pub description: String,
    /// For binding sites: the ligand's name.
    pub ligand: Option<String>,
    /// For variants and mutagenesis: `E>K`.
    pub change: Option<String>,
}

impl Feature {
    pub fn span(&self) -> String {
        match (self.start, self.end) {
            (Some(s), Some(e)) if s == e => s.to_string(),
            (Some(s), Some(e)) => format!("{s}-{e}"),
            (Some(s), None) => format!("{s}-?"),
            (None, Some(e)) => format!("?-{e}"),
            (None, None) => "?".to_string(),
        }
    }

    /// A region UniProt (from MobiDB-lite) marks as intrinsically disordered.
    pub fn is_disordered(&self) -> bool {
        self.kind == "Region" && self.description.eq_ignore_ascii_case("disordered")
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Entry {
    pub hit: Hit,
    pub function: Option<String>,
    pub sequence: String,
    /// Best resolution first.
    pub structures: Vec<PdbRef>,
    pub chembl_targets: Vec<String>,
    /// `Nucleus`, `Cytoplasm`…
    pub locations: Vec<String>,
    /// In sequence order.
    pub features: Vec<Feature>,
}

impl Entry {
    pub fn features_of<'a>(&'a self, kinds: &'a [&str]) -> impl Iterator<Item = &'a Feature> + 'a {
        self.features.iter().filter(move |f| kinds.contains(&f.kind.as_str()))
    }

    /// Residues inside regions marked disordered (overlaps counted once).
    pub fn disordered_residues(&self) -> u64 {
        let mut covered = vec![false; self.hit.length as usize + 1];
        for f in self.features.iter().filter(|f| f.is_disordered()) {
            if let (Some(s), Some(e)) = (f.start, f.end) {
                for i in s..=e.min(self.hit.length) {
                    covered[i as usize] = true;
                }
            }
        }
        covered.iter().filter(|c| **c).count() as u64
    }
}

fn parse_feature(f: &Value) -> Option<Feature> {
    let at = |end: &str| f["location"][end]["value"].as_u64();
    let change = f["alternativeSequence"]["originalSequence"].as_str().map(|from| {
        let to: Vec<&str> = f["alternativeSequence"]["alternativeSequences"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        format!("{from}>{}", if to.is_empty() { "missing".to_string() } else { to.join("/") })
    });
    Some(Feature {
        kind: text(&f["type"])?,
        start: at("start"),
        end: at("end"),
        description: text(&f["description"]).map(|d| one_line(&d)).unwrap_or_default(),
        ligand: text(&f["ligand"]["name"]),
        change,
    })
}

fn text(v: &Value) -> Option<String> {
    v.as_str().map(str::to_string)
}

fn parse_hit(r: &Value) -> Option<Hit> {
    let d = &r["proteinDescription"];
    let name = text(&d["recommendedName"]["fullName"]["value"])
        .or_else(|| text(&d["submissionNames"][0]["fullName"]["value"]))
        .or_else(|| text(&d["alternativeNames"][0]["fullName"]["value"]))
        .unwrap_or_default();
    Some(Hit {
        accession: text(&r["primaryAccession"])?,
        id: text(&r["uniProtkbId"]).unwrap_or_default(),
        name,
        genes: r["genes"].as_array().map(|g| g.iter().filter_map(|g| text(&g["geneName"]["value"])).collect()).unwrap_or_default(),
        organism: text(&r["organism"]["scientificName"]).unwrap_or_default(),
        taxon: r["organism"]["taxonId"].as_u64(),
        length: r["sequence"]["length"].as_u64().unwrap_or(0),
        reviewed: r["entryType"].as_str().is_some_and(|t| t.contains("Swiss-Prot")),
    })
}

pub fn parse_search(json: &str) -> Result<Vec<Hit>> {
    let v: Value = serde_json::from_str(json).context("UniProt's answer is not JSON")?;
    let list = v["results"].as_array().context("UniProt's answer has no results list")?;
    Ok(list.iter().filter_map(parse_hit).collect())
}

pub fn parse_entry(json: &str) -> Result<Entry> {
    let r: Value = serde_json::from_str(json).context("UniProt's answer is not JSON")?;
    let hit = parse_hit(&r).context("UniProt's entry has no accession")?;
    let function = r["comments"].as_array().and_then(|c| {
        c.iter()
            .find(|c| c["commentType"] == "FUNCTION")
            .and_then(|c| c["texts"][0]["value"].as_str())
            .map(one_line)
    });
    let mut structures = Vec::new();
    let mut chembl_targets = Vec::new();
    for x in r["uniProtKBCrossReferences"].as_array().into_iter().flatten() {
        let prop = |key: &str| {
            x["properties"].as_array().and_then(|p| p.iter().find(|p| p["key"] == key)).and_then(|p| text(&p["value"]))
        };
        match x["database"].as_str() {
            Some("PDB") => structures.push(PdbRef {
                id: text(&x["id"]).unwrap_or_default(),
                method: prop("Method").unwrap_or_default(),
                // "2.20 A" or "-" for NMR.
                resolution: prop("Resolution").and_then(|r| r.split_whitespace().next().and_then(|n| n.parse().ok())),
                chains: prop("Chains").unwrap_or_default(),
            }),
            Some("ChEMBL") => chembl_targets.extend(text(&x["id"])),
            _ => {}
        }
    }
    structures.sort_by(|a, b| {
        a.resolution.unwrap_or(f64::MAX).total_cmp(&b.resolution.unwrap_or(f64::MAX)).then_with(|| a.id.cmp(&b.id))
    });
    let locations = parse_locations(&r);
    let mut features: Vec<Feature> = r["features"].as_array().into_iter().flatten().filter_map(parse_feature).collect();
    features.sort_by_key(|f| (f.start.unwrap_or(0), f.end.unwrap_or(0)));
    Ok(Entry {
        hit,
        function,
        sequence: text(&r["sequence"]["value"]).unwrap_or_default(),
        structures,
        chembl_targets,
        locations,
        features,
    })
}

/// An entry's subcellular locations, as UniProt words them
/// (`Cytoplasmic vesicle, autophagosome membrane`), each once.
fn parse_locations(r: &Value) -> Vec<String> {
    r["comments"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|c| c["commentType"] == "SUBCELLULAR LOCATION")
        .flat_map(|c| c["subcellularLocations"].as_array().cloned().unwrap_or_default())
        .filter_map(|l| text(&l["location"]["value"]))
        .fold(Vec::new(), |mut all, l| {
            if !all.contains(&l) {
                all.push(l);
            }
            all
        })
}

/// The compartment a location belongs to: the part before the first comma,
/// without a membrane or sub-space qualifier, so a protein on the
/// mitochondrial outer membrane meets one on the mitochondrial membrane
/// (`Cytoplasmic vesicle, autophagosome membrane` → `Cytoplasmic vesicle`,
/// `Mitochondrion outer membrane` → `Mitochondrion`). The cell membrane is
/// its own compartment.
pub fn compartment(location: &str) -> &str {
    const QUALIFIERS: [&str; 6] = [" outer membrane", " inner membrane", " intermembrane space", " membrane", " lumen", " matrix"];
    let head = location.split(',').next().unwrap_or(location).trim();
    let lower = head.to_ascii_lowercase();
    let mut end = head.len();
    for q in QUALIFIERS {
        if lower[..end].ends_with(q) {
            end -= q.len();
            break;
        }
    }
    let core = head[..end].trim_end();
    if core.is_empty() || core.eq_ignore_ascii_case("cell") { head } else { core }
}

/// Do two proteins share a compartment? Compared at the top level, so
/// `Nucleus, PML body` and `Nucleus` meet; finer places do not count.
pub fn share_compartment(a: &[String], b: &[String]) -> bool {
    a.iter().any(|x| b.iter().any(|y| compartment(x).eq_ignore_ascii_case(compartment(y))))
}

/// Accession → locations, from a search asked for `cc_subcellular_location`.
pub fn parse_locations_search(json: &str) -> Result<Vec<(String, Vec<String>)>> {
    let v: Value = serde_json::from_str(json).context("UniProt's answer is not JSON")?;
    let list = v["results"].as_array().context("UniProt's answer has no results list")?;
    Ok(list.iter().filter_map(|r| Some((text(&r["primaryAccession"])?, parse_locations(r)))).collect())
}

/// The subcellular locations of up to 25 entries, in one request.
pub fn locations_of(accessions: &[String]) -> Result<Vec<(String, Vec<String>)>> {
    let valid: Vec<&String> = accessions.iter().filter(|a| is_accession(a)).take(25).collect();
    if valid.is_empty() {
        return Ok(Vec::new());
    }
    let query = valid.iter().map(|a| format!("accession:{a}")).collect::<Vec<_>>().join(" OR ");
    let url = format!("{API}/search?format=json&size={}&fields=accession,cc_subcellular_location&query={}", valid.len(), enc(&query));
    parse_locations_search(&get_json(&url)?.to_string())
}

/// Does this look like a UniProt accession (`P03366`, `Q9BYF1`, `A0A0B4J2F0`)?
pub fn is_accession(text: &str) -> bool {
    let t = text.trim();
    let b = t.as_bytes();
    let short = b.len() == 6
        && matches!(b[0], b'O' | b'P' | b'Q')
        && b[1].is_ascii_digit()
        && b[2..5].iter().all(u8::is_ascii_alphanumeric)
        && b[5].is_ascii_digit();
    let other = (b.len() == 6 || b.len() == 10)
        && b[0].is_ascii_alphabetic()
        && b[1].is_ascii_digit()
        && b[2..].iter().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        && t.chars().next().is_some_and(|c| c.is_ascii_uppercase());
    short || other
}

/// Search proteins. `reviewed_only` keeps Swiss-Prot entries, which are
/// curated; without it a search is mostly automatic entries.
pub fn search(query: &str, max: usize, reviewed_only: bool) -> Result<Vec<Hit>> {
    let query = query.trim();
    if query.is_empty() {
        bail!("give something to search for: a protein or gene name, an organism, an accession");
    }
    let q = if reviewed_only && !query.contains("reviewed:") { format!("({query}) AND reviewed:true") } else { query.to_string() };
    let url = format!(
        "{API}/search?format=json&size={}&fields=accession,id,protein_name,gene_names,organism_name,length,reviewed&query={}",
        max.clamp(1, 25),
        enc(&q)
    );
    parse_search(&get_json(&url)?.to_string())
}

/// One entry by accession.
pub fn entry(accession: &str) -> Result<Entry> {
    let accession = accession.trim().to_uppercase();
    if !is_accession(&accession) {
        bail!("'{accession}' is not a UniProt accession (like P03366 or Q9BYF1); use search_uniprot to find one");
    }
    let url = format!(
        "{API}/{accession}?format=json&fields={ENTRY_FIELDS}"
    );
    parse_entry(&get_json(&url)?.to_string())
}

/// The reviewed UniProt accession of a STRING protein (`9606.ENSP00000363822`),
/// through UniProt's cross-reference to STRING; failing that, by gene name in
/// that species. `None` when neither finds a reviewed entry.
pub fn accession_for_string(string_id: &str, gene: &str, taxon: u64) -> Result<Option<String>> {
    let by_xref = format!("xref:string-{string_id} AND reviewed:true");
    if let Some(hit) = search(&by_xref, 1, false)?.into_iter().next() {
        return Ok(Some(hit.accession));
    }
    if gene.trim().is_empty() || taxon == 0 {
        return Ok(None);
    }
    let by_gene = format!("gene_exact:{} AND organism_id:{taxon} AND reviewed:true", gene.trim());
    Ok(search(&by_gene, 1, false)?.into_iter().next().map(|h| h.accession))
}

pub fn format_hits(hits: &[Hit], query: &str) -> String {
    if hits.is_empty() {
        return format!("UniProt has no protein for \"{query}\". Try a gene name, a fuller protein name, or turn off reviewed_only.");
    }
    let mut out = format!("UniProt: {} proteins for \"{query}\":\n", hits.len());
    for h in hits {
        out.push_str(&format!(
            "  {} · {} · {}{} · {} · {} aa{}\n",
            h.accession,
            h.id,
            h.name,
            if h.genes.is_empty() { String::new() } else { format!(" ({})", h.genes.join(", ")) },
            h.organism,
            h.length,
            if h.reviewed { " · reviewed" } else { " · unreviewed" }
        ));
    }
    out.push_str("Use get_uniprot_entry for its function, structures and ChEMBL target.");
    out
}

/// Lists in [`format_entry`] that are summarised unless asked for in full.
pub const LONG_LISTS: [&str; 3] = ["variants", "mutagenesis", "modifications"];

/// Shown of a long list when it is not asked for in full.
const PREVIEW: usize = 6;

fn feature_line(f: &Feature) -> String {
    let mut line = format!("  {} {}", f.span(), f.kind);
    if !f.description.is_empty() {
        line.push_str(&format!(": {}", clip(&f.description, 140)));
    }
    if let Some(l) = &f.ligand {
        line.push_str(&format!("{}binds {l}", if f.description.is_empty() { ": " } else { "; " }));
    }
    if let Some(c) = &f.change {
        line.push_str(&format!(" ({c})"));
    }
    line.push('\n');
    line
}

/// A heading and the features under it; `full` lists them all, else a preview.
fn feature_block(out: &mut String, title: &str, list: &[&Feature], full: bool, key: &str) {
    if list.is_empty() {
        return;
    }
    out.push_str(&format!("{title} ({}):\n", list.len()));
    let shown = if full { list.len() } else { list.len().min(PREVIEW) };
    for f in &list[..shown] {
        out.push_str(&feature_line(f));
    }
    if shown < list.len() {
        out.push_str(&format!("  … {} more: get_uniprot_entry with show [\"{key}\"] lists them all\n", list.len() - shown));
    }
}

/// The entry as text for the assistant. `full` names the [`LONG_LISTS`] to
/// give in full; the rest are cut to a preview.
pub fn format_entry(e: &Entry, full: &[&str]) -> String {
    let h = &e.hit;
    let mut out = format!(
        "{} · {} · {}{}\n{} · {} aa · {}\n",
        h.accession,
        h.id,
        h.name,
        if h.genes.is_empty() { String::new() } else { format!(" ({})", h.genes.join(", ")) },
        h.organism,
        h.length,
        if h.reviewed { "reviewed (Swiss-Prot)" } else { "unreviewed (TrEMBL)" }
    );
    if let Some(f) = &e.function {
        out.push_str(&format!("Function: {}\n", clip(f, 600)));
    }
    if !e.locations.is_empty() {
        out.push_str(&format!("Location: {}\n", e.locations.join(", ")));
    }

    let domains: Vec<&Feature> = e.features_of(DOMAINS).collect();
    feature_block(&mut out, "Domains and motifs", &domains, true, "");
    let disordered: Vec<&Feature> = e.features.iter().filter(|f| f.is_disordered()).collect();
    if !disordered.is_empty() {
        let n = e.disordered_residues();
        out.push_str(&format!(
            "Disordered regions ({}; {n} of {} residues, {:.0}%): {}\n",
            disordered.len(),
            h.length,
            100.0 * n as f64 / h.length.max(1) as f64,
            disordered.iter().map(|f| f.span()).collect::<Vec<_>>().join(", ")
        ));
    }
    let regions: Vec<&Feature> = e.features.iter().filter(|f| f.kind == "Region" && !f.is_disordered()).collect();
    feature_block(&mut out, "Other regions", &regions, true, "");
    let bias: Vec<&Feature> = e.features_of(&["Compositional bias"]).collect();
    if !bias.is_empty() {
        out.push_str(&format!(
            "Compositional bias: {}\n",
            bias.iter().map(|f| format!("{} {}", f.span(), f.description.to_lowercase())).collect::<Vec<_>>().join(", ")
        ));
    }
    let sites: Vec<&Feature> = e.features_of(SITES).collect();
    feature_block(&mut out, "Binding and active sites", &sites, true, "");
    let mods: Vec<&Feature> = e.features_of(MODIFICATIONS).collect();
    feature_block(&mut out, "Modifications", &mods, full.contains(&"modifications"), "modifications");
    let variants: Vec<&Feature> = e.features_of(&["Natural variant"]).collect();
    feature_block(&mut out, "Natural variants", &variants, full.contains(&"variants"), "variants");
    let mutagenesis: Vec<&Feature> = e.features_of(&["Mutagenesis"]).collect();
    feature_block(&mut out, "Mutagenesis", &mutagenesis, full.contains(&"mutagenesis"), "mutagenesis");

    if e.structures.is_empty() {
        out.push_str("Experimental structures: none in the PDB. fetch_alphafold gives a predicted model.\n");
    } else {
        out.push_str(&format!("Experimental structures: {} in the PDB; best resolution first (use fetch_pdb with the id):\n", e.structures.len()));
        for s in e.structures.iter().take(8) {
            out.push_str(&format!(
                "  {} · {} · {} · chains {}\n",
                s.id,
                s.method,
                s.resolution.map_or("no resolution".to_string(), |r| format!("{r:.2} Å")),
                s.chains
            ));
        }
        if e.structures.len() > 8 {
            out.push_str(&format!("  … and {} more\n", e.structures.len() - 8));
        }
    }
    if e.chembl_targets.is_empty() {
        out.push_str("ChEMBL target: none listed.\n");
    } else {
        out.push_str(&format!("ChEMBL target: {} (chembl_activities lists measured potencies)\n", e.chembl_targets.join(", ")));
    }
    out.push_str(&format!("Sequence ({} aa): {}\n", e.sequence.len(), clip(&e.sequence, 120)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEARCH: &str = include_str!("../tests/fixtures/uniprot_search.json");
    const ENTRY: &str = include_str!("../tests/fixtures/uniprot_entry.json");
    /// The androgen receptor, asked for with every field `entry` asks for.
    const AR: &str = include_str!("../tests/fixtures/uniprot_entry_features.json");
    /// `xref:string-9606.ENSP00000219548 AND reviewed:true`: STUB1.
    const STRING_XREF: &str = include_str!("../tests/fixtures/uniprot_string_xref.json");

    #[test]
    fn reads_domains_disorder_sites_and_variants() {
        let e = parse_entry(AR).unwrap();
        assert_eq!((e.hit.accession.as_str(), e.hit.length), ("P10275", 920));
        assert_eq!(e.locations, ["Nucleus", "Cytoplasm"]);
        let dbd = e.features.iter().find(|f| f.kind == "DNA binding").unwrap();
        assert_eq!((dbd.start, dbd.end, dbd.description.as_str()), (Some(560), Some(632), "Nuclear receptor"));
        let lbd = e.features.iter().find(|f| f.kind == "Domain").unwrap();
        assert_eq!((lbd.span().as_str(), lbd.description.as_str()), ("669-900", "NR LBD"));
        // MobiDB-lite's disordered regions in the N-terminal domain.
        let disordered: Vec<String> = e.features.iter().filter(|f| f.is_disordered()).map(Feature::span).collect();
        assert_eq!(disordered, ["36-167", "195-228"]);
        assert_eq!(e.disordered_residues(), 132 + 34);
        let site = e.features.iter().find(|f| f.kind == "Binding site").unwrap();
        assert_eq!(site.ligand.as_deref(), Some("17beta-hydroxy-5alpha-androstan-3-one"));
        let v = e.features.iter().find(|f| f.kind == "Natural variant").unwrap();
        assert_eq!((v.start, v.change.as_deref()), (Some(2), Some("E>K")));
        assert!(e.features.windows(2).all(|w| w[0].start <= w[1].start), "in sequence order");
    }

    #[test]
    fn long_lists_are_previewed_unless_asked_for() {
        let e = parse_entry(AR).unwrap();
        let short = format_entry(&e, &[]);
        for part in ["Location: Nucleus, Cytoplasm", "560-632 DNA binding: Nuclear receptor", "669-900 Domain: NR LBD",
            "Disordered regions (2; 166 of 920 residues, 18%): 36-167, 195-228", "binds 17beta-hydroxy",
            "Natural variants (219)", "213 more", "show [\"variants\"]"] {
            assert!(short.contains(part), "missing {part:?} in:\n{short}");
        }
        let full = format_entry(&e, &["variants"]);
        assert!(!full.contains("213 more") && full.matches(" Natural variant").count() == 219);
        assert!(short.len() < 12_000, "fits the tool output limit: {}", short.len());
        // The older fixture has no features and still formats.
        assert!(!format_entry(&parse_entry(ENTRY).unwrap(), &[]).contains("Disordered"));
    }

    #[test]
    fn reads_a_search() {
        let hits = parse_search(SEARCH).unwrap();
        assert_eq!(hits.len(), 3);
        let human = hits.iter().find(|h| h.accession == "Q9BYF1").expect("human ACE2");
        assert_eq!(human.id, "ACE2_HUMAN");
        assert_eq!(human.name, "Angiotensin-converting enzyme 2");
        assert_eq!(human.genes, ["ACE2"]);
        assert_eq!((human.organism.as_str(), human.length, human.reviewed), ("Homo sapiens", 805, true));
        assert_eq!(human.taxon, Some(9606));
        assert!(parse_search("{}").is_err());
    }

    #[test]
    fn reads_an_entry_with_its_links() {
        let e = parse_entry(ENTRY).unwrap();
        assert_eq!(e.hit.accession, "Q9BYF1");
        assert_eq!(e.sequence.len(), 805);
        assert!(e.function.as_deref().unwrap().contains("carboxypeptidase"));
        assert!(e.structures.len() > 50, "{}", e.structures.len());
        // Best resolution first; the 2.20 A entry is there with its chains.
        assert!(e.structures.windows(2).all(|w| w[0].resolution.unwrap_or(99.0) <= w[1].resolution.unwrap_or(99.0)));
        let r42 = e.structures.iter().find(|s| s.id == "1R42").unwrap();
        assert_eq!((r42.method.as_str(), r42.resolution, r42.chains.as_str()), ("X-ray", Some(2.2), "A=1-615"));
        assert_eq!(e.chembl_targets, ["CHEMBL3736"]);
    }

    #[test]
    fn recognises_accessions() {
        for yes in ["P03366", "Q9BYF1", "O15527", "A0A0B4J2F0", "a0a0b4j2f0"] {
            assert!(is_accession(&yes.to_uppercase()), "{yes}");
        }
        for no in ["ACE2", "ACE2_HUMAN", "P0336", "hiv protease", "1HSG", ""] {
            assert!(!is_accession(no), "{no}");
        }
        assert!(entry("not an accession").unwrap_err().to_string().contains("search_uniprot"));
        assert!(search("  ", 3, true).is_err());
    }

    #[test]
    fn formats_with_the_next_step() {
        let text = format_entry(&parse_entry(ENTRY).unwrap(), &[]);
        assert!(text.contains("Q9BYF1") && text.contains("9SPA · X-ray · 1.79 Å") && text.contains("CHEMBL3736") && text.contains("348 in the PDB") && text.contains("fetch_pdb"), "{text}");
        let hits = format_hits(&parse_search(SEARCH).unwrap(), "ACE2");
        assert!(hits.contains("ACE2_HUMAN") && hits.contains("get_uniprot_entry"));
        assert!(format_hits(&[], "zzz").contains("no protein"));
    }

    #[test]
    fn reads_locations_of_several_entries_and_compares_compartments() {
        let found = parse_locations_search(include_str!("../tests/fixtures/uniprot_locations.json")).unwrap();
        let of = |acc: &str| found.iter().find(|(a, _)| a == acc).map(|(_, l)| l.clone()).unwrap();
        let (lc3b, p62, ar) = (of("Q9GZQ8"), of("Q13501"), of("P10275"));
        assert_eq!(lc3b[0], "Cytoplasmic vesicle, autophagosome membrane");
        assert!(p62.contains(&"Nucleus, PML body".to_string()));
        assert_eq!(ar, ["Nucleus", "Cytoplasm"]);
        assert_eq!(compartment("Cytoplasm, cytoskeleton"), "Cytoplasm");
        assert_eq!(compartment("Mitochondrion outer membrane"), "Mitochondrion");
        assert_eq!(compartment("Endoplasmic reticulum membrane"), "Endoplasmic reticulum");
        assert_eq!(compartment("Preautophagosomal structure membrane"), "Preautophagosomal structure");
        assert_eq!(compartment("Cell membrane"), "Cell membrane");
        // FUNDC1 binds LC3 on mitochondria: UniProt words the two places differently.
        assert!(share_compartment(&["Mitochondrion outer membrane".into()], &lc3b));
        // LC3B and p62 meet on autophagosomes (and in the cytoplasm); AR and p62 in the nucleus.
        assert!(share_compartment(&lc3b, &p62) && share_compartment(&ar, &p62));
        assert!(!share_compartment(&["Mitochondrion membrane".into()], &["Nucleus".into()]));
        assert!(!share_compartment(&[], &ar));
    }

    #[test]
    fn reads_the_entry_cross_referenced_from_string() {
        let hits = parse_search(STRING_XREF).unwrap();
        assert_eq!((hits[0].accession.as_str(), hits[0].id.as_str(), hits[0].taxon), ("Q9UNE7", "CHIP_HUMAN", Some(9606)));
    }

    /// Needs the network: `cargo test -p sources -- --ignored`.
    #[test]
    #[ignore]
    fn queries_uniprot_for_real() {
        let hits = search("gene_exact:ACE2 AND organism_id:9606", 3, true).unwrap();
        assert_eq!(hits[0].accession, "Q9BYF1");
        assert!(entry("Q9BYF1").unwrap().structures.len() > 50);
        assert_eq!(accession_for_string("9606.ENSP00000219548", "STUB1", 9606).unwrap().as_deref(), Some("Q9UNE7"));
    }
}
