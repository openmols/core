//! STRING (string-db.org): which proteins a protein is known or predicted to
//! associate with, and the evidence for each link, in seven channels.
//!
//! A score is STRING's confidence that two proteins are functionally
//! associated (0-1); the `physical` network keeps evidence that they bind.
//! Neither proves that they form a complex. Data is CC BY 4.0.

use crate::clip;
use crate::http::{enc, get_json};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const API: &str = "https://string-db.org/api/json";
/// STRING asks every client to name itself.
const CALLER: &str = "caller_identity=openmols";

/// The seven evidence channels, in STRING's order: the key in its JSON and the name shown.
pub const CHANNELS: [(&str, &str); 7] = [
    ("nscore", "neighborhood"),
    ("fscore", "gene fusion"),
    ("pscore", "co-occurrence"),
    ("ascore", "co-expression"),
    ("escore", "experiments"),
    ("dscore", "databases"),
    ("tscore", "text mining"),
];

/// Confidence cut-offs STRING names (×1000): low, medium, high, highest.
pub const SCORE_LEVELS: [u32; 4] = [150, 400, 700, 900];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NetworkType {
    /// Any association: binding, pathway, co-expression, text mining…
    #[default]
    Functional,
    /// Only evidence that the proteins bind (are part of one complex).
    Physical,
}

impl NetworkType {
    pub fn name(self) -> &'static str {
        match self {
            NetworkType::Functional => "functional",
            NetworkType::Physical => "physical",
        }
    }

    pub fn parse(text: &str) -> Result<Self> {
        match text.trim().to_lowercase().as_str() {
            "functional" => Ok(NetworkType::Functional),
            "physical" => Ok(NetworkType::Physical),
            other => bail!("network_type must be functional or physical, not '{other}'"),
        }
    }
}

/// A protein as STRING names it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StringId {
    /// `9606.ENSP00000363822`.
    pub id: String,
    /// `AR`: usually the gene name.
    pub name: String,
    pub annotation: String,
    pub taxon: u64,
    pub species: String,
}

/// One link and its evidence. Scores are 0-1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Edge {
    pub a: String,
    pub b: String,
    pub name_a: String,
    pub name_b: String,
    /// Combined score.
    pub score: f64,
    /// In the order of [`CHANNELS`].
    pub channels: [f64; 7],
}

impl Edge {
    pub fn joins(&self, x: &str, y: &str) -> bool {
        (self.a == x && self.b == y) || (self.a == y && self.b == x)
    }

    pub fn touches(&self, id: &str) -> bool {
        self.a == id || self.b == id
    }

    /// The other end, seen from `id`.
    pub fn other(&self, id: &str) -> &str {
        if self.a == id { &self.b } else { &self.a }
    }

    pub fn other_name(&self, id: &str) -> &str {
        if self.a == id { &self.name_b } else { &self.name_a }
    }

    /// Index into [`CHANNELS`] of the strongest evidence.
    pub fn strongest(&self) -> usize {
        (0..7).max_by(|&i, &j| self.channels[i].total_cmp(&self.channels[j]).then(j.cmp(&i))).unwrap_or(0)
    }

    /// `experiments 0.999, text mining 0.465`: the channels with evidence, strongest first.
    pub fn evidence(&self) -> String {
        let mut order: Vec<usize> = (0..7).filter(|&i| self.channels[i] > 0.0).collect();
        order.sort_by(|&i, &j| self.channels[j].total_cmp(&self.channels[i]));
        if order.is_empty() {
            return "no channel scores given".to_string();
        }
        order.iter().map(|&i| format!("{} {:.3}", CHANNELS[i].1, self.channels[i])).collect::<Vec<_>>().join(", ")
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub string_id: String,
    pub name: String,
    pub annotation: String,
    /// Reviewed UniProt accession, when one was found.
    pub uniprot: Option<String>,
    /// Project structures that hold this protein; kept by the app as it
    /// loads them.
    #[serde(default)]
    pub structures: Vec<i64>,
    /// Subcellular locations from its UniProt entry (empty when unknown,
    /// including networks stored before locations were fetched).
    #[serde(default)]
    pub locations: Vec<String>,
}

impl Node {
    /// `Cytoplasm, Nucleus`: the top-level compartments, each once.
    pub fn compartments(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for l in &self.locations {
            let c = crate::uniprot::compartment(l);
            if !out.iter().any(|o| o.eq_ignore_ascii_case(c)) {
                out.push(c);
            }
        }
        out
    }
}

/// A protein, its partners and every link among them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Network {
    /// The query protein's STRING id; `nodes[0]`.
    pub query: String,
    pub taxon: u64,
    pub species: String,
    pub network_type: NetworkType,
    /// ×1000, as STRING takes it.
    pub required_score: u32,
    /// The query first, then partners by their score with it.
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
}

impl Network {
    pub fn node(&self, string_id: &str) -> Option<&Node> {
        self.nodes.iter().find(|n| n.string_id == string_id)
    }

    pub fn query_node(&self) -> &Node {
        &self.nodes[0]
    }

    /// A node by gene name, STRING id or UniProt accession, case ignored.
    pub fn find(&self, text: &str) -> Option<&Node> {
        let t = text.trim();
        self.nodes.iter().find(|n| {
            n.name.eq_ignore_ascii_case(t)
                || n.string_id.eq_ignore_ascii_case(t)
                || n.uniprot.as_deref().is_some_and(|u| u.eq_ignore_ascii_case(t))
        })
    }

    pub fn edge(&self, x: &str, y: &str) -> Option<&Edge> {
        self.edges.iter().find(|e| e.joins(x, y))
    }

    /// Partners of the query, strongest link first.
    pub fn partners(&self) -> Vec<(&Node, &Edge)> {
        let mut out: Vec<(&Node, &Edge)> = self
            .edges
            .iter()
            .filter(|e| e.touches(&self.query))
            .filter_map(|e| Some((self.node(e.other(&self.query))?, e)))
            .collect();
        out.sort_by(|x, y| y.1.score.total_cmp(&x.1.score).then_with(|| x.0.name.cmp(&y.0.name)));
        out
    }
}

fn text(v: &Value) -> String {
    v.as_str().unwrap_or_default().to_string()
}

/// STRING sends the taxon as a number from some endpoints and as text from others.
fn taxon(v: &Value) -> u64 {
    v.as_u64().or_else(|| v.as_str().and_then(|s| s.parse().ok())).unwrap_or(0)
}

fn score(v: &Value) -> f64 {
    v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())).unwrap_or(0.0)
}

fn list(json: &str) -> Result<Vec<Value>> {
    let v: Value = serde_json::from_str(json).context("STRING's answer is not JSON")?;
    if let Some(e) = v.get("Error").or_else(|| v.get("error")) {
        bail!("STRING: {}", e.as_str().unwrap_or("error"));
    }
    v.as_array().cloned().context("STRING's answer is not a list")
}

pub fn parse_ids(json: &str) -> Result<Vec<StringId>> {
    Ok(list(json)?
        .iter()
        .filter_map(|r| {
            Some(StringId {
                id: r["stringId"].as_str()?.to_string(),
                name: text(&r["preferredName"]),
                annotation: text(&r["annotation"]),
                taxon: taxon(&r["ncbiTaxonId"]),
                species: text(&r["taxonName"]),
            })
        })
        .collect())
}

pub fn parse_edges(json: &str) -> Result<Vec<Edge>> {
    let mut edges: Vec<Edge> = Vec::new();
    for r in list(json)? {
        let (Some(a), Some(b)) = (r["stringId_A"].as_str(), r["stringId_B"].as_str()) else {
            continue;
        };
        let edge = Edge {
            a: a.to_string(),
            b: b.to_string(),
            name_a: text(&r["preferredName_A"]),
            name_b: text(&r["preferredName_B"]),
            score: score(&r["score"]),
            channels: CHANNELS.map(|(key, _)| score(&r[key])),
        };
        // `network` can list a pair twice; keep one.
        if !edges.iter().any(|e| e.joins(a, b)) {
            edges.push(edge);
        }
    }
    Ok(edges)
}

/// Gather the query, its partners and the links among them into a network.
/// `partners` comes from [`partners`], `among` from [`network`] over them all.
pub fn assemble(query: &StringId, partners: &[Edge], among: Vec<Edge>, network_type: NetworkType, required_score: u32) -> Network {
    let mut nodes = vec![Node { string_id: query.id.clone(), name: query.name.clone(), annotation: query.annotation.clone(), uniprot: None, structures: Vec::new(), locations: Vec::new() }];
    let mut sorted: Vec<&Edge> = partners.iter().filter(|e| e.touches(&query.id)).collect();
    sorted.sort_by(|x, y| y.score.total_cmp(&x.score));
    for e in &sorted {
        let id = e.other(&query.id);
        if !nodes.iter().any(|n| n.string_id == id) {
            nodes.push(Node { string_id: id.to_string(), name: e.other_name(&query.id).to_string(), annotation: String::new(), uniprot: None, structures: Vec::new(), locations: Vec::new() });
        }
    }
    // Links among the nodes; the partner list's own edges fill any gap.
    let mut edges: Vec<Edge> = among
        .into_iter()
        .filter(|e| nodes.iter().any(|n| n.string_id == e.a) && nodes.iter().any(|n| n.string_id == e.b))
        .collect();
    for e in sorted {
        if !edges.iter().any(|x| x.joins(&e.a, &e.b)) {
            edges.push(e.clone());
        }
    }
    edges.sort_by(|x, y| y.score.total_cmp(&x.score));
    Network {
        query: query.id.clone(),
        taxon: query.taxon,
        species: query.species.clone(),
        network_type,
        required_score,
        nodes,
        edges,
    }
}

fn check_score(required_score: u32) -> Result<()> {
    ensure!((1..=1000).contains(&required_score), "required_score must be between 1 and 1000 (400 is medium, 700 high), not {required_score}");
    Ok(())
}

/// Map a name or accession to STRING's protein. `species` is an NCBI taxon id.
pub fn resolve(identifier: &str, species: Option<u64>) -> Result<StringId> {
    let identifier = identifier.trim();
    ensure!(!identifier.is_empty(), "give a protein to look up: a gene name or UniProt accession");
    let species = species.map(|s| format!("&species={s}")).unwrap_or_default();
    let url = format!("{API}/get_string_ids?identifiers={}{species}&limit=1&echo_query=1&{CALLER}", enc(identifier));
    parse_ids(&get_json(&url)?.to_string())?
        .into_iter()
        .next()
        .with_context(|| format!("STRING has no protein for '{identifier}'; give the species (NCBI taxon, e.g. 9606) or a UniProt accession"))
}

/// STRING's names and descriptions for proteins given by STRING id.
pub fn describe(ids: &[String], taxon: u64) -> Result<Vec<StringId>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let joined = ids.iter().map(|i| enc(i)).collect::<Vec<_>>().join("%0d");
    parse_ids(&get_json(&format!("{API}/get_string_ids?identifiers={joined}&species={taxon}&limit=1&{CALLER}"))?.to_string())
}

fn query_options(taxon: u64, required_score: u32, network_type: NetworkType) -> String {
    format!("species={taxon}&required_score={required_score}&network_type={}&{CALLER}", network_type.name())
}

/// The query's partners, strongest first.
pub fn partners(id: &StringId, limit: usize, required_score: u32, network_type: NetworkType) -> Result<Vec<Edge>> {
    check_score(required_score)?;
    let url = format!(
        "{API}/interaction_partners?identifiers={}&limit={}&{}",
        enc(&id.id),
        limit.clamp(1, 50),
        query_options(id.taxon, required_score, network_type)
    );
    parse_edges(&get_json(&url)?.to_string())
}

/// Every link among these proteins (STRING ids of one species).
pub fn network(ids: &[String], taxon: u64, required_score: u32, network_type: NetworkType) -> Result<Vec<Edge>> {
    check_score(required_score)?;
    ensure!(ids.len() >= 2, "a network needs at least two proteins");
    let joined = ids.iter().map(|i| enc(i)).collect::<Vec<_>>().join("%0d");
    let url = format!("{API}/network?identifiers={joined}&{}", query_options(taxon, required_score, network_type));
    parse_edges(&get_json(&url)?.to_string())
}

/// The STRING page for a protein or, with two, for their link.
pub fn link(ids: &[&str], taxon: u64) -> String {
    let joined = ids.iter().map(|i| enc(i)).collect::<Vec<_>>().join("%0d");
    if ids.len() == 1 {
        format!("https://string-db.org/network/{joined}?species={taxon}")
    } else {
        format!("https://string-db.org/cgi/network?identifiers={joined}&species={taxon}")
    }
}

fn node_label(n: &Node) -> String {
    match &n.uniprot {
        Some(u) => format!("{} ({u})", n.name),
        None => format!("{} (no reviewed UniProt entry found)", n.name),
    }
}

/// The network as text for the assistant.
pub fn format_network(n: &Network, id: Option<i64>) -> String {
    let q = n.query_node();
    let mut out = format!(
        "STRING {} network{} of {} · {} · score ≥ {:.3}\n",
        n.network_type.name(),
        id.map(|i| format!(" id={i}")).unwrap_or_default(),
        node_label(q),
        n.species,
        n.required_score as f64 / 1000.0
    );
    if !q.annotation.is_empty() {
        out.push_str(&format!("{}: {}\n", q.name, clip(&q.annotation, 220)));
    }
    if !q.locations.is_empty() {
        out.push_str(&format!("{} is found in: {}\n", q.name, q.locations.join("; ")));
    }
    let partners = n.partners();
    if partners.is_empty() {
        out.push_str("No partners at this confidence. Lower required_score (150 is low) or use the functional network.\n");
        return out;
    }
    out.push_str(&format!("Partners ({}), strongest first, with the evidence channels:\n", partners.len()));
    for (node, e) in &partners {
        let place = match (node.locations.is_empty(), q.locations.is_empty()) {
            (true, _) => String::new(),
            (false, true) => format!(" · in {}", node.compartments().join(", ")),
            (false, false) => format!(
                " · in {}{}",
                node.compartments().join(", "),
                if crate::uniprot::share_compartment(&node.locations, &q.locations) { "" } else { " (no compartment shared with the query)" }
            ),
        };
        out.push_str(&format!("  {} · score {:.3} · {}{place}\n", node_label(node), e.score, e.evidence()));
    }
    let among: Vec<&Edge> = n.edges.iter().filter(|e| !e.touches(&n.query)).collect();
    if !among.is_empty() {
        out.push_str(&format!("Links among the partners ({}):\n", among.len()));
        for e in among.iter().take(30) {
            out.push_str(&format!("  {} – {} · {:.3} · strongest: {}\n", e.name_a, e.name_b, e.score, CHANNELS[e.strongest()].1));
        }
        if among.len() > 30 {
            out.push_str(&format!("  … and {} more\n", among.len() - 30));
        }
    }
    out.push_str(
        "Scores are STRING's confidence of association, not proof of binding; experiments and databases are the direct evidence, \
         text mining the weakest. string_edge gives one link in full; load_network_proteins downloads partners' structures.\n",
    );
    out
}

/// One link in full.
pub fn format_edge(e: &Edge, taxon: u64) -> String {
    let mut out = format!("STRING link {} – {} · combined score {:.3}\n", e.name_a, e.name_b, e.score);
    for (i, (_, name)) in CHANNELS.iter().enumerate() {
        out.push_str(&format!("  {name:<14} {:.3}\n", e.channels[i]));
    }
    out.push_str(&format!("Page: {}\n", link(&[&e.a, &e.b], taxon)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDS: &str = include_str!("../tests/fixtures/string_ids.json");
    const PARTNERS: &str = include_str!("../tests/fixtures/string_partners.json");
    const NETWORK: &str = include_str!("../tests/fixtures/string_network.json");
    const AR: &str = "9606.ENSP00000363822";

    fn ar_network() -> Network {
        let q = parse_ids(IDS).unwrap().remove(0);
        assemble(&q, &parse_edges(PARTNERS).unwrap(), parse_edges(NETWORK).unwrap(), NetworkType::Functional, 400)
    }

    #[test]
    fn reads_ids() {
        let ids = parse_ids(IDS).unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!((ids[0].id.as_str(), ids[0].name.as_str(), ids[0].taxon), (AR, "AR", 9606));
        assert_eq!(ids[0].species, "Homo sapiens");
        assert!(ids[0].annotation.starts_with("Androgen receptor"));
        assert!(parse_ids("{\"Error\": \"not found\"}").unwrap_err().to_string().contains("not found"));
    }

    #[test]
    fn reads_partners_with_their_evidence() {
        let edges = parse_edges(PARTNERS).unwrap();
        assert_eq!(edges.len(), 10);
        let stub1 = edges.iter().find(|e| e.name_b == "STUB1").unwrap();
        assert_eq!(stub1.score, 0.999);
        assert_eq!(CHANNELS[stub1.strongest()].1, "experiments");
        assert!(stub1.evidence().starts_with("experiments 0.999, text mining"), "{}", stub1.evidence());
        assert!(edges.iter().all(|e| e.a == AR));
    }

    #[test]
    fn assembles_the_query_its_partners_and_their_links() {
        let n = ar_network();
        assert_eq!(n.nodes.len(), 11);
        assert_eq!(n.query_node().name, "AR");
        assert_eq!((n.taxon, n.species.as_str()), (9606, "Homo sapiens"));
        let partners = n.partners();
        assert_eq!(partners.len(), 10);
        assert!(partners.windows(2).all(|w| w[0].1.score >= w[1].1.score));
        // The network endpoint adds links between partners, and taxa sent as text read the same.
        assert!(n.edges.iter().any(|e| !e.touches(AR)));
        assert!(n.edges.iter().all(|e| n.node(&e.a).is_some() && n.node(&e.b).is_some()));
        let pairs: Vec<(&str, &str)> = n.edges.iter().map(|e| (e.a.as_str(), e.b.as_str())).collect();
        for (i, p) in pairs.iter().enumerate() {
            assert!(!pairs[i + 1..].iter().any(|q| (q.0 == p.0 && q.1 == p.1) || (q.0 == p.1 && q.1 == p.0)), "duplicate {p:?}");
        }
        assert_eq!(n.find("stub1").unwrap().name, "STUB1");
        assert!(n.find("nothing").is_none());
    }

    #[test]
    fn round_trips_as_json() {
        let n = ar_network();
        let back: Network = serde_json::from_str(&serde_json::to_string(&n).unwrap()).unwrap();
        assert_eq!(back, n);
    }

    #[test]
    fn formats_for_the_assistant() {
        let mut n = ar_network();
        n.nodes[0].uniprot = Some("P10275".into());
        let text = format_network(&n, Some(3));
        for part in ["functional network id=3 of AR (P10275)", "score ≥ 0.400", "Partners (10)", "STUB1", "experiments 0.999", "Links among the partners", "string_edge", "load_network_proteins"] {
            assert!(text.contains(part), "missing {part:?} in:\n{text}");
        }
        assert!(text.len() < 12_000);
        let e = n.edge(AR, n.find("MDM2").unwrap().string_id.as_str()).unwrap();
        let edge = format_edge(e, 9606);
        assert!(edge.contains("experiments") && edge.contains("text mining") && edge.contains("string-db.org"), "{edge}");
        // No locations fetched: nothing is said about them.
        assert!(!text.contains(" · in "));
    }

    #[test]
    fn says_where_partners_are_and_whether_they_meet_the_query() {
        let mut n = ar_network();
        n.nodes[0].locations = vec!["Nucleus".into(), "Cytoplasm".into()];
        let set = |n: &mut Network, name: &str, l: &[&str]| {
            let i = n.nodes.iter().position(|x| x.name == name).unwrap();
            n.nodes[i].locations = l.iter().map(|s| s.to_string()).collect();
        };
        set(&mut n, "STUB1", &["Cytoplasm", "Nucleus", "Mitochondrion"]);
        set(&mut n, "TMPRSS2", &["Cell membrane", "Secreted"]);
        let text = format_network(&n, None);
        assert!(text.contains("AR is found in: Nucleus; Cytoplasm"), "{text}");
        assert!(text.contains("STUB1") && text.contains("· in Cytoplasm, Nucleus, Mitochondrion\n"), "{text}");
        assert!(text.contains("· in Cell membrane, Secreted (no compartment shared with the query)"), "{text}");
        assert_eq!(n.find("STUB1").unwrap().compartments(), ["Cytoplasm", "Nucleus", "Mitochondrion"]);
        // Stored before locations existed: still reads.
        let old = r#"{"string_id":"x","name":"X","annotation":"","uniprot":null}"#;
        assert!(serde_json::from_str::<Node>(old).unwrap().locations.is_empty());
    }

    #[test]
    fn links_to_the_pages() {
        assert_eq!(link(&[AR], 9606), "https://string-db.org/network/9606.ENSP00000363822?species=9606");
        assert_eq!(
            link(&[AR, "9606.ENSP00000219548"], 9606),
            "https://string-db.org/cgi/network?identifiers=9606.ENSP00000363822%0d9606.ENSP00000219548&species=9606"
        );
    }

    #[test]
    fn bad_requests_fail_before_the_network() {
        assert!(resolve("  ", None).is_err());
        let q = parse_ids(IDS).unwrap().remove(0);
        assert!(partners(&q, 5, 0, NetworkType::Functional).unwrap_err().to_string().contains("required_score"));
        assert!(network(&[AR.into()], 9606, 400, NetworkType::Physical).unwrap_err().to_string().contains("two proteins"));
        assert!(NetworkType::parse("both").is_err());
        assert_eq!(NetworkType::parse(" Physical ").unwrap(), NetworkType::Physical);
    }

    /// Needs the network: `cargo test -p sources -- --ignored string`.
    #[test]
    #[ignore]
    fn queries_string_for_real() {
        let q = resolve("P10275", Some(9606)).unwrap();
        assert_eq!(q.name, "AR");
        let p = partners(&q, 5, 700, NetworkType::Physical).unwrap();
        assert!(!p.is_empty());
        let mut ids = vec![q.id.clone()];
        ids.extend(p.iter().map(|e| e.other(&q.id).to_string()));
        assert!(!network(&ids, q.taxon, 700, NetworkType::Physical).unwrap().is_empty());
    }
}
