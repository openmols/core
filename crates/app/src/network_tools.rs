//! The assistant's STRING tools: a protein's interaction partners
//! (`string_network`), one link's evidence (`string_edge`) and the partners'
//! structures (`load_network_proteins`).
//!
//! Each runs in steps: what needs the project (which protein a structure is,
//! the stored network) on the UI thread, requests on a worker thread, and the
//! result kept in the project and shown in the Network tab.

use crate::chat::{blocking, fetch_alphafold_into, fetch_pdb_into};
use crate::network_view::Selection;
use crate::workspace::Workspace;
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use gpui::{AsyncApp, Context, WeakEntity};
use project::Id;
use serde_json::Value;
use sources::string::{self, Network, NetworkType};
use sources::{rcsb, uniprot};

/// Most partners `load_network_proteins` downloads in one call.
pub const MAX_LOAD: usize = 6;
/// Species assumed for a gene name given without one.
const HUMAN: u64 = 9606;

/// Which protein a call names.
#[derive(Debug, PartialEq)]
enum Query {
    Accession(String),
    Gene(String),
    Structure { id: Id, chain: Option<String> },
}

#[derive(Debug, PartialEq)]
struct NetworkRequest {
    query: Query,
    species: Option<u64>,
    limit: usize,
    required_score: u32,
    network_type: NetworkType,
}

fn text<'a>(args: &'a Value, key: &str) -> Result<Option<&'a str>> {
    match &args[key] {
        Value::Null => Ok(None),
        Value::String(s) if s.trim().is_empty() => Ok(None),
        Value::String(s) => Ok(Some(s.trim())),
        other => bail!("{key} must be text, not {other}"),
    }
}

fn whole(args: &Value, key: &str) -> Result<Option<u64>> {
    match &args[key] {
        Value::Null => Ok(None),
        v => Ok(Some(v.as_u64().with_context(|| format!("{key} must be a whole number"))?)),
    }
}

fn network_request(args: &Value) -> Result<NetworkRequest> {
    let accession = text(args, "accession")?;
    let gene = text(args, "gene")?;
    let structure = match &args["structure_id"] {
        Value::Null => None,
        v => Some(v.as_i64().context("structure_id must be a whole number (get_project_overview lists them)")?),
    };
    let chain = text(args, "chain")?.map(str::to_string);
    ensure!(chain.is_none() || structure.is_some(), "chain goes with structure_id");
    let query = match (accession, gene, structure) {
        (Some(a), None, None) => {
            let a = a.to_uppercase();
            ensure!(uniprot::is_accession(&a), "'{a}' is not a UniProt accession (like P10275); for a gene name use gene");
            Query::Accession(a)
        }
        (None, Some(g), None) => Query::Gene(g.to_string()),
        (None, None, Some(id)) => Query::Structure { id, chain },
        (None, None, None) => bail!("name the protein: structure_id (a project structure), accession (UniProt) or gene"),
        _ => bail!("give only one of structure_id, accession and gene"),
    };
    let limit = whole(args, "limit")?.unwrap_or(10) as usize;
    ensure!((1..=50).contains(&limit), "limit must be between 1 and 50, not {limit}");
    let required_score = whole(args, "required_score")?.unwrap_or(400) as u32;
    ensure!(
        (150..=999).contains(&required_score),
        "required_score must be between 150 and 999 (150 low, 400 medium, 700 high, 900 highest), not {required_score}"
    );
    let network_type = text(args, "network_type")?.map(NetworkType::parse).transpose()?.unwrap_or_default();
    Ok(NetworkRequest { query, species: whole(args, "species")?, limit, required_score, network_type })
}

/// The protein a project structure holds, from where it came from.
fn accession_of_source(source: Option<&str>, chain: Option<&str>) -> Result<String> {
    let Some(source) = source else {
        bail!("this structure came from a file, so its protein is not known: pass accession or gene instead");
    };
    if let Some(acc) = source.strip_prefix("alphafold:") {
        return Ok(acc.to_string());
    }
    let Some(pdb) = source.strip_prefix("rcsb:") else {
        bail!("this structure ({source}) is not from the PDB or AlphaFold, so its protein is not known: pass accession or gene instead");
    };
    let chains = rcsb::uniprot_for_chains(pdb)?;
    pick_chain(pdb, &chains, chain)
}

fn pick_chain(pdb: &str, chains: &[rcsb::ChainProtein], chain: Option<&str>) -> Result<String> {
    let chosen: Vec<&rcsb::ChainProtein> = chains.iter().filter(|c| chain.is_none_or(|ch| c.chain == ch)).collect();
    let mut accessions: Vec<&str> = chosen.iter().map(|c| c.accession.as_str()).collect();
    accessions.dedup();
    match (accessions.as_slice(), chain) {
        ([one], _) => Ok(one.to_string()),
        ([], Some(ch)) => bail!("chain {ch} of {pdb} is not mapped to a UniProt protein (it may be a peptide, nucleic acid or ligand)"),
        ([], None) => bail!("{pdb} has no chain mapped to a UniProt protein"),
        (_, _) => bail!(
            "{pdb} holds several proteins; name one with chain: {}",
            chosen.iter().map(|c| format!("{} = {} ({})", c.chain, c.name, c.accession)).collect::<Vec<_>>().join(", ")
        ),
    }
}

/// Everything `string_network` asks of the network. Blocking.
fn fetch_network(identifier: &str, accession: Option<&str>, species: Option<u64>, r: &NetworkRequest) -> Result<(Network, Option<String>)> {
    let mut note = None;
    let taxon = match (species, accession) {
        (Some(s), _) => Some(s),
        (None, Some(acc)) => uniprot::search(&format!("accession:{acc}"), 1, false)?.into_iter().next().and_then(|h| h.taxon),
        (None, None) => {
            note = Some(format!("No species was given, so human ({HUMAN}) was assumed."));
            Some(HUMAN)
        }
    };
    let query = string::resolve(identifier, taxon)?;
    let partners = string::partners(&query, r.limit, r.required_score, r.network_type)?;
    let mut ids = vec![query.id.clone()];
    for e in &partners {
        let other = e.other(&query.id).to_string();
        if !ids.contains(&other) {
            ids.push(other);
        }
    }
    let among = if ids.len() > 1 { string::network(&ids, query.taxon, r.required_score, r.network_type)? } else { Vec::new() };
    let mut net = string::assemble(&query, &partners, among, r.network_type, r.required_score);
    // Descriptions are a nicety: the network stands without them.
    if let Ok(described) = string::describe(&ids[1..], query.taxon) {
        for d in described {
            if let Some(n) = net.nodes.iter_mut().find(|n| n.string_id == d.id) {
                n.annotation = d.annotation;
            }
        }
    }
    net.nodes[0].uniprot = accession.map(str::to_string);
    map_to_uniprot(&mut net);
    add_locations(&mut net);
    Ok((net, note))
}

/// Find each node's reviewed UniProt entry, a few at a time.
fn map_to_uniprot(net: &mut Network) {
    let taxon = net.taxon;
    let todo: Vec<usize> = (0..net.nodes.len()).filter(|&i| net.nodes[i].uniprot.is_none()).take(25).collect();
    for chunk in todo.chunks(6) {
        let found: Vec<(usize, Option<String>)> = std::thread::scope(|s| {
            let handles: Vec<_> = chunk
                .iter()
                .map(|&i| {
                    let (id, name) = (net.nodes[i].string_id.clone(), net.nodes[i].name.clone());
                    (i, s.spawn(move || uniprot::accession_for_string(&id, &name, taxon).ok().flatten()))
                })
                .collect();
            handles.into_iter().map(|(i, h)| (i, h.join().ok().flatten())).collect()
        });
        for (i, acc) in found {
            net.nodes[i].uniprot = acc;
        }
    }
}

/// Each node's subcellular locations, in one UniProt request. Like the
/// descriptions, a nicety: a failure leaves them empty.
fn add_locations(net: &mut Network) {
    let accessions: Vec<String> = net.nodes.iter().filter_map(|n| n.uniprot.clone()).collect();
    for batch in accessions.chunks(25) {
        let Ok(found) = uniprot::locations_of(batch) else { continue };
        for (acc, locations) in found {
            for n in net.nodes.iter_mut().filter(|n| n.uniprot.as_deref() == Some(acc.as_str())) {
                n.locations = locations.clone();
            }
        }
    }
}

fn title(net: &Network) -> String {
    format!("{} · {} · score ≥ {:.3}", net.query_node().name, net.network_type.name(), net.required_score as f64 / 1000.0)
}

fn closed() -> anyhow::Error {
    anyhow!("workspace closed")
}

/// `string_network`.
pub(crate) async fn string_network(workspace: &WeakEntity<Workspace>, args: &Value, cx: &mut AsyncApp) -> Result<String> {
    let request = network_request(args)?;
    // Which protein: a structure's comes from the project, on the UI thread.
    let (source, structure) = match &request.query {
        Query::Structure { id, .. } => {
            let id = *id;
            let source = workspace
                .update(cx, |ws, _| -> Result<Option<String>> {
                    let project = ws.project.as_ref().context("no project is open")?;
                    let s = project.structure(id)?.with_context(|| format!("no structure id={id} in the project (get_project_overview lists them)"))?;
                    Ok(s.source)
                })
                .map_err(|_| closed())??;
            (source, Some(id))
        }
        _ => (None, None),
    };
    let (network, note) = blocking(move || -> Result<_> {
        let (identifier, accession) = match &request.query {
            Query::Accession(a) => (a.clone(), Some(a.clone())),
            Query::Gene(g) => (g.clone(), None),
            Query::Structure { chain, .. } => {
                let acc = accession_of_source(source.as_deref(), chain.as_deref())?;
                (acc.clone(), Some(acc))
            }
        };
        fetch_network(&identifier, accession.as_deref(), request.species, &request)
    })
    .await?;
    workspace
        .update(cx, |ws, cx| -> Result<String> {
            let mut network = network;
            if let Some(id) = structure {
                network.nodes[0].structures.push(id);
            }
            let project = ws.project.as_ref().context("no project is open: ask the user to create one first")?;
            let entry = project.add_network(&title(&network), &serde_json::to_value(&network)?)?;
            let mut text = string::format_network(&network, Some(entry.id));
            if let Some(note) = note {
                text.push_str(&note);
                text.push('\n');
            }
            text.push_str("Shown in the Network tab.\n");
            ws.show_network(entry.id, None, cx);
            Ok(text)
        })
        .map_err(|_| closed())?
}

/// The stored network `network_id` names, or the latest.
fn stored(ws: &Workspace, args: &Value) -> Result<Option<(Id, Network)>> {
    let Some(project) = ws.project.as_ref() else { return Ok(None) };
    let entry = match &args["network_id"] {
        Value::Null => project.latest_network()?,
        v => {
            let id = v.as_i64().context("network_id must be a whole number")?;
            Some(project.network(id)?.with_context(|| format!("no network id={id} in the project"))?)
        }
    };
    entry
        .map(|e| Ok((e.id, serde_json::from_value(e.data).context("the stored network cannot be read")?)))
        .transpose()
}

/// `string_edge`.
pub(crate) async fn string_edge(workspace: &WeakEntity<Workspace>, args: &Value, cx: &mut AsyncApp) -> Result<String> {
    let a = text(args, "a")?.context("a is required: a protein of the network (gene name or UniProt accession)")?.to_string();
    let b = text(args, "b")?.context("b is required: the other protein")?.to_string();
    let species = whole(args, "species")?;
    let found = workspace
        .update(cx, |ws, cx| -> Result<Option<(Option<String>, Option<u64>)>> {
            let Some((id, net)) = stored(ws, args)? else { return Ok(None) };
            let (Some(x), Some(y)) = (net.find(&a), net.find(&b)) else { return Ok(Some((None, Some(net.taxon)))) };
            let Some(index) = net.edges.iter().position(|e| e.joins(&x.string_id, &y.string_id)) else {
                return Ok(Some((
                    Some(format!(
                        "No link between {} and {} in network id={id} (score ≥ {:.3}). Lower required_score with string_network to see weaker evidence.",
                        x.name,
                        y.name,
                        net.required_score as f64 / 1000.0
                    )),
                    None,
                )));
            };
            ws.show_network(id, Some(Selection::Edge(index)), cx);
            Ok(Some((Some(string::format_edge(&net.edges[index], net.taxon)), None)))
        })
        .map_err(|_| closed())??;
    let taxon = match found {
        Some((Some(text), _)) => return Ok(text),
        Some((None, taxon)) => species.or(taxon),
        None => species,
    };
    blocking(move || -> Result<String> {
        let taxon = taxon.unwrap_or(HUMAN);
        let (x, y) = (string::resolve(&a, Some(taxon))?, string::resolve(&b, Some(taxon))?);
        let edges = string::network(&[x.id.clone(), y.id.clone()], taxon, 150, NetworkType::Functional)?;
        Ok(match edges.iter().find(|e| e.joins(&x.id, &y.id)) {
            Some(e) => string::format_edge(e, taxon),
            None => format!("STRING has no link between {} and {} (taxon {taxon}), even at low confidence (0.150).", x.name, y.name),
        })
    })
    .await
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum StructureSource {
    Auto,
    Pdb,
    AlphaFold,
}

/// Which partners to load, once checked.
#[derive(Debug, PartialEq)]
enum Pick {
    Named(Vec<String>),
    Top(usize),
}

fn load_request(args: &Value) -> Result<(Pick, StructureSource)> {
    let source = match text(args, "source")? {
        None | Some("auto") => StructureSource::Auto,
        Some("pdb") => StructureSource::Pdb,
        Some("alphafold") => StructureSource::AlphaFold,
        Some(other) => bail!("source must be auto, pdb or alphafold, not '{other}'"),
    };
    let top = whole(args, "top")?;
    let pick = match (&args["partners"], top) {
        (Value::Null, top) => {
            let n = top.unwrap_or(3) as usize;
            ensure!((1..=MAX_LOAD).contains(&n), "top must be between 1 and {MAX_LOAD}, not {n}");
            Pick::Top(n)
        }
        (Value::Array(list), None) => {
            let names: Vec<String> = list.iter().filter_map(|v| v.as_str()).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
            ensure!(names.len() == list.len(), "partners must be a list of names or accessions, e.g. [\"STUB1\", \"Q9UNE7\"]");
            ensure!(!names.is_empty(), "partners is empty: name at least one, or use top");
            ensure!(names.len() <= MAX_LOAD, "at most {MAX_LOAD} partners at a time, not {}", names.len());
            Pick::Named(names)
        }
        (Value::Array(_), Some(_)) => bail!("give partners or top, not both"),
        _ => bail!("partners must be a list of names or accessions, e.g. [\"STUB1\"]"),
    };
    Ok((pick, source))
}

/// The longest stretch of the protein one chain of a PDB entry holds, from
/// UniProt's `A/B=19-615, C=1-20`.
fn longest_span(chains: &str) -> Option<u64> {
    chains
        .split(',')
        .filter_map(|part| {
            let (from, to) = part.split_once('=')?.1.trim().split_once('-')?;
            let (from, to): (u64, u64) = (from.trim().parse().ok()?, to.trim().parse().ok()?);
            (to >= from).then(|| to - from + 1)
        })
        .max()
}

/// `covers 114 of 2414 residues (5%)`, with a hint when that is a small part.
fn coverage_words(chains: &str, length: u64) -> Option<String> {
    let span = longest_span(chains)?;
    if length == 0 {
        return None;
    }
    let percent = 100.0 * span as f64 / length as f64;
    let mut text = format!("covers {span} of {length} residues ({percent:.0}%)");
    if percent < 50.0 {
        text.push_str(": one domain, not the whole protein (source alphafold gives a full-length model)");
    }
    Some(text)
}

/// A partner to load: its gene name, accession and where to keep it.
struct Wanted {
    name: String,
    accession: Option<String>,
    /// Why it is being added, kept with the structure: a partner downloaded
    /// from a network is meaningless six weeks later without it.
    purpose: String,
}

/// `load_network_proteins`: the partners' structures, downloaded into the project and the scene.
pub(crate) async fn load_network_proteins(workspace: &WeakEntity<Workspace>, args: &Value, cx: &mut AsyncApp) -> Result<String> {
    let (pick, source) = load_request(args)?;
    let (network_id, wanted) = workspace
        .update(cx, |ws, _| -> Result<(Id, Vec<Wanted>)> {
            let (id, net) = stored(ws, args)?.context("the project has no network yet: call string_network first")?;
            let wanted = match &pick {
                Pick::Top(n) => net.partners().into_iter().take(*n).map(|(node, _)| node).collect::<Vec<_>>(),
                Pick::Named(names) => names
                    .iter()
                    .map(|name| net.find(name).with_context(|| format!("'{name}' is not in network id={id}")))
                    .collect::<Result<Vec<_>>>()?,
            };
            let query = net.query_node().name.clone();
            Ok((
                id,
                wanted
                    .into_iter()
                    .map(|n| Wanted {
                        name: n.name.clone(),
                        accession: n.uniprot.clone(),
                        purpose: format!("a STRING interaction partner of {query} (network id={id})"),
                    })
                    .collect(),
            ))
        })
        .map_err(|_| closed())??;
    let mut report = Vec::new();
    for w in wanted {
        let line = match load_one(workspace, &w, source, cx).await {
            Ok((text, structure)) => {
                remember(workspace, network_id, &w.name, structure, cx);
                format!("{}: {text}", w.name)
            }
            Err(e) => format!("{}: skipped, {e:#}", w.name),
        };
        report.push(line);
    }
    workspace.update(cx, |ws, cx| ws.show_network(network_id, None, cx)).ok();
    Ok(format!(
        "Partners of network id={network_id}:\n{}\nThe best-resolved PDB entry is often one domain, and it may hold other proteins: check its chains before docking.",
        report.join("\n")
    ))
}

/// Download (or reuse) one partner's structure. Returns what was done and the structure id.
async fn load_one(workspace: &WeakEntity<Workspace>, w: &Wanted, source: StructureSource, cx: &mut AsyncApp) -> Result<(String, Id)> {
    let acc = w.accession.clone().context("no reviewed UniProt entry was found for it, so no structure is known")?;
    let lookup = acc.clone();
    let entry = blocking(move || uniprot::entry(&lookup)).await?;
    let best = entry.structures.first().cloned();
    let length = entry.hit.length;
    let use_pdb = match (source, &best) {
        (StructureSource::AlphaFold, _) => None,
        (_, Some(pdb)) => Some(pdb.clone()),
        (StructureSource::Pdb, None) => bail!("no experimental structure in the PDB (source alphafold would use the predicted model)"),
        (StructureSource::Auto, None) => None,
    };
    let source_key = match &use_pdb {
        Some(p) => format!("rcsb:{}", p.id.to_uppercase()),
        None => format!("alphafold:{acc}"),
    };
    // Already in the project: put it in the scene instead of downloading again.
    let existing = workspace
        .update(cx, |ws, cx| -> Result<Option<Id>> {
            let Some(project) = ws.project.as_ref() else { return Ok(None) };
            let Some(s) = project.structures()?.into_iter().find(|s| s.source.as_deref() == Some(source_key.as_str())) else {
                return Ok(None);
            };
            let in_scene = ws.viewer.read(cx).entities().iter().any(|e| e.structure_id == Some(s.id));
            if !in_scene {
                ws.add_structure_to_scene(s.id, cx)?;
            }
            Ok(Some(s.id))
        })
        .map_err(|_| closed())??;
    if let Some(id) = existing {
        return Ok((format!("already in the project as structure id={id} ({source_key}); shown in the scene"), id));
    }
    match use_pdb {
        Some(pdb) => {
            let label = format!("{} ({})", w.name, pdb.id);
            let (text, id) = fetch_pdb_into(workspace, &pdb.id, Some(&label), Some(&w.purpose), cx).await?;
            let first = text.lines().next().unwrap_or_default().to_string();
            let coverage = coverage_words(&pdb.chains, length).map(|c| format!("; {c}")).unwrap_or_default();
            Ok((
                format!(
                    "{first}; PDB {} · {} · {} · chains {}{coverage}",
                    pdb.id,
                    pdb.method,
                    pdb.resolution.map_or("no resolution".to_string(), |r| format!("{r:.2} Å")),
                    pdb.chains
                ),
                id,
            ))
        }
        None => {
            let (text, id) = fetch_alphafold_into(workspace, &acc, Some(&w.purpose), cx).await?;
            Ok((text.lines().next().unwrap_or_default().to_string(), id))
        }
    }
}

/// Note in the stored network which structure holds a protein, for the Network tab's marks.
fn remember(workspace: &WeakEntity<Workspace>, network_id: Id, name: &str, structure: Id, cx: &mut AsyncApp) {
    workspace
        .update(cx, |ws, _| -> Result<()> {
            let project = ws.project.as_ref().context("no project")?;
            let entry = project.network(network_id)?.context("network gone")?;
            let mut net: Network = serde_json::from_value(entry.data)?;
            if let Some(node) = net.nodes.iter_mut().find(|n| n.name == name)
                && !node.structures.contains(&structure)
            {
                node.structures.push(structure);
                project.update_network(network_id, &serde_json::to_value(&net)?)?;
            }
            Ok(())
        })
        .ok();
}

impl Workspace {
    /// The Network tab's "Load structure": the same path as the assistant's tool.
    pub(crate) fn load_partner_from_view(&mut self, network_id: Id, name: String, cx: &mut Context<Self>) {
        self.status = Some(format!("Loading the structure of {name}…"));
        cx.notify();
        let args = serde_json::json!({ "network_id": network_id, "partners": [name] });
        cx.spawn(async move |this, cx| {
            let result = load_network_proteins(&this, &args, cx).await;
            this.update(cx, |ws, cx| {
                ws.status = Some(match result {
                    Ok(text) => text.lines().nth(1).unwrap_or("done").to_string(),
                    Err(e) => format!("{e:#}"),
                });
                cx.notify();
            })
            .ok();
        })
        .detach();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_network_request_names_one_protein() {
        let r = network_request(&json!({"accession": "p10275"})).unwrap();
        assert_eq!(r.query, Query::Accession("P10275".into()));
        assert_eq!((r.limit, r.required_score, r.network_type, r.species), (10, 400, NetworkType::Functional, None));
        let r = network_request(&json!({"structure_id": 3, "chain": "B", "network_type": "physical", "limit": 20, "required_score": 700})).unwrap();
        assert_eq!(r.query, Query::Structure { id: 3, chain: Some("B".into()) });
        assert_eq!((r.limit, r.required_score, r.network_type), (20, 700, NetworkType::Physical));
        assert_eq!(network_request(&json!({"gene": "AR", "species": 10090})).unwrap().species, Some(10090));
        for (bad, why) in [
            (json!({}), "name the protein"),
            (json!({"accession": "P10275", "gene": "AR"}), "only one"),
            (json!({"accession": "AR"}), "not a UniProt accession"),
            (json!({"gene": "AR", "chain": "A"}), "chain goes with structure_id"),
            (json!({"gene": "AR", "limit": 0}), "between 1 and 50"),
            (json!({"gene": "AR", "required_score": 50}), "between 150 and 999"),
            (json!({"gene": "AR", "network_type": "genetic"}), "functional or physical"),
            (json!({"structure_id": "two"}), "whole number"),
            (json!({"gene": "AR", "species": "human"}), "species must be a whole number"),
        ] {
            let e = network_request(&bad).unwrap_err().to_string();
            assert!(e.contains(why), "{bad}: {e}");
        }
    }

    #[test]
    fn a_structure_names_its_protein() {
        assert_eq!(accession_of_source(Some("alphafold:P10275"), None).unwrap(), "P10275");
        assert!(accession_of_source(None, None).unwrap_err().to_string().contains("pass accession or gene"));
        assert!(accession_of_source(Some("C:/data/x.pdb"), None).unwrap_err().to_string().contains("pass accession or gene"));
        let chain = |c: &str, a: &str| rcsb::ChainProtein { chain: c.into(), accession: a.into(), name: format!("{a}_HUMAN"), unp_start: None, unp_end: None };
        let complex = [chain("A", "P10275"), chain("B", "Q15596")];
        assert_eq!(pick_chain("1T7R", &complex, Some("B")).unwrap(), "Q15596");
        assert!(pick_chain("1T7R", &complex, None).unwrap_err().to_string().contains("name one with chain: A = P10275_HUMAN"));
        assert!(pick_chain("1T7R", &complex, Some("C")).is_err());
        // A homodimer is one protein whatever the chain.
        assert_eq!(pick_chain("2AM9", &[chain("A", "P10275"), chain("B", "P10275")], None).unwrap(), "P10275");
    }

    #[test]
    fn says_how_much_of_the_protein_an_entry_holds() {
        assert_eq!(longest_span("A=1048-1161"), Some(114));
        assert_eq!(longest_span("A/B=19-615, C=1-20"), Some(597));
        assert_eq!(longest_span("-"), None);
        let small = coverage_words("A=1048-1161", 2414).unwrap();
        assert!(small.starts_with("covers 114 of 2414 residues (5%)") && small.contains("source alphafold"), "{small}");
        assert_eq!(coverage_words("A=1-300", 303).unwrap(), "covers 300 of 303 residues (99%)");
        assert!(coverage_words("A=1-10", 0).is_none());
    }

    #[test]
    fn loading_asks_for_a_few_partners() {
        assert_eq!(load_request(&json!({})).unwrap(), (Pick::Top(3), StructureSource::Auto));
        assert_eq!(
            load_request(&json!({"partners": ["STUB1", "Q9UNE7"], "source": "alphafold"})).unwrap(),
            (Pick::Named(vec!["STUB1".into(), "Q9UNE7".into()]), StructureSource::AlphaFold)
        );
        for (bad, why) in [
            (json!({"top": 0}), "between 1 and 6"),
            (json!({"top": 9}), "between 1 and 6"),
            (json!({"partners": ["A"], "top": 2}), "not both"),
            (json!({"partners": []}), "empty"),
            (json!({"partners": "STUB1"}), "must be a list"),
            (json!({"partners": [1]}), "must be a list"),
            (json!({"partners": ["a", "b", "c", "d", "e", "f", "g"]}), "at most 6"),
            (json!({"source": "rosetta"}), "auto, pdb or alphafold"),
        ] {
            let e = load_request(&bad).unwrap_err().to_string();
            assert!(e.contains(why), "{bad}: {e}");
        }
    }
}
