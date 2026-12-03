//! PubMed through NCBI's E-utilities: `esearch` finds the PMIDs, `efetch`
//! returns the records as XML.

use crate::http::{enc, get, get_json};
use crate::{clip, one_line};
use anyhow::{Context, Result};
use roxmltree::{Document, Node, ParsingOptions};
use serde::Serialize;

const EUTILS: &str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils";

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Article {
    pub pmid: String,
    pub title: String,
    /// `Lastname AB`, in order.
    pub authors: Vec<String>,
    pub journal: String,
    pub year: Option<String>,
    pub doi: Option<String>,
    /// Sections joined, with their labels (`BACKGROUND: …`).
    pub abstract_text: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Search {
    /// Records PubMed has for the query, not just those returned.
    pub total: u64,
    pub articles: Vec<Article>,
}

/// `(total hits, PMIDs)` from an `esearch` JSON response.
pub fn parse_search(json: &str) -> Result<(u64, Vec<String>)> {
    let v: serde_json::Value = serde_json::from_str(json).context("PubMed's search answer is not JSON")?;
    let r = &v["esearchresult"];
    if let Some(error) = r["ERROR"].as_str() {
        anyhow::bail!("PubMed rejected the query: {error}");
    }
    let total = r["count"].as_str().and_then(|c| c.parse().ok()).context("PubMed's answer has no count")?;
    let ids = r["idlist"].as_array().map(|a| a.iter().filter_map(|i| i.as_str().map(str::to_string)).collect()).unwrap_or_default();
    Ok((total, ids))
}

/// All the text inside a node, tags (`<i>`, `<sub>`) removed.
fn text_of(node: Node) -> String {
    one_line(&node.descendants().filter(|n| n.is_text()).filter_map(|n| n.text()).collect::<String>())
}

fn child<'a>(node: Node<'a, 'a>, name: &str) -> Option<Node<'a, 'a>> {
    node.children().find(|c| c.has_tag_name(name))
}

/// The records of an `efetch` XML response.
pub fn parse_articles(xml: &str) -> Result<Vec<Article>> {
    let options = ParsingOptions { allow_dtd: true, ..Default::default() };
    let doc = Document::parse_with_options(xml, options).context("PubMed's record answer is not XML")?;
    let mut out = Vec::new();
    for record in doc.descendants().filter(|n| n.has_tag_name("PubmedArticle")) {
        let Some(citation) = child(record, "MedlineCitation") else { continue };
        let Some(article) = child(citation, "Article") else { continue };
        let pmid = child(citation, "PMID").map(text_of).unwrap_or_default();
        let title = child(article, "ArticleTitle").map(text_of).unwrap_or_default();
        let authors = child(article, "AuthorList")
            .map(|list| {
                list.children()
                    .filter(|a| a.has_tag_name("Author"))
                    .filter_map(|a| match (child(a, "LastName"), child(a, "Initials")) {
                        (Some(last), Some(init)) => Some(format!("{} {}", text_of(last), text_of(init))),
                        (Some(last), None) => Some(text_of(last)),
                        _ => child(a, "CollectiveName").map(text_of),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let journal = child(article, "Journal").and_then(|j| child(j, "Title")).map(text_of).unwrap_or_default();
        let year = child(article, "Journal")
            .and_then(|j| child(j, "JournalIssue"))
            .and_then(|i| child(i, "PubDate"))
            .and_then(|d| {
                child(d, "Year").map(text_of).or_else(|| {
                    // "2019 Jul-Aug" and the like.
                    child(d, "MedlineDate").map(text_of).and_then(|t| t.get(..4).map(str::to_string))
                })
            });
        let doi = record
            .descendants()
            .find(|n| n.has_tag_name("ArticleId") && n.attribute("IdType") == Some("doi"))
            .map(text_of);
        let abstract_text = child(article, "Abstract")
            .map(|a| {
                a.children()
                    .filter(|p| p.has_tag_name("AbstractText"))
                    .map(|p| match p.attribute("Label") {
                        Some(label) => format!("{label}: {}", text_of(p)),
                        None => text_of(p),
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_default();
        out.push(Article { pmid, title, authors, journal, year, doi, abstract_text });
    }
    Ok(out)
}

/// Search PubMed. `recent` sorts by date instead of relevance.
pub fn search(query: &str, max: usize, recent: bool) -> Result<Search> {
    let max = max.clamp(1, 20);
    let sort = if recent { "pub_date" } else { "relevance" };
    let url = format!(
        "{EUTILS}/esearch.fcgi?db=pubmed&retmode=json&sort={sort}&retmax={max}&tool=openmols&term={}",
        enc(query)
    );
    let found = get_json(&url)?.to_string();
    let (total, ids) = parse_search(&found)?;
    if ids.is_empty() {
        return Ok(Search { total, articles: Vec::new() });
    }
    Ok(Search { total, articles: articles(&ids)? })
}

/// Records by PMID, in the order given.
pub fn articles(ids: &[String]) -> Result<Vec<Article>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(bad) = ids.iter().find(|i| i.is_empty() || !i.chars().all(|c| c.is_ascii_digit())) {
        anyhow::bail!("'{bad}' is not a PMID (PMIDs are numbers, like 7929352)");
    }
    let url = format!("{EUTILS}/efetch.fcgi?db=pubmed&retmode=xml&tool=openmols&id={}", ids.join(","));
    let mut found = parse_articles(&get(&url)?)?;
    // efetch does not promise to keep the order of the ids.
    found.sort_by_key(|a| ids.iter().position(|i| *i == a.pmid).unwrap_or(usize::MAX));
    Ok(found)
}

/// The PubMed record of a DOI, if PubMed has the article.
pub fn by_doi(doi: &str) -> Result<Search> {
    search(&format!("\"{}\"[doi]", doi.trim()), 1, false)
}

/// The result as text for the assistant: enough to judge relevance, with the
/// PMID and DOI to cite or follow.
pub fn format(s: &Search, query: &str) -> String {
    if s.articles.is_empty() {
        return format!("PubMed has no records for \"{query}\". Try fewer or more general words, or other synonyms.");
    }
    let mut out = format!("PubMed: {} records for \"{query}\"; showing {}.\n", s.total, s.articles.len());
    for a in &s.articles {
        let authors = match a.authors.len() {
            0 => String::new(),
            1..=3 => a.authors.join(", "),
            _ => format!("{}, … {}", a.authors[..2].join(", "), a.authors.last().map_or("", String::as_str)),
        };
        out.push_str(&format!(
            "\nPMID {} · {} · {}{}{}\n{}\n",
            a.pmid,
            a.year.as_deref().unwrap_or("n.d."),
            a.journal,
            if authors.is_empty() { String::new() } else { format!(" · {authors}") },
            a.doi.as_ref().map(|d| format!(" · doi:{d}")).unwrap_or_default(),
            a.title
        ));
        if !a.abstract_text.is_empty() {
            out.push_str(&clip(&a.abstract_text, 700));
            out.push('\n');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEARCH: &str = include_str!("../tests/fixtures/pubmed_esearch.json");
    const EMPTY: &str = include_str!("../tests/fixtures/pubmed_esearch_empty.json");
    const RECORDS: &str = include_str!("../tests/fixtures/pubmed_efetch.xml");

    #[test]
    fn reads_the_ids_and_the_total() {
        let (total, ids) = parse_search(SEARCH).unwrap();
        assert_eq!(ids, ["17696796", "38351065", "36200462"]);
        assert!(total >= 3, "{total}");
        let (none, ids) = parse_search(EMPTY).unwrap();
        assert_eq!((none, ids.len()), (0, 0));
        assert!(parse_search("<html>").is_err());
        assert!(parse_search(r#"{"esearchresult": {"ERROR": "Invalid query"}}"#).unwrap_err().to_string().contains("Invalid query"));
    }

    #[test]
    fn reads_the_records_of_a_real_response() {
        let articles = parse_articles(RECORDS).unwrap();
        assert_eq!(articles.len(), 3);
        let first = articles.iter().find(|a| a.pmid == "17696796").unwrap();
        assert!(first.title.to_lowercase().contains("darunavir") || first.title.to_lowercase().contains("protease"), "{}", first.title);
        assert_eq!(first.year.as_deref(), Some("2007"));
        assert!(!first.authors.is_empty() && !first.journal.is_empty());
        assert!(articles.iter().all(|a| !a.title.is_empty() && !a.pmid.is_empty()));
        // Abstracts keep their section labels and lose markup.
        let with_abstract = articles.iter().find(|a| !a.abstract_text.is_empty()).unwrap();
        assert!(!with_abstract.abstract_text.contains('<'), "{}", with_abstract.abstract_text);
        assert!(articles.iter().any(|a| a.doi.is_some()));
        assert!(parse_articles("not xml").is_err());
    }

    #[test]
    fn formats_for_reading_and_for_an_empty_answer() {
        let s = Search { total: 99, articles: parse_articles(RECORDS).unwrap() };
        let text = format(&s, "darunavir");
        assert!(text.contains("99 records") && text.contains("PMID 17696796"), "{text}");
        assert!(format(&Search { total: 0, articles: vec![] }, "zzz").contains("no records"));
    }

    /// Needs the network: `cargo test -p sources -- --ignored`.
    #[test]
    #[ignore]
    fn searches_pubmed_for_real() {
        let s = search("HIV-1 protease inhibitor darunavir", 3, false).unwrap();
        assert_eq!(s.articles.len(), 3);
        assert!(s.total > 100);
    }
}
