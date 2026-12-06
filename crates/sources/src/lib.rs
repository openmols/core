//! Public databases the assistant can search: PubMed (literature), ChEMBL
//! (molecules and measured activities), UniProt (proteins), the AlphaFold
//! database (predicted structures) and STRING (protein associations).
//!
//! Each module has a pure `parse_*` over the service's real response (tested on
//! captured files in `tests/fixtures/`) and a thin blocking wrapper that makes
//! the request. Everything here is blocking; callers run it off the UI thread.
//!
//! Only the text of a query leaves the machine. `links` reads a database link
//! the same way, sending only the identifier in it. `web` is the exception: it
//! reads any public page, so the whole address leaves the machine, and the app
//! asks the user before each new site.

pub mod alphafold;
pub mod chembl;
pub mod http;
pub mod links;
pub mod pubmed;
pub mod rcsb;
pub mod string;
pub mod uniprot;
pub mod web;

/// Shorten text to at most `max` characters, ending with `…` when cut.
pub fn clip(text: &str, max: usize) -> String {
    let text = text.trim();
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

/// Collapse runs of white space, so a wrapped abstract reads as one line.
pub fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipping_and_white_space() {
        assert_eq!(clip("short", 10), "short");
        assert_eq!(clip("0123456789", 5), "0123…");
        assert_eq!(clip("héllo wörld", 6), "héllo…");
        assert_eq!(one_line("a \n  b\t c"), "a b c");
    }
}
