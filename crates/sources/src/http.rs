//! One place that talks to the network: a client name, timeouts, a size limit,
//! one retry for the failures that are usually momentary, and politeness
//! towards NCBI, which asks for no more than three requests a second.

use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Largest response read.
const MAX_BYTES: u64 = 25 * 1024 * 1024;

/// What a service sees: the project and its address, nothing about the user.
/// Some services (the AlphaFold database) refuse a bare product name.
const CLIENT: &str = concat!("openmols/", env!("CARGO_PKG_VERSION"), " (+https://github.com/openmols/core)");

/// Percent-encode everything outside the unreserved set, for query values and path pieces.
pub fn enc(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for b in text.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

static NCBI_LAST: Mutex<Option<Instant>> = Mutex::new(None);
static STRING_LAST: Mutex<Option<Instant>> = Mutex::new(None);

/// Wait so that requests to one service are at least `gap` apart.
fn pace(last: &Mutex<Option<Instant>>, gap: Duration) {
    let mut last = last.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(at) = *last {
        let since = at.elapsed();
        if since < gap {
            std::thread::sleep(gap - since);
        }
    }
    *last = Some(Instant::now());
}

/// The pause a service asks for between requests, if any: NCBI three a
/// second, STRING one.
fn pacing(url: &str) -> Option<(&'static Mutex<Option<Instant>>, Duration)> {
    match host(url) {
        h if h.ends_with("ncbi.nlm.nih.gov") => Some((&NCBI_LAST, Duration::from_millis(350))),
        h if h.ends_with("string-db.org") => Some((&STRING_LAST, Duration::from_millis(1000))),
        _ => None,
    }
}

/// GET a URL as text. Retries once on a timeout, 429 or 5xx.
pub fn get(url: &str) -> Result<String> {
    if let Some((last, gap)) = pacing(url) {
        pace(last, gap);
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(40)))
        .http_status_as_error(false)
        .user_agent(CLIENT)
        .build()
        .into();
    let mut last = String::new();
    for attempt in 0..2 {
        if attempt > 0 {
            std::thread::sleep(Duration::from_millis(1200));
        }
        match agent.get(url).header("Accept", "application/json, application/xml, text/plain").call() {
            Ok(response) => {
                let status = response.status();
                if status.is_success() {
                    let bytes = response
                        .into_body()
                        .with_config()
                        .limit(MAX_BYTES)
                        .read_to_vec()
                        .with_context(|| format!("reading the response from {}", host(url)))?;
                    return text_of(bytes).with_context(|| format!("{} sent something that is not text", host(url)));
                }
                let body = response.into_body().read_to_string().unwrap_or_default();
                last = format!("{} answered {status}{}", host(url), snippet(&body));
                // A bad request will not get better by asking again.
                if status.as_u16() != 429 && status.as_u16() < 500 {
                    bail!("{last}");
                }
            }
            Err(e) => last = format!("could not reach {}: {e}", host(url)),
        }
    }
    bail!("{last}")
}

/// One response, as `get_page` returns it.
pub struct Fetched {
    pub status: u16,
    /// `Location` of a redirect, as sent (may be relative).
    pub location: Option<String>,
    /// `text/html`, `application/pdf`…, lower-cased, without parameters.
    pub mime: String,
    pub body: Vec<u8>,
}

/// GET one address for a reader: no redirect is followed (the caller decides
/// whether the next site may be visited), any status is returned, and the body
/// stops at `max_bytes`.
pub fn get_page(url: &str, max_bytes: u64) -> Result<Fetched> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(30)))
        .http_status_as_error(false)
        .max_redirects(0)
        .user_agent(CLIENT)
        .build()
        .into();
    let response = agent
        .get(url)
        .header("Accept", "text/html, application/xhtml+xml, text/plain, application/json, */*;q=0.5")
        .call()
        .map_err(|e| anyhow::anyhow!("could not reach {}: {e}", host(url)))?;
    let status = response.status().as_u16();
    let location = response.headers().get("location").and_then(|v| v.to_str().ok()).map(str::to_string);
    let mime = response.body().mime_type().unwrap_or("").to_lowercase();
    let mut body = Vec::new();
    if (200..300).contains(&status) {
        use std::io::Read;
        response
            .into_body()
            .into_reader()
            .take(max_bytes)
            .read_to_end(&mut body)
            .with_context(|| format!("reading the response from {}", host(url)))?;
        if body.starts_with(&[0x1f, 0x8b]) {
            let mut plain = Vec::new();
            flate2::read::GzDecoder::new(body.as_slice()).take(max_bytes).read_to_end(&mut plain)?;
            body = plain;
        }
    }
    Ok(Fetched { status, location, mime, body })
}

/// A response body as text. UniProt sometimes sends gzip without saying so,
/// which the HTTP client then leaves compressed.
fn text_of(bytes: Vec<u8>) -> Result<String> {
    let bytes = if bytes.starts_with(&[0x1f, 0x8b]) {
        use std::io::Read;
        let mut plain = Vec::new();
        flate2::read::GzDecoder::new(bytes.as_slice()).take(MAX_BYTES).read_to_end(&mut plain)?;
        plain
    } else {
        bytes
    };
    Ok(String::from_utf8(bytes)?)
}

/// GET a URL and parse the JSON.
pub fn get_json(url: &str) -> Result<Value> {
    let text = get(url)?;
    serde_json::from_str(&text).with_context(|| format!("{} did not return JSON", host(url)))
}

fn host(url: &str) -> &str {
    url.split("//").nth(1).and_then(|r| r.split('/').next()).unwrap_or(url)
}

fn snippet(body: &str) -> String {
    let line = body.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.is_empty() { String::new() } else { format!(": {}", crate::clip(&line, 160)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_what_a_url_cannot_carry() {
        assert_eq!(enc("abc-1_2.3~"), "abc-1_2.3~");
        assert_eq!(enc("CC(=O)O"), "CC%28%3DO%29O");
        assert_eq!(enc("[C@@H]#N/C"), "%5BC%40%40H%5D%23N%2FC");
        assert_eq!(enc("a b"), "a%20b");
        assert_eq!(enc("é"), "%C3%A9");
    }

    #[test]
    fn plain_and_compressed_bodies_both_read_as_text() {
        use std::io::Write;
        assert_eq!(text_of(b"{\"a\": 1}".to_vec()).unwrap(), "{\"a\": 1}");
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gz.write_all("héllo".as_bytes()).unwrap();
        assert_eq!(text_of(gz.finish().unwrap()).unwrap(), "héllo");
        assert!(text_of(vec![0xff, 0xfe, 0x00]).is_err());
    }

    #[test]
    fn the_client_name_identifies_the_project_only() {
        assert!(CLIENT.starts_with("openmols/") && CLIENT.contains("github.com/openmols/core"));
        assert!(!CLIENT.to_lowercase().contains("pante"));
    }

    #[test]
    fn paces_the_services_that_ask_for_it() {
        assert_eq!(pacing("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi").map(|p| p.1), Some(Duration::from_millis(350)));
        assert_eq!(pacing("https://string-db.org/api/json/network").map(|p| p.1), Some(Duration::from_millis(1000)));
        assert!(pacing("https://rest.uniprot.org/uniprotkb/P10275").is_none());
        // Only the host counts, not a query that mentions a service.
        assert!(pacing("https://rest.uniprot.org/uniprotkb/search?query=string-db.org").is_none());
    }

    #[test]
    fn names_the_host_not_the_query() {
        assert_eq!(host("https://rest.uniprot.org/uniprotkb/search?query=secret"), "rest.uniprot.org");
    }
}
