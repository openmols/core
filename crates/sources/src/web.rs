//! Reading a web page for the assistant: the address is checked, the page is
//! fetched without following redirects to other sites, and HTML becomes plain
//! text with its headings, paragraphs, lists and table rows kept apart.
//!
//! Unlike the database modules, the whole address leaves the machine. The app
//! asks the user before a site is first read; this module only reads.

use crate::http::{Fetched, get_page};
use crate::links::split;
use anyhow::{Result, bail};

/// Largest body read from a page.
const MAX_PAGE_BYTES: u64 = 8 * 1024 * 1024;
/// Redirects followed within one site.
const MAX_HOPS: usize = 5;
/// Text returned per call; `offset` reads on.
pub const CHUNK: usize = 9_000;

/// The site of an address, checked: http(s), a name rather than a bare IP,
/// not this machine or the local network.
pub fn site(url: &str) -> Result<String> {
    let url = url.trim();
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        bail!("only http and https addresses can be read, not '{}'", crate::clip(url, 60));
    }
    let Some((host, _, _)) = split(url) else {
        bail!("'{}' is not a web address", crate::clip(url, 60));
    };
    let authority = url.split("//").nth(1).and_then(|r| r.split(['/', '?', '#']).next()).unwrap_or("");
    if authority.contains('@') {
        bail!("addresses with a user name or password are not read");
    }
    let local = host == "localhost"
        || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
        || host.ends_with(".lan")
        || !host.contains('.');
    let ip = host.starts_with('[') || host.split('.').all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()));
    if local || ip {
        bail!("{host} is on this computer or the local network, or is a bare IP address; only public sites can be read");
    }
    Ok(host)
}

/// Is `host` the approved `site` or one of its subdomains?
pub fn within(host: &str, site: &str) -> bool {
    let (host, site) = (host.to_lowercase(), site.to_lowercase());
    host == site || host.ends_with(&format!(".{site}"))
}

/// What reading an address came to.
pub enum Read {
    Page { url: String, title: Option<String>, text: String, total: usize, offset: usize },
    /// The site sent the reader elsewhere; `to` must be approved and read separately.
    Elsewhere { to: String },
}

/// Resolve a redirect target against the address it came from.
fn absolute(base: &str, location: &str) -> String {
    if location.starts_with("http://") || location.starts_with("https://") {
        return location.to_string();
    }
    let scheme_end = base.find("//").map_or(0, |i| i + 2);
    let origin_end = base[scheme_end..].find('/').map_or(base.len(), |i| scheme_end + i);
    if let Some(rest) = location.strip_prefix("//") {
        return format!("{}{rest}", &base[..scheme_end]);
    }
    if location.starts_with('/') {
        return format!("{}{location}", &base[..origin_end]);
    }
    let dir_end = base.rfind('/').filter(|i| *i >= origin_end).map_or(base.len(), |i| i + 1);
    let dir = if dir_end > origin_end { &base[..dir_end] } else { &format!("{}/", &base[..origin_end]) };
    format!("{dir}{location}")
}

/// Fetch an address and return its text from `offset` characters on.
pub fn read(url: &str, offset: usize) -> Result<Read> {
    let first = site(url)?;
    let mut address = url.trim().to_string();
    for _ in 0..=MAX_HOPS {
        let Fetched { status, location, mime, body } = get_page(&address, MAX_PAGE_BYTES)?;
        if (300..400).contains(&status) {
            let Some(to) = location else { bail!("{first} answered {status} without saying where to go") };
            let to = absolute(&address, &to);
            let next = site(&to)?;
            if !within(&next, &first) && !within(&first, &next) {
                return Ok(Read::Elsewhere { to });
            }
            address = to;
            continue;
        }
        if !(200..300).contains(&status) {
            bail!("{first} answered {status}{}", if status == 403 || status == 401 { ": the page needs a login or refuses automated readers" } else { "" });
        }
        let (title, text) = to_text(&mime, &body, &address)?;
        let total = text.chars().count();
        let text: String = text.chars().skip(offset).take(CHUNK).collect();
        return Ok(Read::Page { url: address, title, text, total, offset });
    }
    bail!("{first} redirected more than {MAX_HOPS} times")
}

/// The readable text of a body, by its type.
fn to_text(mime: &str, body: &[u8], url: &str) -> Result<(Option<String>, String)> {
    let looks_html = body.iter().take(512).copied().collect::<Vec<u8>>().to_ascii_lowercase();
    let looks_html = looks_html.windows(5).any(|w| w == b"<html" || w == b"<!doc");
    let kind = if mime.is_empty() && looks_html { "text/html" } else { mime };
    match kind {
        "text/html" | "application/xhtml+xml" => {
            let html = String::from_utf8_lossy(body);
            let (title, text) = html_to_text(&html);
            let scripts = html.matches("<script").count();
            if text.chars().count() < 300 && scripts > 0 {
                bail!(
                    "{} builds its content with JavaScript, so the page holds almost no text ({} characters). \
                     For a database, open_url or the database's own tools read the same data from its API.",
                    crate::links::split(url).map(|s| s.0).unwrap_or_default(),
                    text.chars().count()
                );
            }
            Ok((title, text))
        }
        k if k.starts_with("text/") || k.ends_with("json") || k.ends_with("xml") => {
            Ok((None, String::from_utf8_lossy(body).into_owned()))
        }
        "application/pdf" => bail!("this is a PDF ({} kB); PDFs are not read. Look for the HTML version of the article, or its PubMed record", body.len() / 1024),
        other => bail!("this is {}, not a page of text", if other.is_empty() { "an unnamed type" } else { other }),
    }
}

/// Elements whose content is never text for a reader.
const SKIP: &[&str] = &["script", "style", "noscript", "svg", "template", "iframe", "canvas", "nav", "footer", "form", "button", "select"];

/// Elements that start a new line.
const BLOCK: &[&str] = &[
    "p", "div", "br", "hr", "section", "article", "main", "aside", "header", "ul", "ol", "dl", "dt", "dd", "table", "thead",
    "tbody", "tr", "pre", "blockquote", "figure", "figcaption", "caption", "address", "details", "summary",
];

/// The title and the text of an HTML page.
pub fn html_to_text(html: &str) -> (Option<String>, String) {
    let lower = html.to_ascii_lowercase();
    let mut out = String::with_capacity(html.len() / 4);
    let mut title = None;
    let mut i = 0;
    let bytes = html.as_bytes();
    while i < bytes.len() {
        if bytes[i] != b'<' {
            let next = html[i..].find('<').map_or(html.len(), |n| i + n);
            out.push_str(&decode_entities(&html[i..next]));
            i = next;
            continue;
        }
        if lower[i..].starts_with("<!--") {
            i = lower[i..].find("-->").map_or(html.len(), |n| i + n + 3);
            continue;
        }
        let Some(close) = tag_end(bytes, i) else {
            break;
        };
        let tag = &lower[i + 1..close];
        let closing = tag.starts_with('/');
        let name: String = tag.trim_start_matches('/').chars().take_while(|c| c.is_ascii_alphanumeric()).collect();
        i = close + 1;
        if !closing && (SKIP.contains(&name.as_str()) || name == "title" || name == "head") && !tag.ends_with('/') {
            let end_tag = format!("</{name}");
            let end = lower[i..].find(&end_tag).map_or(html.len(), |n| i + n);
            if name == "title" && title.is_none() {
                title = Some(squash(&decode_entities(&html[i..end]))).filter(|t| !t.is_empty());
            }
            if name == "head" {
                // The title is inside; read it without the rest of the head.
                if let Some(t) = lower[i..end].find("<title") {
                    let from = i + t;
                    if let Some(c) = tag_end(bytes, from) {
                        let stop = lower[c..end].find("</title").map_or(end, |n| c + n);
                        title = Some(squash(&decode_entities(&html[c + 1..stop]))).filter(|t| !t.is_empty());
                    }
                }
            }
            i = lower[end..].find('>').map_or(html.len(), |n| end + n + 1);
            continue;
        }
        match name.as_str() {
            "li" if !closing => out.push_str("\n- "),
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => out.push_str(if closing { "\n" } else { "\n\n## " }),
            "td" | "th" if !closing => out.push_str(" | "),
            "img" => {
                if let Some(alt) = attribute(&html[..close], "alt").filter(|a| !a.trim().is_empty()) {
                    out.push_str(&format!(" [image: {}] ", alt.trim()));
                }
            }
            n if BLOCK.contains(&n) => out.push('\n'),
            _ => {}
        }
    }
    (title, tidy(&out))
}

/// The `>` that ends the tag starting at `start`, skipping quoted values.
fn tag_end(bytes: &[u8], start: usize) -> Option<usize> {
    let mut quote = None;
    for (j, &b) in bytes.iter().enumerate().skip(start + 1) {
        match (quote, b) {
            (None, b'"' | b'\'') => quote = Some(b),
            (Some(q), b) if b == q => quote = None,
            (None, b'>') => return Some(j),
            _ => {}
        }
    }
    None
}

/// An attribute's value in the tag text that ends at the end of `html`.
fn attribute(html: &str, name: &str) -> Option<String> {
    let start = html.rfind('<')?;
    let tag = &html[start..];
    let at = tag.to_ascii_lowercase().find(&format!("{name}="))? + name.len() + 1;
    let rest = &tag[at..];
    let value = match rest.chars().next()? {
        q @ ('"' | '\'') => rest[1..].split(q).next()?,
        _ => rest.split(|c: char| c.is_whitespace() || c == '>').next()?,
    };
    Some(decode_entities(value))
}

fn squash(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Each line's white space collapsed, empty lines and stray table bars dropped,
/// at most one blank line between blocks.
fn tidy(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut blank = 0;
    for line in text.lines() {
        let line = squash(line);
        let line = line.trim_start_matches("| ").trim();
        if line.is_empty() || line == "|" || line == "-" {
            blank += 1;
            continue;
        }
        if !out.is_empty() {
            out.push_str(if blank > 0 { "\n\n" } else { "\n" });
        }
        out.push_str(line);
        blank = 0;
    }
    out
}

/// Replace character references: named ones in common use and all numeric ones.
pub fn decode_entities(text: &str) -> String {
    if !text.contains('&') {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp..];
        let end = rest[1..].find(|c: char| !(c.is_ascii_alphanumeric() || c == '#')).map(|n| n + 1);
        let name = end.filter(|e| rest[*e..].starts_with(';')).map(|e| &rest[1..e]);
        let decoded = name.and_then(|n| match n {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            "ndash" => Some('–'),
            "mdash" => Some('—'),
            "hellip" => Some('…'),
            "lsquo" => Some('‘'),
            "rsquo" => Some('’'),
            "ldquo" => Some('“'),
            "rdquo" => Some('”'),
            "deg" => Some('°'),
            "times" => Some('×'),
            "plusmn" => Some('±'),
            "micro" => Some('µ'),
            "Aring" | "angst" => Some('Å'),
            "alpha" => Some('α'),
            "beta" => Some('β'),
            "gamma" => Some('γ'),
            "delta" => Some('δ'),
            "Delta" => Some('Δ'),
            "le" => Some('≤'),
            "ge" => Some('≥'),
            "copy" => Some('©'),
            n if n.starts_with("#x") || n.starts_with("#X") => u32::from_str_radix(&n[2..], 16).ok().and_then(char::from_u32),
            n if n.starts_with('#') => n[1..].parse().ok().and_then(char::from_u32),
            _ => None,
        });
        match (decoded, name) {
            (Some(c), Some(n)) => {
                out.push(c);
                rest = &rest[n.len() + 2..];
            }
            _ => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_become_readable_text() {
        let html = r#"<!DOCTYPE html><html><head><title>AR &amp; enzalutamide</title>
            <style>p { color: red }</style><script>var x = "<p>not text</p>";</script></head>
            <body><nav><a href="/">Home</a> | <a href="/about">About</a></nav>
            <h1>Androgen   receptor</h1><p>Binds DHT at 1.5&nbsp;&Aring; &#8212; see <a href="x">Table&nbsp;1</a>.</p>
            <!-- a comment <p>hidden</p> -->
            <ul><li>NTD: disordered</li><li>LBD: 669&ndash;900</li></ul>
            <table><tr><th>Ligand</th><th>K<sub>d</sub></th></tr><tr><td>DHT</td><td>0.3 nM</td></tr></table>
            <img src="a.png" alt="AR domains"><p title="a > b">quoted &gt; kept</p>
            <footer>© 2026 Someone</footer></body></html>"#;
        let (title, text) = html_to_text(html);
        assert_eq!(title.as_deref(), Some("AR & enzalutamide"));
        assert_eq!(
            text,
            "## Androgen receptor\n\nBinds DHT at 1.5 Å — see Table 1.\n\n- NTD: disordered\n- LBD: 669–900\n\nLigand | Kd\n\nDHT | 0.3 nM\n\n[image: AR domains]\nquoted > kept"
        );
        for hidden in ["not text", "color", "Home", "hidden", "2026"] {
            assert!(!text.contains(hidden), "{hidden} leaked into:\n{text}");
        }
    }

    #[test]
    fn entities() {
        assert_eq!(decode_entities("a &lt;b&gt; &#x3B1;&#946; &unknown; & done &amp"), "a <b> αβ &unknown; & done &amp");
    }

    #[test]
    fn only_public_sites_are_read() {
        assert_eq!(site("https://www.nature.com/articles/x").unwrap(), "nature.com");
        assert_eq!(site("http://Example.ORG:8080/a").unwrap(), "example.org");
        for bad in [
            "ftp://example.org/x",
            "file:///C:/Users",
            "https://localhost:8080/",
            "http://127.0.0.1/",
            "http://192.168.1.10/admin",
            "http://[::1]/",
            "http://router/",
            "http://printer.local/",
            "https://user:pw@example.org/",
            "example.org",
        ] {
            assert!(site(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn subdomains_belong_to_their_site() {
        assert!(within("pubs.acs.org", "acs.org"));
        assert!(within("acs.org", "acs.org"));
        assert!(!within("notacs.org", "acs.org"));
        assert!(!within("acs.org.evil.com", "acs.org"));
    }

    #[test]
    fn redirects_resolve_against_the_page() {
        assert_eq!(absolute("https://a.org/x/y", "https://b.org/z"), "https://b.org/z");
        assert_eq!(absolute("https://a.org/x/y", "/z"), "https://a.org/z");
        assert_eq!(absolute("https://a.org/x/y", "//c.org/z"), "https://c.org/z");
        assert_eq!(absolute("https://a.org/x/y", "z"), "https://a.org/x/z");
        assert_eq!(absolute("https://a.org", "z"), "https://a.org/z");
    }

    #[test]
    fn script_shells_and_files_are_explained() {
        let shell = br#"<html><head><title>UniProt</title><script src="app.js"></script></head><body><div id="root"></div></body></html>"#;
        let e = to_text("text/html", shell, "https://www.uniprot.org/uniprotkb/P10275/entry").unwrap_err().to_string();
        assert!(e.contains("JavaScript") && e.contains("open_url"), "{e}");
        assert!(to_text("application/pdf", b"%PDF-1.7", "https://a.org/x.pdf").unwrap_err().to_string().contains("PDF"));
        assert_eq!(to_text("application/json", b"{\"a\":1}", "https://a.org").unwrap().1, "{\"a\":1}");
        assert!(to_text("image/png", b"\x89PNG", "https://a.org").is_err());
    }

    /// Needs the network: `cargo test -p sources -- --ignored`.
    #[test]
    #[ignore]
    fn reads_a_real_page() {
        match read("https://www.rust-lang.org/", 0).unwrap() {
            Read::Page { text, .. } => assert!(text.contains("Rust"), "{text}"),
            Read::Elsewhere { to } => panic!("sent to {to}"),
        }
    }
}
