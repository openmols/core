//! Print the Rosetta job script for the given settings.
//!
//! cargo run -p jobs --example rosetta_cmd -- local AB_C 1 100 4 10

use jobs::rosetta::{Method, Settings, command};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let method = match a.first().map(String::as_str) {
        Some("refine") => Method::Refine,
        Some("global") => Method::Global,
        _ => Method::Local,
    };
    let n = |i: usize, d: u32| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let settings = Settings {
        method,
        partners: a.get(1).cloned().unwrap_or_else(|| "A_B".into()),
        starts: n(2, 1),
        decoys: n(3, 8),
        cores: n(4, 4),
        analyse_top: n(5, 3),
        seed: 7,
        ..Settings::default()
    };
    println!("{}", command(&settings).expect("settings are valid"));
}
