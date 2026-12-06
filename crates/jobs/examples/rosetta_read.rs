//! Summarise a finished Rosetta job folder with the same parsers the app uses.
use jobs::rosetta::*;
fn main() {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).expect("job folder"));
    let mut decoys = parse_scores(&std::fs::read_to_string(dir.join(SCORES)).unwrap()).unwrap();
    rank(&mut decoys);
    println!("{} decoys; best 5 by interface score:", decoys.len());
    for d in decoys.iter().take(5) {
        let ia = std::fs::read_to_string(dir.join(INTERFACE_DIR).join(format!("{}.sc", d.name))).ok().and_then(|t| parse_interface(&t).ok());
        println!("  {:<28} I_sc {:7.1}  rms {:5.1}  Irms {:5.1}  Fnat {:.2}  {}", d.name, d.i_sc, d.rms.unwrap_or(f64::NAN), d.irms.unwrap_or(f64::NAN), d.fnat.unwrap_or(f64::NAN),
            ia.map(|i| format!("dG {:.1}  dSASA {:.0}", i.dg_separated, i.dsasa_int)).unwrap_or_default());
    }
}
