//! Protein-protein docking with Rosetta (RosettaDock) and interface analysis.
//!
//! The programs run in RosettaCommons' own image, which has them on the path
//! under their plain names. Everything here was checked against that image
//! (release 2025.51): the flags below, the scorefile columns the parser reads,
//! and the fact that the **first partner stays where it is** while the second
//! moves, so poses can be shown attached to the first.
//!
//! * [`Method::Refine`] keeps the placement and polishes the interface.
//! * [`Method::Local`] perturbs the placement (`-dock_pert`) and searches near it.
//! * [`Method::Global`] randomises the second partner first; needs thousands of
//!   decoys.
//!
//! A run may start from several poses (`starts`), which is how FRODOCK's best
//! poses are refined. Decoys are ranked by the interface score `I_sc`: on the
//! barnase-barstar test the lowest total score was a wrong pose 7.9 Å away,
//! while the best `I_sc` was the right one.

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

/// Where the app writes the starting poses: `start_1.pdb`, `start_2.pdb`, …
pub fn start_file(index: u32) -> String {
    format!("start_{index}.pdb")
}

pub const SCORES: &str = "scores.sc";
/// Folder with one InterfaceAnalyzer scorefile per analysed decoy.
pub const INTERFACE_DIR: &str = "ia";
/// Folder with the decoy structures.
pub const DECOY_DIR: &str = "out";

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Method {
    Refine,
    Local,
    Global,
}

impl Method {
    pub fn label(self) -> &'static str {
        match self {
            Method::Refine => "Refine where they are",
            Method::Local => "Search near where they are",
            Method::Global => "Search everywhere",
        }
    }

    fn flags(self, translation: f32, rotation: f32) -> String {
        match self {
            Method::Refine => "-docking_local_refine".into(),
            Method::Local => format!("-dock_pert {translation:.1} {rotation:.1}"),
            Method::Global => "-randomize1 -randomize2 -spin".into(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Settings {
    pub method: Method,
    /// Chains of the two partners, `ABC_DE`.
    pub partners: String,
    /// Starting poses, written by the app as `start_1.pdb`…
    pub starts: u32,
    /// Decoys to make in total, spread over the starts.
    pub decoys: u32,
    /// Processes to run at once.
    pub cores: u32,
    pub seed: u32,
    /// Run InterfaceAnalyzer on this many of the best decoys.
    pub analyse_top: u32,
    /// Local search size: Å and degrees (Rosetta's default is 3 and 8).
    pub translation: f32,
    pub rotation: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            method: Method::Local,
            partners: "A_B".into(),
            starts: 1,
            decoys: 100,
            cores: 4,
            seed: 1,
            analyse_top: 10,
            translation: 3.0,
            rotation: 8.0,
        }
    }
}

/// Decoys one process makes at a time: small enough that progress shows and a
/// cancelled run keeps most of its work.
const MAX_PER_TASK: u32 = 20;

/// `(start, decoys, seed)` per process, about one per core.
pub fn tasks(s: &Settings) -> Vec<(u32, u32, u32)> {
    let starts = s.starts.max(1);
    let per_start = s.decoys.div_ceil(starts).max(1);
    // Spread each start's decoys over its share of the cores, in chunks.
    let share = (s.cores.max(1) / starts).max(1);
    let chunk = per_start.div_ceil(share).clamp(1, MAX_PER_TASK);
    let mut out = Vec::new();
    for start in 1..=starts {
        let mut left = per_start;
        while left > 0 {
            let n = left.min(chunk);
            out.push((start, n, s.seed.wrapping_add(out.len() as u32 + 1)));
            left -= n;
        }
    }
    out
}

/// Partner groups as Rosetta takes them: letters or digits, one `_`.
fn check_partners(partners: &str) -> Result<()> {
    let (a, b) = partners.split_once('_').unwrap_or(("", ""));
    let ok = |g: &str| !g.is_empty() && g.chars().all(|c| c.is_ascii_alphanumeric());
    ensure!(ok(a) && ok(b), "partners must look like ABC_DE (chain letters on both sides of one _)");
    Ok(())
}

/// The shell script run in the job folder.
pub fn command(s: &Settings) -> Result<String> {
    check_partners(&s.partners)?;
    ensure!(s.starts >= 1 && s.starts <= 500, "starts must be between 1 and 500");
    ensure!(s.decoys >= 1 && s.decoys <= 200_000, "decoys must be between 1 and 200000");
    ensure!((1..=512).contains(&s.cores), "cores must be between 1 and 512");
    ensure!(s.translation.is_finite() && s.rotation.is_finite() && s.translation >= 0.0 && s.rotation >= 0.0, "perturbation must be a positive number");
    let p = &s.partners;
    let flags = s.method.flags(s.translation, s.rotation);
    let task_list: String = tasks(s).iter().map(|(start, n, seed)| format!("{start} {n} {seed}\n")).collect();
    let top = s.analyse_top.min(s.decoys * s.starts.max(1));
    let cores = s.cores;

    // Each process writes its own scorefile, so nothing is shared while they run.
    let mut c = String::new();
    c.push_str("fail() { echo \"ERROR: $1\" >&2; exit 1; }\n");
    c.push_str(&format!("mkdir -p prepack {DECOY_DIR} {INTERFACE_DIR} logs\n"));
    // Starting poses are packed once each, in parallel.
    c.push_str(&format!(
        "seq 1 {} | xargs -P {cores} -I{{}} sh -c 'docking_prepack_protocol -s start_{{}}.pdb -partners {p} -ex1 -ex2aro -out:path:all prepack > logs/prepack_{{}}.log 2>&1' || fail 'prepacking'\n",
        s.starts
    ));
    c.push_str("ls prepack/start_1_0001.pdb > /dev/null 2>&1 || fail 'prepacking wrote no structure (see logs/prepack_1.log)'\n");
    c.push_str(&format!(
        "cat > run_task.sh <<'EOS'\nstart=$1; n=$2; seed=$3\n\
         docking_protocol -s prepack/start_${{start}}_0001.pdb -native start_${{start}}.pdb -partners {p} {flags} -ex1 -ex2aro \
         -nstruct $n -run:jran $seed -out:prefix t${{seed}}_ -out:path:all {DECOY_DIR} -out:file:scorefile t${{seed}}.sc > logs/t${{seed}}.log 2>&1\nEOS\n"
    ));
    c.push_str(&format!("xargs -P {cores} -L1 sh run_task.sh <<'EOT'\n{task_list}EOT\n"));
    // One scorefile, best interface first.
    c.push_str(&format!(
        "ls {DECOY_DIR}/t*.sc > /dev/null 2>&1 || fail 'docking made no decoys (see logs/)'\n\
         hdr=$(grep -h -m1 'total_score' {DECOY_DIR}/t*.sc | head -1)\n\
         col=$(echo \"$hdr\" | awk '{{for(i=1;i<=NF;i++) if($i==\"I_sc\") print i}}')\n\
         {{ echo \"$hdr\"; grep -h '^SCORE:' {DECOY_DIR}/t*.sc | grep -v total_score | LC_ALL=C sort -g -k$col,$col; }} > {SCORES}\n"
    ));
    if top > 0 {
        c.push_str(&format!(
            "grep -v total_score {SCORES} | head -n {top} | awk '{{print $NF}}' | \
             xargs -P {cores} -I{{}} sh -c 'InterfaceAnalyzer -s {DECOY_DIR}/{{}}.pdb -interface {p} -pack_separated \
             -out:file:score_only {INTERFACE_DIR}/{{}}.sc -add_regular_scores_to_scorefile false > logs/ia_{{}}.log 2>&1'\n"
        ));
    }
    Ok(c)
}

/// Score a complex as it is placed, without searching: binding energy, buried
/// area and unsatisfied hydrogen bonds. Takes a structure straight from the
/// scene (`-pack_input` repacks it first); about three seconds for a small pair.
pub fn analyze_command(partners: &str) -> Result<String> {
    check_partners(partners)?;
    Ok(format!(
        "mkdir -p {INTERFACE_DIR}\n\
         InterfaceAnalyzer -s start_1.pdb -interface {partners} -pack_input true -pack_separated true \
         -out:file:score_only {INTERFACE_DIR}/placed.sc -add_regular_scores_to_scorefile false > analyze.log 2>&1 \
         || {{ echo 'ERROR: interface analysis failed (see analyze.log)' >&2; exit 1; }}\n"
    ))
}

/// Decoys finished so far in a job folder, for the progress line.
pub fn progress(job_dir: &std::path::Path) -> usize {
    std::fs::read_dir(job_dir.join(DECOY_DIR))
        .map(|d| d.filter_map(Result::ok).filter(|e| e.path().extension().is_some_and(|x| x == "pdb")).count())
        .unwrap_or(0)
}

/// Time left, from how long the finished decoys took. `None` until a few are done,
/// because the first ones say little about the rest.
pub fn remaining_seconds(done: usize, total: usize, elapsed: f64) -> Option<f64> {
    (done >= 3 && done < total && elapsed > 0.0).then(|| elapsed / done as f64 * (total - done) as f64)
}

// ----------------------------------------------------------------- results

/// One docked pose.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Decoy {
    /// Structure file stem in the decoy folder.
    pub name: String,
    pub total_score: f64,
    /// Interface score: the binding-energy-like number to rank by (lower is better).
    pub i_sc: f64,
    /// Distance from the starting pose, Å (needs the start as reference).
    pub rms: Option<f64>,
    pub irms: Option<f64>,
    pub fnat: Option<f64>,
}

/// Read a Rosetta scorefile. Columns are found by name, because the set
/// depends on the method (local and global runs add `cen_rms`).
pub fn parse_scores(text: &str) -> Result<Vec<Decoy>> {
    let mut header: Option<Vec<&str>> = None;
    let mut out = Vec::new();
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("SCORE:") else { continue };
        let fields: Vec<&str> = rest.split_whitespace().collect();
        if fields.contains(&"total_score") {
            header = Some(fields);
            continue;
        }
        let Some(h) = &header else { continue };
        if fields.len() != h.len() {
            continue;
        }
        let value = |name: &str| h.iter().position(|c| *c == name).and_then(|i| fields[i].parse::<f64>().ok());
        let (Some(total_score), Some(i_sc)) = (value("total_score"), value("I_sc")) else { continue };
        out.push(Decoy {
            name: fields[fields.len() - 1].to_string(),
            total_score,
            i_sc,
            rms: value("rms"),
            irms: value("Irms"),
            fnat: value("Fnat"),
        });
    }
    if header.is_none() {
        bail!("this is not a Rosetta scorefile (no total_score column)");
    }
    Ok(out)
}

/// Best interface first.
pub fn rank(decoys: &mut [Decoy]) {
    decoys.sort_by(|a, b| a.i_sc.total_cmp(&b.i_sc));
}

/// What InterfaceAnalyzer reports about one complex.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Interface {
    /// Energy change on separating the partners (more negative binds more).
    pub dg_separated: f64,
    /// Surface area buried by the interface, Å².
    pub dsasa_int: f64,
    /// Buried polar groups at the interface with no hydrogen bond.
    pub unsatisfied_hbonds: f64,
    pub hbonds: f64,
    pub interface_residues: f64,
    pub packstat: f64,
}

pub fn parse_interface(text: &str) -> Result<Interface> {
    let mut header: Option<Vec<&str>> = None;
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("SCORE:") else { continue };
        let fields: Vec<&str> = rest.split_whitespace().collect();
        if fields.contains(&"dG_separated") {
            header = Some(fields);
            continue;
        }
        let Some(h) = &header else { continue };
        let get = |name: &str| -> Result<f64> {
            let i = h.iter().position(|c| *c == name);
            i.and_then(|i| fields.get(i)).and_then(|v| v.parse().ok()).ok_or_else(|| anyhow::anyhow!("InterfaceAnalyzer output has no {name}"))
        };
        return Ok(Interface {
            dg_separated: get("dG_separated")?,
            dsasa_int: get("dSASA_int")?,
            unsatisfied_hbonds: get("delta_unsatHbonds")?,
            hbonds: get("hbonds_int")?,
            interface_residues: get("nres_int")?,
            packstat: get("packstat")?,
        });
    }
    bail!("this is not an InterfaceAnalyzer scorefile")
}

// -------------------------------------------------------- advice and cost

/// How much work to put in.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Effort {
    Quick,
    Standard,
    Thorough,
}

impl Effort {
    pub const ALL: [Effort; 3] = [Effort::Quick, Effort::Standard, Effort::Thorough];

    pub fn label(self) -> &'static str {
        match self {
            Effort::Quick => "Quick",
            Effort::Standard => "Standard",
            Effort::Thorough => "Thorough",
        }
    }

    /// Decoys per start. Global search needs far more than refinement; the
    /// numbers follow Rosetta's own guidance (hundreds to thousands).
    pub fn decoys(self, method: Method) -> u32 {
        let (q, s, t) = match method {
            Method::Refine => (10, 50, 200),
            Method::Local => (50, 500, 2000),
            Method::Global => (200, 2000, 10_000),
        };
        match self {
            Effort::Quick => q,
            Effort::Standard => s,
            Effort::Thorough => t,
        }
    }

    /// Frames of an ensemble used as starting points.
    pub fn frames(self) -> u32 {
        match self {
            Effort::Quick => 4,
            Effort::Standard => 10,
            Effort::Thorough => 20,
        }
    }

    /// Decoys made from each pose a rigid search hands over.
    pub fn refine_per_start(self) -> u32 {
        match self {
            Effort::Quick => 5,
            Effort::Standard => 10,
            Effort::Thorough => 20,
        }
    }

    /// Poses taken from a rigid search to refine.
    pub fn starts(self) -> u32 {
        match self {
            Effort::Quick => 10,
            Effort::Standard => 50,
            Effort::Thorough => 100,
        }
    }
}

/// What the user knows about where the partners meet.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Knowledge {
    /// Already placed, by hand or from an earlier docking.
    Placed,
    /// Around a region they selected.
    Region,
    Unknown,
}

/// The plan the app recommends.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Approach {
    Rosetta(Method),
    /// FRODOCK finds poses everywhere, Rosetta refines the best.
    Hybrid,
    /// FRODOCK alone: fast and rigid, needs no Rosetta licence.
    Frodock,
}

/// Seconds to make one decoy of a complex of `residues`, per process.
///
/// A power law through two real runs on a 24-thread laptop: barnase-barstar
/// (199 residues, about 12 s) and the SARS-CoV-2 RBD with ACE2 (791 residues,
/// about 80 s). A third run checked it: one local decoy of the spike trimer
/// with a 24-chain filament frame (3,924 residues) took 623 s of docking
/// (about 15 min including the 5 min a process spends starting up), against
/// 730 s predicted. The app also times the first decoys of a run and
/// corrects the estimate.
pub fn decoy_seconds(residues: usize) -> f64 {
    12.0 * (residues.max(1) as f64 / 200.0).powf(1.38)
}

/// Resident memory of one process, MB. A line through what was measured:
/// about 570 MB per process with 12 running on 791 residues (6.8 GB in all),
/// and 1.78 GB peak to prepack 3,924 residues.
pub fn process_memory_mb(residues: usize) -> f64 {
    250.0 + 0.4 * residues as f64
}

/// Estimated cost of a run.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Cost {
    /// Wall-clock seconds: ideal, and with the slack real runs show.
    pub seconds: (f64, f64),
    pub memory_mb: u32,
    /// Processes that fit in `memory_limit_mb`, at most the cores asked for.
    pub parallel: u32,
}

pub fn estimate(settings: &Settings, residues: usize, memory_limit_mb: u32) -> Cost {
    let per = process_memory_mb(residues);
    let fits = ((memory_limit_mb as f64 * 0.9) / per).floor().max(1.0) as u32;
    let parallel = settings.cores.min(fits).max(1);
    let decoys = settings.decoys as f64 * settings.starts.max(1) as f64 / settings.starts.max(1) as f64;
    // Prepacking each start costs about as much as a decoy.
    let work = (decoys + settings.starts as f64) * decoy_seconds(residues);
    let ideal = work / parallel as f64;
    Cost { seconds: (ideal, ideal * 1.5), memory_mb: (per * parallel as f64) as u32, parallel }
}

/// Longest wall-clock time a global search may take before the hybrid is
/// recommended instead.
pub const GLOBAL_LIMIT_SECONDS: f64 = 12.0 * 3600.0;

/// Choose how to dock from what is known and how big the partners are.
pub fn recommend(knowledge: Knowledge, residues: usize, cores: u32, memory_limit_mb: u32) -> (Approach, String) {
    match knowledge {
        Knowledge::Placed => (
            Approach::Rosetta(Method::Refine),
            "They are already placed, so Rosetta polishes the interface where it is and scores it.".into(),
        ),
        Knowledge::Region => (
            Approach::Rosetta(Method::Local),
            "You know roughly where they meet, so Rosetta searches near the current placement.".into(),
        ),
        Knowledge::Unknown => {
            let global = Settings {
                method: Method::Global,
                decoys: Effort::Thorough.decoys(Method::Global),
                cores,
                ..Settings::default()
            };
            let cost = estimate(&global, residues, memory_limit_mb);
            if cost.seconds.1 <= GLOBAL_LIMIT_SECONDS {
                (
                    Approach::Rosetta(Method::Global),
                    format!(
                        "{residues} residues is small enough for Rosetta to search everywhere (about {:.1}–{:.1} h for a thorough run).",
                        cost.seconds.0 / 3600.0,
                        cost.seconds.1 / 3600.0
                    ),
                )
            } else {
                (
                    Approach::Hybrid,
                    format!(
                        "{residues} residues is too large for Rosetta to search everywhere (a thorough global run would take about {:.0}–{:.0} h). \
                         FRODOCK searches everywhere quickly, then Rosetta refines its best poses.",
                        cost.seconds.0 / 3600.0,
                        cost.seconds.1 / 3600.0
                    ),
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOCAL: &str = include_str!("../tests/fixtures/rosetta_local.sc");
    const REFINE: &str = include_str!("../tests/fixtures/rosetta_refine.sc");
    const GLOBAL: &str = include_str!("../tests/fixtures/rosetta_global.sc");
    const INTERFACE: &str = include_str!("../tests/fixtures/rosetta_interface.sc");

    #[test]
    fn reads_a_local_run_of_barnase_and_barstar() {
        let mut decoys = parse_scores(LOCAL).unwrap();
        assert_eq!(decoys.len(), 5);
        // The lowest total score is a wrong pose; the best interface score is the native-like one.
        let by_total = decoys.iter().min_by(|a, b| a.total_score.total_cmp(&b.total_score)).unwrap().clone();
        assert!(by_total.rms.unwrap() > 7.0, "lowest total_score is {} Å off", by_total.rms.unwrap());
        rank(&mut decoys);
        let best = &decoys[0];
        assert!((best.i_sc - -40.570).abs() < 1e-3);
        assert!(best.rms.unwrap() < 1.2 && best.irms.unwrap() < 1.1 && best.fnat.unwrap() > 0.8, "{best:?}");
        assert!(best.name.starts_with("start_0001_"), "{}", best.name);
    }

    #[test]
    fn column_sets_differ_by_method_and_are_read_by_name() {
        for (text, n) in [(REFINE, 5), (GLOBAL, 5)] {
            let d = parse_scores(text).unwrap();
            assert_eq!(d.len(), n);
            assert!(d.iter().all(|x| x.rms.is_some() && x.i_sc < 0.0));
        }
        // Refinement from the crystal pose stays on it.
        assert!(parse_scores(REFINE).unwrap().iter().all(|d| d.rms.unwrap() < 0.5));
        assert!(parse_scores("nothing here").is_err());
    }

    #[test]
    fn reads_interface_analyzer() {
        let i = parse_interface(INTERFACE).unwrap();
        assert!((i.dg_separated - -51.377).abs() < 1e-3);
        assert!((i.dsasa_int - 1564.094).abs() < 1e-3);
        assert_eq!((i.unsatisfied_hbonds, i.hbonds, i.interface_residues), (6.0, 13.0, 66.0));
        assert!(parse_interface(LOCAL).is_err());
    }

    #[test]
    fn work_is_split_into_chunks_over_the_cores() {
        let s = Settings { decoys: 100, cores: 4, seed: 10, ..Settings::default() };
        let t = tasks(&s);
        assert_eq!(t.iter().map(|x| x.1).sum::<u32>(), 100);
        assert!(t.len() >= 4 && t.iter().all(|x| x.1 <= MAX_PER_TASK && x.0 == 1));
        // Seeds differ per task so processes never repeat each other.
        let mut seeds: Vec<u32> = t.iter().map(|x| x.2).collect();
        seeds.dedup();
        assert_eq!(seeds.len(), t.len());
        // Several starts share the decoys.
        let many = tasks(&Settings { starts: 5, decoys: 50, cores: 10, ..Settings::default() });
        assert_eq!(many.iter().map(|x| x.1).sum::<u32>(), 50);
        for start in 1..=5 {
            assert_eq!(many.iter().filter(|x| x.0 == start).map(|x| x.1).sum::<u32>(), 10);
        }
    }

    #[test]
    fn commands_use_the_checked_flags_and_refuse_bad_input() {
        let local = command(&Settings { partners: "AB_C".into(), ..Settings::default() }).unwrap();
        assert!(local.contains("docking_prepack_protocol -s start_{}.pdb -partners AB_C -ex1 -ex2aro"));
        assert!(local.contains("-dock_pert 3.0 8.0") && local.contains("-ex1 -ex2aro"));
        assert!(local.contains("InterfaceAnalyzer") && local.contains("-interface AB_C"));
        assert!(command(&Settings { method: Method::Refine, ..Settings::default() }).unwrap().contains("-docking_local_refine"));
        assert!(command(&Settings { method: Method::Global, ..Settings::default() }).unwrap().contains("-randomize1 -randomize2 -spin"));
        for bad in ["", "A", "A_", "_B", "A_B_C", "A;rm -rf /_B", "A B_C", "A_B$(x)"] {
            assert!(command(&Settings { partners: bad.into(), ..Settings::default() }).is_err(), "{bad:?}");
        }
        assert!(command(&Settings { decoys: 0, ..Settings::default() }).is_err());
        assert!(command(&Settings { analyse_top: 0, ..Settings::default() }).unwrap().contains("InterfaceAnalyzer") == false);
    }

    #[test]
    fn cost_follows_size_and_is_limited_by_memory() {
        // The two points the model was fitted on.
        assert!((decoy_seconds(199) - 12.0).abs() < 1.0);
        assert!((decoy_seconds(791) - 80.0).abs() < 12.0, "{}", decoy_seconds(791));
        let s = Settings { decoys: 1000, cores: 24, ..Settings::default() };
        let small = estimate(&s, 200, 15_000);
        let large = estimate(&s, 4000, 15_000);
        assert!(large.seconds.0 > 20.0 * small.seconds.0);
        // Memory, not cores, limits how many large decoys run together.
        assert!(large.parallel < 24 && small.parallel == 24, "{} {}", large.parallel, small.parallel);
        assert!(large.memory_mb <= 15_000);
    }

    #[test]
    fn advice_follows_what_is_known_and_how_big_it_is() {
        let (a, why) = recommend(Knowledge::Placed, 5000, 24, 15_000);
        assert_eq!(a, Approach::Rosetta(Method::Refine));
        assert!(why.contains("already placed"));
        assert_eq!(recommend(Knowledge::Region, 5000, 24, 15_000).0, Approach::Rosetta(Method::Local));
        assert_eq!(recommend(Knowledge::Unknown, 400, 24, 15_000).0, Approach::Rosetta(Method::Global));
        let (big, why) = recommend(Knowledge::Unknown, 3900, 24, 15_000);
        assert_eq!(big, Approach::Hybrid);
        assert!(why.contains("FRODOCK"), "{why}");
        // Fewer cores push the same pair over the limit.
        assert_eq!(recommend(Knowledge::Unknown, 800, 2, 15_000).0, Approach::Hybrid);
    }

    #[test]
    fn time_left_waits_for_a_few_decoys() {
        assert_eq!(remaining_seconds(2, 100, 60.0), None);
        assert_eq!(remaining_seconds(10, 100, 100.0), Some(900.0));
        assert_eq!(remaining_seconds(100, 100, 500.0), None);
        assert_eq!(progress(std::path::Path::new("definitely-not-a-folder-4711")), 0);
    }

    #[test]
    fn scoring_the_current_placement_is_one_short_command() {
        let c = analyze_command("AB_C").unwrap();
        assert!(c.contains("-interface AB_C") && c.contains("-pack_input true") && c.contains("start_1.pdb"));
        assert!(analyze_command("AB").is_err() && analyze_command("A_B;ls").is_err());
    }

    #[test]
    fn effort_scales_with_the_method() {
        for m in [Method::Refine, Method::Local, Method::Global] {
            assert!(Effort::Quick.decoys(m) < Effort::Standard.decoys(m) && Effort::Standard.decoys(m) < Effort::Thorough.decoys(m));
        }
        assert!(Effort::Quick.decoys(Method::Global) > Effort::Quick.decoys(Method::Refine));
    }
}
