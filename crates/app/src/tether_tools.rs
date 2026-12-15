//! `place_by_tether`: can a partner protein reach a site on a target, on a linker that
//! can actually be made?
//!
//! The question behind an ATTEC, a PROTAC or any bifunctional molecule. The two proteins
//! do not bind each other — the molecule is what holds them together — so docking asks
//! the wrong question. What matters is whether the geometry closes: with the warhead at a
//! site on the target and a linker of a given span, is there anywhere for the partner to
//! go that does not drive it into the target?
//!
//! The search is [`molecule::tether`]; this module takes the question from the scene (the
//! selections, the detected cavities) and puts the answer back into it, as a placement
//! marked [`Source::Tethered`] so it can never be mistaken for an experiment.

use crate::placement::{Placement, Source};
use crate::workspace::Workspace;
use anyhow::{Context as _, Result, ensure};
use glam::Vec3;
use gpui::Context;
use molecule::tether::{self, Params, Site};
use serde_json::Value;

/// Where the linker leaves the target from, and what it must reach on the partner.
struct Question {
    target: usize,
    partner: usize,
    /// Centre of the partner's receiving groove, in world coordinates.
    groove: Vec3,
    groove_atoms: usize,
    sites: Vec<Site>,
    /// Where the sites came from, for the report and the provenance.
    sites_from: String,
}

impl Workspace {
    /// Search for placements of one object that a linker from a site on another could
    /// hold, and report what each site can take.
    pub fn place_by_tether(&mut self, args: &Value, cx: &mut Context<Self>) -> Result<String> {
        let params = read_params(args);
        let question = self.read_question(args, cx)?;
        let (target, partner, mut poses) = {
            let viewer = self.viewer.read(cx);
            let t = &viewer.entities()[question.target];
            let p = &viewer.entities()[question.partner];
            let target_atoms = tether::heavy_atoms(&t.structure, t.transform, t.frame);
            let partner_atoms = tether::heavy_atoms(&p.structure, p.transform, p.frame);
            ensure!(!target_atoms.is_empty(), "{} has no heavy atoms", t.name);
            ensure!(!partner_atoms.is_empty(), "{} has no heavy atoms", p.name);
            let found = tether::envelope(&target_atoms, &partner_atoms, question.groove, &question.sites, &params);
            (t.name.clone(), p.name.clone(), found)
        };

        let mut lines = vec![format!(
            "{partner} reaching {target} on a {:.0}-{:.0} Å linker. Groove: {} atoms selected on {partner}. \
             Sites: {} ({}).",
            params.span.0, params.span.1, question.groove_atoms, question.sites.len(), question.sites_from
        )];
        lines.push("site | fits | clashes | span Å | contacts | shortest linker Å".into());
        // Best first, so the answer is at the top of a long table.
        poses.sort_by(|a, b| order(a).total_cmp(&order(b)));
        for result in &poses {
            let (fits, clashes, span, contacts) = match &result.pose {
                Some(pose) => (
                    if pose.feasible(&params) { "yes" } else { "no" },
                    pose.clashes.to_string(),
                    format!("{:.1}", pose.span),
                    pose.contacts.to_string(),
                ),
                None => ("no", "-".into(), "-".into(), "-".into()),
            };
            lines.push(format!(
                "{} | {fits} | {clashes} | {span} | {contacts} | {}",
                result.site,
                result.min_span.map_or("-".to_string(), |s| format!("{s:.1}"))
            ));
        }

        let best = poses
            .iter()
            .find(|r| r.pose.as_ref().is_some_and(|p| p.feasible(&params)))
            .and_then(|r| r.pose.as_ref().map(|p| (r, p)));
        match best {
            None => lines.push(format!(
                "No site admits {partner} on this linker. A longer linker, another site, or a smaller \
                 partner domain are the ways out — not a different random seed."
            )),
            Some((result, pose)) if args["apply"].as_bool().unwrap_or(true) => {
                let at = pose.transform * self.viewer.read(cx).entities()[question.partner].transform;
                let evidence = format!(
                    "linker {:.0}-{:.0} Å from site {} on {target}, groove of {} atoms",
                    params.span.0, params.span.1, result.site, question.groove_atoms
                );
                let score = format!(
                    "span {:.1} Å, {} clashes, {} contacts, seed {}",
                    pose.span, pose.clashes, pose.contacts, params.seed
                );
                let placement = Placement::new(Source::Tethered, evidence).with_score(score);
                self.viewer.update(cx, |v, cx| {
                    v.set_transform(question.partner, at, cx);
                    v.set_placement(question.partner, placement, cx);
                });
                lines.push(format!(
                    "{partner} placed at site {} (span {:.1} Å, {} clashes). This shows shape does not rule the \
                     geometry out; it is not a predicted complex. Ctrl+Z puts it back.",
                    result.site, pose.span, pose.clashes
                ));
            }
            Some((result, pose)) => lines.push(format!(
                "Best: site {} at span {:.1} Å with {} clashes. Nothing was moved (apply=false).",
                result.site, pose.span, pose.clashes
            )),
        }
        cx.notify();
        Ok(lines.join("\n"))
    }

    /// The two objects, the groove to reach, and the sites to try.
    fn read_question(&self, args: &Value, cx: &Context<Self>) -> Result<Question> {
        let viewer = self.viewer.read(cx);
        let key = |name: &str| args[name].as_str().map(str::to_string);
        let partner = match key("partner") {
            Some(k) => viewer.find_entity(&k).with_context(|| format!("no entity '{k}'"))?,
            None => viewer.active_index().context("the scene is empty")?,
        };
        let target = match key("target") {
            Some(k) => viewer.find_entity(&k).with_context(|| format!("no entity '{k}'"))?,
            None => (0..viewer.entities().len())
                .find(|&i| i != partner && viewer.entities()[i].visible)
                .context("add the target to the scene, or name it with `target`")?,
        };
        ensure!(target != partner, "the target and the partner are the same object");

        let p = &viewer.entities()[partner];
        ensure!(
            !p.selection.is_empty(),
            "select the receiving groove on {} first (the residues the linker's other end binds): \
             its centre is what has to come within reach",
            p.name
        );
        let groove = centroid(&p.selection.iter().map(|&a| world(p, a)).collect::<Vec<_>>());

        let t = &viewer.entities()[target];
        let (sites, sites_from) = match args["sites"].as_str().unwrap_or("selection") {
            "cavities" => {
                let results = self.cavities.as_ref().context("run cavity detection first, or use sites=selection")?;
                let entity = viewer
                    .entities()
                    .iter()
                    .find(|e| e.name == results.cavity_entity)
                    .context("the cavity object is not in the scene")?;
                let mut sites: Vec<Site> = results
                    .cavities
                    .iter()
                    .filter_map(|cavity| {
                        // The cavity grid names each point's residue after its cavity.
                        let points: Vec<Vec3> = entity
                            .structure
                            .residues
                            .iter()
                            .filter(|r| r.name == cavity.id)
                            .flat_map(|r| (r.atoms.start..r.atoms.end).map(|a| world(entity, a as usize)))
                            .collect();
                        (!points.is_empty())
                            .then(|| Site { name: cavity.id.clone(), anchor: centroid(&points) })
                    })
                    .collect();
                sites.truncate(args["max_sites"].as_u64().unwrap_or(12) as usize);
                ensure!(!sites.is_empty(), "no cavity of {} has any grid points in the scene", t.name);
                (sites, format!("cavities of job {}", results.job))
            }
            _ => {
                ensure!(
                    !t.selection.is_empty(),
                    "select the warhead's site on {} first, or pass sites=cavities to try every detected pocket",
                    t.name
                );
                let anchor = centroid(&t.selection.iter().map(|&a| world(t, a)).collect::<Vec<_>>());
                (vec![Site { name: "selection".into(), anchor }], format!("{} atoms selected on {}", t.selection.len(), t.name))
            }
        };
        Ok(Question { target, partner, groove, groove_atoms: p.selection.len(), sites, sites_from })
    }
}

fn world(e: &crate::viewer::ViewerEntity, atom: usize) -> Vec3 {
    let p = e
        .structure
        .frames
        .get(e.frame)
        .map_or(e.structure.atoms[atom].position, |f| f[atom]);
    e.transform.transform_point3(p)
}

fn centroid(points: &[Vec3]) -> Vec3 {
    if points.is_empty() {
        return Vec3::ZERO;
    }
    points.iter().fold(Vec3::ZERO, |s, p| s + *p) / points.len() as f32
}

/// Sort key: feasible sites first, then by the linker they need.
fn order(r: &tether::SiteResult) -> f32 {
    match (&r.pose, r.min_span) {
        (Some(_), Some(span)) => span,
        (Some(pose), None) => 1000.0 + pose.clashes as f32,
        (None, _) => 2000.0,
    }
}

fn read_params(args: &Value) -> Params {
    let f = |key: &str, fallback: f32| args[key].as_f64().map_or(fallback, |v| v as f32);
    let default = Params::default();
    Params {
        span: (f("linker_min", default.span.0), f("linker_max", default.span.1)),
        clash: f("clash", default.clash),
        allowed_clashes: args["allowed_clashes"].as_u64().map_or(default.allowed_clashes, |v| v as usize),
        restarts: args["restarts"].as_u64().map_or(default.restarts, |v| v as usize).clamp(8, 4000),
        seed: args["seed"].as_u64().unwrap_or(default.seed),
        ..default
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_defaults_cover_an_ordinary_linker() {
        let p = read_params(&json!({}));
        assert_eq!(p.span, (10.0, 25.0));
        assert!(p.restarts >= 8);
    }

    #[test]
    fn a_question_can_set_the_span_and_the_seed() {
        let p = read_params(&json!({ "linker_min": 4, "linker_max": 12, "seed": 7, "restarts": 1 }));
        assert_eq!(p.span, (4.0, 12.0));
        assert_eq!(p.seed, 7);
        // Too few restarts to mean anything: clamped, so a stray 1 cannot fake a refusal.
        assert_eq!(p.restarts, 8);
    }

    #[test]
    fn feasible_sites_are_reported_before_refused_ones() {
        let pose = |clashes| tether::Pose {
            transform: glam::Mat4::IDENTITY,
            span: 20.0,
            clashes,
            contacts: 10,
            score: 0.0,
        };
        let mut rows = vec![
            tether::SiteResult { site: "refused".into(), pose: Some(pose(40)), min_span: None },
            tether::SiteResult { site: "long".into(), pose: Some(pose(0)), min_span: Some(22.0) },
            tether::SiteResult { site: "nothing".into(), pose: None, min_span: None },
            tether::SiteResult { site: "short".into(), pose: Some(pose(0)), min_span: Some(11.0) },
        ];
        rows.sort_by(|a, b| order(a).total_cmp(&order(b)));
        let names: Vec<&str> = rows.iter().map(|r| r.site.as_str()).collect();
        assert_eq!(names, ["short", "long", "refused", "nothing"]);
    }
}
