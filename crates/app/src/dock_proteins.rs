//! **Dock proteins…**: one guided dialog for protein-protein docking.
//!
//! It looks at what is in the scene, asks what you know about where the
//! partners meet, recommends a method with the reason, and says what it will
//! cost before anything starts. Rosetta does the refinement and the interface
//! scoring (`jobs::rosetta`); FRODOCK is the fast rigid search that makes very
//! large pairs feasible. The assistant uses the same plan (`DockPlan`).

use crate::jobs_ui::{DockingResults, Finish, PoseRow};
use crate::viewer::Viewer;
use crate::workspace::{Workspace, muted};
use anyhow::{Context as _, Result, bail, ensure};
use futures::channel::oneshot;
use glam::{Mat4, Vec3};
use gpui::{
    AppContext, Context, Entity, IntoElement, ParentElement, Render, SharedString, Styled, WeakEntity, Window, div,
    prelude::*, px, rgb,
};
use gpui_component::{
    Disableable, Sizable, WindowExt as _,
    button::{Button, ButtonVariants},
    checkbox::Checkbox,
    input::{Input, InputState},
};
pub use jobs::rosetta::Approach;
use jobs::rosetta::{self, Effort, Knowledge, Method};
use molecule::AtomKind;
use molecule::complex::{Complex, Part, bring_together, write_complex};
use molecule::geometry::{Site, contacts};
use project::Id;
use render::{Coloring, Component, Representation, Target};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Smallest object offered as a docking partner.
const MIN_RESIDUES: usize = 20;
/// Decoys kept as frames of the result object.
const KEEP_POSES: usize = 25;
/// Distance between regions made to face each other, Å.
const REGION_GAP: f32 = 6.0;
/// Partners closer than this are taken as already in contact, Å.
const TOUCHING: f32 = 4.5;

/// A protein in the scene that can be a partner.
#[derive(Clone, Debug)]
pub struct Candidate {
    pub name: String,
    /// `(chain id, residues)` in file order.
    pub chains: Vec<(String, usize)>,
    pub residues: usize,
    pub frames: usize,
    pub frame: usize,
    /// Atoms selected in the viewer.
    pub selected: usize,
}

pub fn candidates(viewer: &Viewer) -> Vec<Candidate> {
    viewer
        .entities()
        .iter()
        .filter_map(|e| {
            let s = &e.structure;
            let mut chains: Vec<(String, usize)> = Vec::new();
            for r in &s.residues {
                if r.atoms.start >= r.atoms.end || s.kind(r.atoms.start as usize) != AtomKind::Polymer {
                    continue;
                }
                match chains.iter_mut().find(|(c, _)| *c == r.chain) {
                    Some(c) => c.1 += 1,
                    None => chains.push((r.chain.clone(), 1)),
                }
            }
            let residues = chains.iter().map(|c| c.1).sum();
            (residues >= MIN_RESIDUES).then(|| Candidate {
                name: e.name.clone(),
                chains,
                residues,
                frames: s.frame_count(),
                frame: e.frame,
                selected: e.selection.len(),
            })
        })
        .collect()
}

/// What the assistant (or a saved choice) wants the dialog to open with.
#[derive(Clone, Debug, Default)]
pub struct DockRequest {
    pub partner1: Option<String>,
    pub partner2: Option<String>,
    pub chains1: Option<Vec<String>>,
    pub chains2: Option<Vec<String>>,
    pub knowledge: Option<Knowledge>,
    pub effort: Option<Effort>,
    pub approach: Option<Approach>,
}

/// Everything needed to start a docking run.
#[derive(Clone, Debug)]
pub struct DockPlan {
    pub partner1: String,
    pub chains1: Option<Vec<String>>,
    pub partner2: String,
    pub chains2: Option<Vec<String>>,
    pub knowledge: Knowledge,
    pub approach: Approach,
    pub effort: Effort,
    pub cores: u32,
    /// Use frames spread over an ensemble partner, not just the one on screen.
    pub ensemble: bool,
}

/// One row of the poses table as stored in the job record.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PoseJson {
    pub rank: usize,
    pub label: String,
    pub name: String,
}

pub fn approach_label(a: Approach) -> String {
    match a {
        Approach::Rosetta(m) => format!("Rosetta: {}", m.label().to_lowercase()),
        Approach::Hybrid => "FRODOCK search everywhere, then Rosetta refinement".into(),
        Approach::Frodock => "FRODOCK only (fast, rigid, no Rosetta)".into(),
    }
}

/// The Rosetta settings for a plan. In the hybrid the second stage searches
/// near each FRODOCK pose, a few decoys per pose.
pub fn plan_settings(approach: Approach, effort: Effort, starts: u32, cores: u32, partners: &str) -> Option<rosetta::Settings> {
    let (method, starts, decoys) = match approach {
        Approach::Rosetta(m) => (m, starts.max(1), effort.decoys(m).max(starts.max(1))),
        Approach::Hybrid => (Method::Local, effort.starts(), effort.starts() * effort.refine_per_start()),
        Approach::Frodock => return None,
    };
    Some(rosetta::Settings {
        method,
        partners: partners.to_string(),
        starts,
        decoys,
        cores,
        seed: 1,
        ..rosetta::Settings::default()
    })
}

/// `n` frame indices spread evenly over `frames`.
pub fn spread(frames: usize, n: usize) -> Vec<usize> {
    let n = n.clamp(1, frames.max(1));
    (0..n).map(|i| if n == 1 { 0 } else { i * (frames - 1) / (n - 1) }).collect()
}

/// How far apart two partners are, if they are close enough for that to matter.
fn gap(viewer: &Viewer, a: usize, b: usize) -> Option<f32> {
    let sites = |i: usize| -> Vec<Site> {
        let e = &viewer.entities()[i];
        (0..e.structure.atoms.len())
            .filter(|&k| e.structure.kind(k) == AtomKind::Polymer && e.structure.atoms[k].element.symbol() != "H")
            .map(|k| Site {
                pos: e.transform.transform_point3(e.structure.atoms[k].position),
                element: e.structure.atoms[k].element,
                id: k,
            })
            .collect()
    };
    contacts(&sites(a), &sites(b), 8.0).first().map(|c| c.distance)
}

/// How close every pair of candidates is: `(first, second, closest atoms in Å)`.
/// Worked out before the dialog opens, because a dialog built inside a
/// workspace click must not read the workspace.
pub fn pair_gaps(viewer: &Viewer, found: &[Candidate]) -> Vec<(String, String, Option<f32>)> {
    let mut out = Vec::new();
    for (i, a) in found.iter().enumerate().take(6) {
        for b in found.iter().skip(i + 1).take(6) {
            let (Some(x), Some(y)) = (viewer.find_entity(&a.name), viewer.find_entity(&b.name)) else { continue };
            out.push((a.name.clone(), b.name.clone(), gap(viewer, x, y)));
        }
    }
    out
}

// ------------------------------------------------------------------ dialog

pub struct DockProteins {
    workspace: WeakEntity<Workspace>,
    candidates: Vec<Candidate>,
    /// Project structures that are not in the scene: `(id, name)`.
    in_project: Vec<(Id, String)>,
    partner: [Option<usize>; 2],
    chains: [Vec<bool>; 2],
    ensemble: bool,
    knowledge: Knowledge,
    knowledge_set: bool,
    effort: Effort,
    approach: Option<Approach>,
    cores: Entity<InputState>,
    docker: Option<(u32, u32)>,
    /// Nearest atoms of the two partners, Å, if within 8 Å.
    contact: Option<f32>,
    gaps: Vec<(String, String, Option<f32>)>,
    accepted: bool,
    accept_box: bool,
    image_ready: bool,
    error: Option<String>,
    show_command: bool,
}

/// What the dialog works out from its state each time it draws.
struct Derived {
    residues: usize,
    recommended: (Approach, String),
    approach: Approach,
    settings: Option<rosetta::Settings>,
    cost: Option<rosetta::Cost>,
    warnings: Vec<String>,
    ready: bool,
}

impl DockProteins {
    #[allow(clippy::too_many_arguments)]
    fn new(
        workspace: WeakEntity<Workspace>,
        candidates: Vec<Candidate>,
        in_project: Vec<(Id, String)>,
        gaps: Vec<(String, String, Option<f32>)>,
        request: DockRequest,
        effort: Effort,
        docker: Option<(u32, u32)>,
        accepted: bool,
        image_ready: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let by_name = |n: &Option<String>| n.as_ref().and_then(|n| candidates.iter().position(|c| &c.name == n));
        let mut order: Vec<usize> = (0..candidates.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(candidates[i].residues));
        let first = by_name(&request.partner1).or_else(|| order.first().copied());
        let second = by_name(&request.partner2)
            .filter(|s| Some(*s) != first)
            .or_else(|| order.iter().copied().find(|&i| Some(i) != first));
        let cores_default = docker.map(|(cpus, _)| cpus.saturating_sub(2).max(1)).unwrap_or(4);
        let cores = cx.new(|cx| InputState::new(window, cx).default_value(cores_default.to_string()).placeholder("cores"));
        let mut this = Self {
            workspace,
            candidates,
            in_project,
            partner: [first, second],
            chains: [Vec::new(), Vec::new()],
            ensemble: false,
            knowledge: request.knowledge.unwrap_or(Knowledge::Unknown),
            knowledge_set: request.knowledge.is_some(),
            effort: request.effort.unwrap_or(effort),
            approach: request.approach,
            cores,
            docker,
            contact: None,
            gaps,
            accepted,
            accept_box: false,
            image_ready,
            error: None,
            show_command: false,
        };
        this.reset_chains(0);
        this.reset_chains(1);
        for (slot, wanted) in [(0, &request.chains1), (1, &request.chains2)] {
            if let (Some(i), Some(wanted)) = (this.partner[slot], wanted) {
                this.chains[slot] = this.candidates[i].chains.iter().map(|c| wanted.contains(&c.0)).collect();
            }
        }
        this.refresh_contact();
        this
    }

    fn reset_chains(&mut self, slot: usize) {
        self.chains[slot] = match self.partner[slot] {
            Some(i) => vec![true; self.candidates[i].chains.len()],
            None => Vec::new(),
        };
    }

    /// Measure how close the partners are now and, unless the user chose,
    /// pick what they probably mean.
    fn refresh_contact(&mut self) {
        self.contact = None;
        let (Some(a), Some(b)) = (self.partner[0], self.partner[1]) else { return };
        let (a, b) = (&self.candidates[a].name, &self.candidates[b].name);
        self.contact = self
            .gaps
            .iter()
            .find(|(x, y, _)| (x == a && y == b) || (x == b && y == a))
            .and_then(|g| g.2);
        if !self.knowledge_set {
            let regions = self.partner.iter().flatten().any(|&i| self.candidates[i].selected > 0);
            self.knowledge = match self.contact {
                Some(d) if d <= TOUCHING => Knowledge::Placed,
                _ if regions => Knowledge::Region,
                _ => Knowledge::Unknown,
            };
        }
    }

    fn chosen(&self, slot: usize) -> Option<Vec<String>> {
        let i = self.partner[slot]?;
        let c = &self.candidates[i];
        let picked: Vec<String> =
            c.chains.iter().zip(&self.chains[slot]).filter(|(_, on)| **on).map(|(ch, _)| ch.0.clone()).collect();
        Some(picked)
    }

    fn residues(&self) -> usize {
        (0..2)
            .filter_map(|slot| {
                let c = &self.candidates[self.partner[slot]?];
                Some(c.chains.iter().zip(&self.chains[slot]).filter(|(_, on)| **on).map(|(ch, _)| ch.1).sum::<usize>())
            })
            .sum()
    }

    fn cores_value(&self, cx: &Context<Self>) -> Result<u32, String> {
        match self.cores.read(cx).value().trim().parse::<u32>() {
            Ok(n) if (1..=512).contains(&n) => Ok(n),
            _ => Err("Cores must be a whole number from 1 to 512".into()),
        }
    }

    fn derive(&self, cx: &Context<Self>) -> Derived {
        let residues = self.residues();
        let cores = self.cores_value(cx).unwrap_or(4);
        let memory = self.docker.map(|d| d.1).unwrap_or(8192);
        // What a placed pair means depends on whether they actually touch.
        let knowledge = match (self.knowledge, self.contact) {
            (Knowledge::Placed, Some(d)) if d > TOUCHING => Knowledge::Region,
            (k, _) => k,
        };
        let mut recommended = rosetta::recommend(knowledge, residues, cores, memory);
        if self.knowledge == Knowledge::Placed && !matches!(self.contact, Some(d) if d <= TOUCHING) {
            recommended.1 = "They are not touching, so Rosetta searches near where they are instead of only polishing.".into();
        }
        let approach = self.approach.unwrap_or(recommended.0);
        let n1 = self.chosen(0).map_or(0, |c| c.len());
        let n2 = self.chosen(1).map_or(0, |c| c.len());
        let partners = format!("{}_{}", letters(0, n1), letters(n1, n2));
        let frames = self.ensemble_frames();
        let starts = if self.ensemble { frames.len() as u32 } else { 1 };
        let settings = plan_settings(approach, self.effort, starts, cores, &partners);
        let cost = settings.as_ref().map(|s| rosetta::estimate(s, residues, memory));
        let mut warnings = Vec::new();
        if let (Some(c), Some(s)) = (&cost, &settings) {
            if c.parallel < s.cores {
                warnings.push(format!(
                    "Only {} of the {} cores can run at once: each Rosetta process needs about {:.1} GB and Docker has {:.1} GB. \
                     Raising Docker's memory (Docker Desktop → Settings → Resources) would speed this up.",
                    c.parallel,
                    s.cores,
                    rosetta::process_memory_mb(residues) / 1024.0,
                    memory as f64 / 1024.0
                ));
            }
            if c.seconds.1 > 24.0 * 3600.0 {
                warnings.push("This would take more than a day. Choose a lighter effort, fewer chains, or the FRODOCK-then-Rosetta plan.".into());
            }
        }
        if approach == Approach::Rosetta(Method::Global) && residues > 1500 {
            warnings.push("Rosetta's search from scratch is not realistic for a pair this large; the hybrid plan is meant for it.".into());
        }
        let ready = self.partner[0].is_some()
            && self.partner[1].is_some()
            && n1 > 0
            && n2 > 0
            && (self.accepted || self.accept_box || matches!(approach, Approach::Frodock));
        Derived { residues, recommended, approach, settings, cost, warnings, ready }
    }

    fn ensemble_frames(&self) -> Vec<usize> {
        let frames = (0..2)
            .rev()
            .filter_map(|s| self.partner[s].map(|i| self.candidates[i].frames))
            .find(|&f| f > 1);
        match (self.ensemble, frames) {
            (true, Some(f)) => spread(f, self.effort.frames() as usize),
            _ => vec![0],
        }
    }

    fn plan(&self, cx: &Context<Self>) -> Result<DockPlan, String> {
        let (Some(a), Some(b)) = (self.partner[0], self.partner[1]) else {
            return Err("Choose both partners (add two proteins to the scene first)".into());
        };
        let (c1, c2) = (self.chosen(0).unwrap_or_default(), self.chosen(1).unwrap_or_default());
        if c1.is_empty() || c2.is_empty() {
            return Err("Each partner needs at least one chain".into());
        }
        let d = self.derive(cx);
        let all = |slot: usize, picked: &[String]| (picked.len() != self.candidates[self.partner[slot].unwrap_or(0)].chains.len()).then(|| picked.to_vec());
        Ok(DockPlan {
            partner1: self.candidates[a].name.clone(),
            chains1: all(0, &c1),
            partner2: self.candidates[b].name.clone(),
            chains2: all(1, &c2),
            knowledge: self.knowledge,
            approach: d.approach,
            effort: self.effort,
            cores: self.cores_value(cx)?,
            ensemble: self.ensemble,
        })
    }

    fn start(&mut self, analyse_only: bool, window: &mut Window, cx: &mut Context<Self>) {
        let outcome = self.plan(cx).and_then(|plan| {
            let needs = analyse_only || matches!(plan.approach, Approach::Rosetta(_) | Approach::Hybrid);
            if needs && !self.accepted && !self.accept_box {
                return Err("Accept the Rosetta licence below first".to_string());
            }
            let accepted_now = needs && !self.accepted;
            let effort = self.effort;
            self.workspace
                .update(cx, |ws, cx| {
                    if accepted_now {
                        ws.accept_licence("rosetta");
                    }
                    ws.config.job_defaults.dock_effort = effort;
                    ws.config.save();
                    if analyse_only {
                        ws.begin_analysis(plan, cx);
                    } else {
                        ws.begin_docking(plan, cx);
                    }
                })
                .map_err(|_| "the window is closing".to_string())
        });
        match outcome {
            Ok(()) => window.close_dialog(cx),
            Err(e) => {
                self.error = Some(e);
                cx.notify();
            }
        }
    }
}

/// `label` on the left, `chips` wrapping in the column beside it.
fn labelled(label: String, indent: bool, chips: Vec<gpui::AnyElement>) -> gpui::Div {
    div()
        .flex()
        .gap_1()
        .items_start()
        .child(div().w(px(170.0)).flex_none().when(indent, |d| d.pl_4()).text_xs().text_color(muted()).child(label))
        .child(div().flex().flex_wrap().gap_1().flex_1().min_w_0().children(chips))
}

/// `count` chain letters starting at the `from`-th one: `ABC`, `DE`.
fn letters(from: usize, count: usize) -> String {
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789".chars().skip(from).take(count).collect()
}

pub fn hours(seconds: f64) -> String {
    if seconds < 90.0 {
        format!("{:.0} s", seconds.max(1.0))
    } else if seconds < 5400.0 {
        format!("{:.0} min", seconds / 60.0)
    } else {
        format!("{:.1} h", seconds / 3600.0)
    }
}

impl Render for DockProteins {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let d = self.derive(cx);
        let heading = |text: &'static str| div().pt_2().text_sm().font_weight(gpui::FontWeight::SEMIBOLD).child(text);
        let note = |text: String| div().text_xs().text_color(muted()).child(text);
        let chip = |id: SharedString, label: String, tip: &'static str, on: bool| {
            let b = Button::new(id).label(label).xsmall().tooltip(tip);
            if on { b.primary() } else { b }
        };
        let mut body = div().flex().flex_col().gap_2();

        // ---- partners
        body = body.child(heading("1 · Partners"));
        if self.candidates.len() < 2 {
            body = body.child(
                div().text_xs().text_color(rgb(0xd8a657)).child(
                    "Docking needs two proteins in the scene. Add them with “+ Add molecule…” or from the project list below.",
                ),
            );
        }
        for slot in 0..2 {
            let title = if slot == 0 { "First (stays where it is)" } else { "Second (is moved)" };
            let mut row: Vec<gpui::AnyElement> = Vec::new();
            for (i, c) in self.candidates.iter().enumerate() {
                let label = format!("{} · {} residues", c.name, c.residues);
                row.push(chip(
                    SharedString::from(format!("dock-partner-{slot}-{i}")),
                    label,
                    "Use this protein",
                    self.partner[slot] == Some(i),
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    let other = 1 - slot;
                    this.partner[slot] = Some(i);
                    // The same protein cannot be both partners.
                    if this.partner[other] == Some(i) {
                        this.partner[other] = None;
                        this.reset_chains(other);
                    }
                    this.reset_chains(slot);
                    this.refresh_contact();
                    cx.notify();
                }))
                .into_any_element());
            }
            body = body.child(labelled(title.to_string(), false, row));
            if let Some(i) = self.partner[slot] {
                let c = &self.candidates[i];
                if c.chains.len() > 1 {
                    let mut chains: Vec<gpui::AnyElement> = Vec::new();
                    for (k, (name, n)) in c.chains.iter().enumerate().take(64) {
                        let label = format!("{} ({n})", if name.is_empty() { "–" } else { name });
                        chains.push(
                            chip(
                                SharedString::from(format!("dock-chain-{slot}-{k}")),
                                label,
                                "Include this chain in the docking",
                                self.chains[slot].get(k).copied().unwrap_or(true),
                            )
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(on) = this.chains[slot].get_mut(k) {
                                    *on = !*on;
                                }
                                cx.notify();
                            }))
                            .into_any_element(),
                        );
                    }
                    body = body.child(labelled("Chains".into(), true, chains));
                }
                if c.frames > 1 && slot == 1 || (c.frames > 1 && self.partner[1].map(|j| self.candidates[j].frames).unwrap_or(1) <= 1) {
                    let on = self.ensemble;
                    body = body.child(
                        div().flex().items_center().gap_1().pl_4().child(
                            chip(
                                SharedString::from("dock-ensemble"),
                                if on {
                                    format!("{} frames spread over the ensemble", self.effort.frames().min(c.frames as u32))
                                } else {
                                    format!("Frame {} of {} only", c.frame + 1, c.frames)
                                },
                                "An ensemble partner: dock several of its conformations and pool the results",
                                on,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.ensemble = !this.ensemble;
                                cx.notify();
                            })),
                        ),
                    );
                }
            }
        }
        if !self.in_project.is_empty() {
            let mut row: Vec<gpui::AnyElement> = Vec::new();
            for (k, (id, name)) in self.in_project.iter().enumerate().take(8) {
                let id = *id;
                row.push(
                    Button::new(SharedString::from(format!("dock-add-{k}")))
                        .label(format!("+ {name}"))
                        .xsmall()
                        .ghost()
                        .tooltip("Add this structure to the scene")
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.workspace.update(cx, |ws, cx| ws.load_structure_async(id, false, cx)).ok();
                            this.error = Some("Added. Close and reopen this dialog to choose it.".into());
                            cx.notify();
                        }))
                        .into_any_element(),
                );
            }
            body = body.child(labelled("Also in this project".into(), false, row));
        }
        if let Some(contact) = self.contact.filter(|_| self.partner[0].is_some() && self.partner[1].is_some()) {
            body = body.child(note(if contact <= TOUCHING {
                format!("They are touching now (closest atoms {contact:.1} Å apart).")
            } else {
                format!("They are close but not touching (closest atoms {contact:.1} Å).")
            }));
        } else if self.partner[0].is_some() && self.partner[1].is_some() {
            body = body.child(note("They are not near each other in the scene.".into()));
        }

        // ---- knowledge
        body = body.child(heading("2 · What do you know about where they meet?"));
        let mut know = div().flex().flex_wrap().gap_1();
        let regions: Vec<String> = self
            .partner
            .iter()
            .flatten()
            .filter(|&&i| self.candidates[i].selected > 0)
            .map(|&i| format!("{} ({} atoms)", self.candidates[i].name, self.candidates[i].selected))
            .collect();
        for (k, label, tip) in [
            (Knowledge::Placed, "They are already placed", "Refine the interface where they sit now (a hand placement or an earlier pose)"),
            (Knowledge::Region, "Around a region I selected", "Face the selected regions together, then search near that"),
            (Knowledge::Unknown, "I don't know", "Search everywhere"),
        ] {
            know = know.child(
                chip(SharedString::from(format!("dock-know-{label}")), label.into(), tip, self.knowledge == k).on_click(
                    cx.listener(move |this, _, _, cx| {
                        this.knowledge = k;
                        this.knowledge_set = true;
                        cx.notify();
                    }),
                ),
            );
        }
        body = body.child(know);
        if self.knowledge == Knowledge::Region {
            body = body.child(if regions.is_empty() {
                div().text_xs().text_color(rgb(0xd8a657)).child(
                    "Select the region in the 3D view first (click a residue; Measure → select), then reopen this dialog. Without a selection the centre of each protein is used.",
                )
            } else {
                note(format!("Selected: {}.", regions.join(" and ")))
            });
        }

        // ---- recommendation
        body = body.child(heading("3 · Plan"));
        let mut plan_card = div()
            .flex()
            .flex_col()
            .gap_1()
            .p_2()
            .rounded_md()
            .bg(rgb(0x1c2230))
            .border_1()
            .border_color(rgb(0x2f3b57))
            .child(div().text_sm().font_weight(gpui::FontWeight::SEMIBOLD).child(approach_label(d.approach)))
            .child(note(if self.approach.is_some() && self.approach != Some(d.recommended.0) {
                "You chose this instead of the recommendation.".to_string()
            } else {
                d.recommended.1.clone()
            }));
        let mut efforts = div().flex().gap_1().items_center().child(div().text_xs().text_color(muted()).child("Effort"));
        for e in Effort::ALL {
            let n = match d.approach {
                Approach::Rosetta(m) => e.decoys(m),
                Approach::Hybrid => e.starts() * e.refine_per_start(),
                Approach::Frodock => 0,
            };
            let label = if n > 0 { format!("{} · {n} decoys", e.label()) } else { e.label().to_string() };
            efforts = efforts.child(
                chip(SharedString::from(format!("dock-effort-{}", e.label())), label, "How much to compute", self.effort == e)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.effort = e;
                        cx.notify();
                    })),
            );
        }
        plan_card = plan_card.child(efforts);
        plan_card = plan_card.child(
            div().flex().gap_2().items_center().child(div().text_xs().text_color(muted()).child("Cores")).child(
                div().w(px(70.0)).child(Input::new(&self.cores).small()),
            ),
        );
        match (&d.cost, &d.settings) {
            (Some(c), Some(s)) => {
                let mut line = format!(
                    "Estimated {}–{} on {} parallel process{} (about {:.1} GB). {} residues in total.",
                    hours(c.seconds.0),
                    hours(c.seconds.1),
                    c.parallel,
                    if c.parallel == 1 { "" } else { "es" },
                    c.memory_mb as f64 / 1024.0,
                    d.residues
                );
                if d.approach == Approach::Hybrid {
                    line.push_str(" That is the Rosetta stage; the FRODOCK search before it is not estimated (large pairs take hours).");
                }
                plan_card = plan_card.child(note(line));
                if matches!(d.approach, Approach::Rosetta(Method::Global)) || s.decoys >= 1000 {
                    plan_card = plan_card.child(note(
                        "More decoys give a more trustworthy ranking: Rosetta docking is judged on hundreds to thousands of decoys, and a few found the right pose in the test runs only sometimes.".into(),
                    ));
                }
            }
            _ => {
                plan_card = plan_card.child(note(
                    "FRODOCK is a rigid fast search: it ranks shapes, not binding energies. Rosetta can refine and score its poses afterwards.".into(),
                ));
            }
        }
        for w in &d.warnings {
            plan_card = plan_card.child(div().text_xs().text_color(rgb(0xd8a657)).child(w.clone()));
        }
        // Alternatives.
        let mut alts = div().flex().flex_wrap().gap_1().items_center().child(div().text_xs().text_color(muted()).child("Use instead"));
        for a in [
            Approach::Rosetta(Method::Refine),
            Approach::Rosetta(Method::Local),
            Approach::Rosetta(Method::Global),
            Approach::Hybrid,
            Approach::Frodock,
        ] {
            alts = alts.child(
                chip(
                    SharedString::from(format!("dock-approach-{a:?}")),
                    match a {
                        Approach::Rosetta(m) => m.label().to_string(),
                        Approach::Hybrid => "FRODOCK + Rosetta".into(),
                        Approach::Frodock => "FRODOCK only".into(),
                    },
                    "Override the recommendation",
                    d.approach == a,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.approach = Some(a);
                    cx.notify();
                })),
            );
        }
        plan_card = plan_card.child(alts);
        body = body.child(plan_card);

        // ---- what will happen
        let mut will = Vec::new();
        if !self.image_ready && !matches!(d.approach, Approach::Frodock) {
            will.push(format!("Downloads the Rosetta image the first time (about {:.1} GB).", jobs::ROSETTA.download_mb.unwrap_or(0) as f64 / 1000.0));
        }
        if matches!(d.approach, Approach::Rosetta(_) | Approach::Hybrid) {
            will.push("Results appear as one object attached to the first partner, ranked by Rosetta's interface score. A score ranks poses; it does not show that the complex forms.".into());
        }
        if !will.is_empty() {
            body = body.child(div().flex().flex_col().gap_1().children(will.into_iter().map(note)));
        }

        // ---- licence
        if !self.accepted && matches!(d.approach, Approach::Rosetta(_) | Approach::Hybrid) {
            let l = jobs::ROSETTA.licence;
            body = body.child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .p_2()
                    .rounded_md()
                    .border_1()
                    .border_color(rgb(0x5a4a2a))
                    .child(div().text_sm().font_weight(gpui::FontWeight::SEMIBOLD).child(l.map_or("Licence", |l| l.name)))
                    .child(note(l.map_or(String::new(), |l| l.summary.to_string())))
                    .child(note(format!("Terms: {}. The image comes from RosettaCommons; openmols does not redistribute it.", l.map_or("", |l| l.url))))
                    .child(
                        Checkbox::new("dock-licence")
                            .label("I have read the terms and my use is covered by them")
                            .checked(self.accept_box)
                            .on_click(cx.listener(|this, checked: &bool, _, cx| {
                                this.accept_box = *checked;
                                cx.notify();
                            })),
                    ),
            );
        }

        if self.show_command {
            if let Some(s) = &d.settings {
                let text = rosetta::command(s).unwrap_or_else(|e| format!("{e:#}"));
                body = body.child(
                    div()
                        .id("dock-command")
                        .max_h(px(160.0))
                        .overflow_y_scroll()
                        .p_2()
                        .rounded_md()
                        .bg(rgb(0x14161a))
                        .text_xs()
                        .font_family("monospace")
                        .child(text),
                );
            }
        }
        if let Some(e) = &self.error {
            body = body.child(div().text_xs().text_color(rgb(0xff9b94)).child(e.clone()));
        }
        body = body.child(
            div()
                .flex()
                .justify_between()
                .gap_2()
                .pt_1()
                .child(
                    div()
                        .flex()
                        .gap_1()
                        .child(
                            Button::new("dock-show-command")
                                .label(if self.show_command { "Hide command" } else { "Show command" })
                                .small()
                                .ghost()
                                .tooltip("The exact script that will run in the container")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_command = !this.show_command;
                                    cx.notify();
                                })),
                        )
                        .child(
                            Button::new("dock-score-now")
                                .label("Just score how they fit now")
                                .small()
                                .tooltip("Rosetta interface analysis of the current placement: binding energy, buried area, unsatisfied H-bonds. About a minute.")
                                .disabled(self.partner[0].is_none() || self.partner[1].is_none())
                                .on_click(cx.listener(|this, _, window, cx| this.start(true, window, cx))),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(
                            Button::new("dock-cancel")
                                .label("Cancel")
                                .small()
                                .tooltip("Close without running")
                                .on_click(|_, window, cx| window.close_dialog(cx)),
                        )
                        .child(
                            Button::new("dock-start")
                                .label("Start docking")
                                .small()
                                .primary()
                                .tooltip("Start the run; progress shows in the Jobs tab")
                                .disabled(!d.ready)
                                .on_click(cx.listener(|this, _, window, cx| this.start(false, window, cx))),
                        ),
                ),
        );
        div().id("dock-proteins-body").max_h(px(660.0)).overflow_y_scroll().child(body)
    }
}

// --------------------------------------------------------------- workspace

/// Everything a Rosetta run needs from the scene.
struct Prepared {
    complexes: Vec<Complex>,
    receptor: String,
    ligand: String,
    receptor_structure: Option<Id>,
    receptor_transform: Mat4,
    residues: usize,
    note: Option<String>,
}

/// What `finish_rosetta` needs to know.
struct Finishing {
    receptor: String,
    ligand: String,
    /// Chain letters of the moving partner in the written files.
    ligand_letters: String,
    method: Method,
    analysed: u32,
}

impl Workspace {
    pub(crate) fn accept_licence(&mut self, key: &str) {
        if !self.config.accepted_licences.iter().any(|k| k == key) {
            self.config.accepted_licences.push(key.to_string());
            self.config.save();
        }
    }

    pub(crate) fn licence_accepted(&self, key: &str) -> bool {
        self.config.accepted_licences.iter().any(|k| k == key)
    }

    /// Open the guided dialog.
    pub(crate) fn open_dock_proteins(&mut self, request: Option<DockRequest>, window: &mut Window, cx: &mut Context<Self>) {
        let weak = cx.entity().downgrade();
        let found = candidates(self.viewer.read(cx));
        let gaps = pair_gaps(self.viewer.read(cx), &found);
        let in_project: Vec<(Id, String)> = self
            .project
            .as_ref()
            .and_then(|p| p.structures().ok())
            .unwrap_or_default()
            .into_iter()
            // Results of jobs are not partners.
            .filter(|s| s.source.as_deref().and_then(crate::links::result_job).is_none())
            .filter(|s| !found.iter().any(|c| c.name == s.name))
            .map(|s| (s.id, s.name))
            .collect();
        let effort = self.config.job_defaults.dock_effort;
        let (docker, accepted) = (self.docker_resources, self.licence_accepted("rosetta"));
        let image_ready = jobs::image_present(&jobs::ROSETTA);
        let request = request.unwrap_or_default();
        let view = cx.new(|cx| {
            DockProteins::new(weak, found, in_project, gaps, request, effort, docker, accepted, image_ready, window, cx)
        });
        window.open_dialog(cx, move |dialog, _, _| {
            dialog.title(SharedString::from("Dock proteins")).w(px(760.0)).close_button(true).child(view.clone())
        });
    }

    fn entity_by_name(&self, name: &str, cx: &Context<Self>) -> Result<usize> {
        self.viewer.read(cx).find_entity(name).with_context(|| format!("'{name}' is not in the scene"))
    }

    /// The scene as one complex per starting pose.
    fn prepare(&self, plan: &DockPlan, cx: &Context<Self>) -> Result<Prepared> {
        let viewer = self.viewer.read(cx);
        let (i1, i2) = (self.entity_by_name(&plan.partner1, cx)?, self.entity_by_name(&plan.partner2, cx)?);
        ensure!(i1 != i2, "choose two different proteins");
        let (e1, e2) = (&viewer.entities()[i1], &viewer.entities()[i2]);

        // "Around a region": turn the regions to face each other.
        let mut extra = Mat4::IDENTITY;
        let mut note = None;
        if plan.knowledge == Knowledge::Region {
            let region = |e: &crate::viewer::ViewerEntity| -> (Vec3, bool) {
                if e.selection.is_empty() {
                    return (e.world_center(), false);
                }
                let sum: Vec3 = e.selection.iter().map(|&a| e.transform.transform_point3(e.structure.atoms[a].position)).sum();
                (sum / e.selection.len() as f32, true)
            };
            let ((r1, s1), (r2, s2)) = (region(e1), region(e2));
            extra = bring_together(e1.world_center(), r1, e2.world_center(), r2, REGION_GAP);
            if !(s1 || s2) {
                note = Some("No region was selected, so the centres of the proteins were used.".to_string());
            }
        }

        // Ensemble partner: one start per chosen frame.
        // The second partner if both are ensembles: the first keeps the frame on screen.
        let ensemble_slot = if e2.structure.frame_count() > 1 { 1 } else { 0 };
        let ensemble_frames = [&e1, &e2][ensemble_slot].structure.frame_count();
        let frames: Vec<usize> = if plan.ensemble && ensemble_frames > 1 {
            spread(ensemble_frames, plan.effort.frames() as usize)
        } else {
            vec![usize::MAX]
        };
        let mut complexes = Vec::new();
        for f in &frames {
            let frame = |slot: usize| (slot == ensemble_slot && *f != usize::MAX).then_some(*f);
            let parts = [
                Part { structure: &e1.structure, transform: e1.transform, frame: frame(0), chains: plan.chains1.clone() },
                Part { structure: &e2.structure, transform: extra * e2.transform, frame: frame(1), chains: plan.chains2.clone() },
            ];
            complexes.push(write_complex(&parts)?);
        }
        let residues = complexes[0].residues.iter().sum();
        Ok(Prepared {
            complexes,
            receptor: e1.name.clone(),
            ligand: e2.name.clone(),
            receptor_structure: e1.structure_id,
            receptor_transform: e1.transform,
            residues,
            note,
        })
    }

    pub(crate) fn begin_docking(&mut self, plan: DockPlan, cx: &mut Context<Self>) {
        let started = self.start_protein_docking(plan, cx);
        self.report_start(started, cx);
    }

    pub(crate) fn begin_analysis(&mut self, plan: DockPlan, cx: &mut Context<Self>) {
        let started = self.start_interface_analysis(plan, cx);
        self.report_start(started, cx);
    }

    /// Start a run for a plan from the dialog or the assistant.
    pub(crate) fn start_protein_docking(&mut self, plan: DockPlan, cx: &mut Context<Self>) -> Result<oneshot::Receiver<Result<String>>> {
        ensure!(self.project.is_some(), "open or create a project first");
        let method = match plan.approach {
            Approach::Rosetta(m) => m,
            Approach::Hybrid | Approach::Frodock => return self.start_search_stage(plan, cx),
        };
        ensure!(
            self.licence_accepted("rosetta"),
            "accept the Rosetta licence first: open Dock proteins… in the Jobs tab and tick the box"
        );
        let prepared = self.prepare(&plan, cx)?;
        let decoys = plan.effort.decoys(method).max(prepared.complexes.len() as u32);
        self.launch_rosetta(&plan, prepared, method, decoys, cx)
    }

    /// Write the starting poses and run Rosetta on them.
    fn launch_rosetta(
        &mut self,
        plan: &DockPlan,
        prepared: Prepared,
        method: Method,
        decoys: u32,
        cx: &mut Context<Self>,
    ) -> Result<oneshot::Receiver<Result<String>>> {
        let project = self.project.as_ref().context("open or create a project first")?;
        let memory = self.docker_resources.map(|d| d.1).unwrap_or(8192);
        let first = &prepared.complexes[0];
        let mut settings = rosetta::Settings {
            method,
            partners: first.partners.clone(),
            starts: prepared.complexes.len() as u32,
            decoys,
            cores: plan.cores,
            seed: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_secs() as u32) % 1_000_000,
            ..rosetta::Settings::default()
        };
        // Never ask for more processes than Docker's memory can hold.
        let cost = rosetta::estimate(&settings, prepared.residues, memory);
        settings.cores = cost.parallel;
        let command = rosetta::command(&settings)?;

        let ligand_letters: String = first.chains.iter().filter(|c| c.part == 1).map(|c| c.letter).collect();
        let job = project.create_job(
            "rosetta",
            &json!({
                "entity": format!("{} → {}", prepared.ligand, prepared.receptor),
                "receptor": prepared.receptor,
                "receptor_structure_id": prepared.receptor_structure,
                "receptor_transform": prepared.receptor_transform,
                "ligand": prepared.ligand,
                "kind": "docking",
                "approach": approach_label(plan.approach),
                "effort": plan.effort.label(),
                "settings": settings,
                "residues": prepared.residues,
                "estimate_seconds": [cost.seconds.0, cost.seconds.1],
            }),
        )?;
        let dir = project.job_path(&job);
        for (i, c) in prepared.complexes.iter().enumerate() {
            std::fs::write(dir.join(rosetta::start_file(i as u32 + 1)), &c.pdb)?;
        }
        let spec = jobs::RunSpec {
            limits: jobs::Limits { cpus: Some(cost.parallel), ..Default::default() },
            image: jobs::ROSETTA,
            project_root: project.root().to_path_buf(),
            job_dir: job.dir(),
            command,
            name: format!("openmols-job-{}-{}", job.id, std::process::id()),
        };
        self.status = Some(match &prepared.note {
            Some(n) => format!("Rosetta docking started. {n}"),
            None => format!(
                "Rosetta docking started: {} decoys on {} process{}, about {}–{}.",
                settings.decoys,
                cost.parallel,
                if cost.parallel == 1 { "" } else { "es" },
                hours(cost.seconds.0),
                hours(cost.seconds.1)
            ),
        });
        let ctx = Finishing {
            receptor: prepared.receptor,
            ligand: prepared.ligand,
            ligand_letters,
            method,
            analysed: settings.analyse_top.min(settings.decoys),
        };
        let job_id = job.id;
        let finish: Finish = Box::new(move |ws, cx| ws.finish_rosetta(job_id, ctx, cx));
        Ok(self.run_job(job.id, spec, finish, cx))
    }

    /// FRODOCK found its poses: refine the best ones with Rosetta.
    pub(crate) fn continue_hybrid(
        &mut self,
        frodock_job: Id,
        plan: DockPlan,
        cx: &mut Context<Self>,
    ) -> Result<oneshot::Receiver<Result<String>>> {
        let project = self.project.as_ref().context("project closed")?;
        let record = project.job(frodock_job)?.context("the FRODOCK job record is missing")?;
        let dir = project.job_path(&record);
        let solutions = jobs::frodock::read_solutions(&dir)?;
        let poses = jobs::frodock::pose_paths(&dir, &solutions);
        ensure!(!poses.is_empty(), "FRODOCK produced no poses to refine");
        // FRODOCK may have swapped the roles to keep the smaller body moving.
        let name = |key: &str| record.params[key].as_str().map(str::to_string).with_context(|| format!("job {frodock_job} has no {key}"));
        let (receptor, ligand) = (name("receptor")?, name("ligand")?);
        let chains_for = |who: &str| -> Option<Vec<String>> {
            if plan.partner1 == who { plan.chains1.clone() } else { plan.chains2.clone() }
        };
        let (rc, lc) = (chains_for(&receptor), chains_for(&ligand));

        let viewer = self.viewer.read(cx);
        let (ri, li) = (self.entity_by_name(&receptor, cx)?, self.entity_by_name(&ligand, cx)?);
        let (re, le) = (&viewer.entities()[ri], &viewer.entities()[li]);
        // The atoms FRODOCK was given, in its order.
        let exported: Vec<usize> = (0..le.structure.atoms.len())
            .filter(|&a| {
                le.structure.kind(a) != AtomKind::Water
                    && lc.as_ref().is_none_or(|k| k.contains(&le.structure.residue_of(a).chain))
            })
            .collect();
        // FRODOCK writes its poses without hydrogens (checked on a real run:
        // 7,656 atoms back for 15,048 sent), so match on heavy atoms then.
        let world = |atoms: &[usize]| -> Vec<Vec3> {
            atoms.iter().map(|&a| le.transform.transform_point3(le.structure.atoms[a].position)).collect()
        };
        let heavy: Vec<usize> = exported
            .iter()
            .copied()
            .filter(|&a| !matches!(le.structure.atoms[a].element.symbol(), "H" | "D"))
            .collect();
        let (mobile_all, mobile_heavy) = (world(&exported), world(&heavy));
        let mut complexes = Vec::new();
        for path in poses.iter().take(plan.effort.starts() as usize) {
            let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
            let target: Vec<Vec3> = text
                .lines()
                .filter(|l| l.starts_with("ATOM") || l.starts_with("HETATM"))
                .filter_map(|l| {
                    let n = |r: std::ops::Range<usize>| l.get(r)?.trim().parse::<f32>().ok();
                    Some(Vec3::new(n(30..38)?, n(38..46)?, n(46..54)?))
                })
                .collect();
            let mobile = if target.len() == mobile_all.len() {
                &mobile_all
            } else if target.len() == mobile_heavy.len() {
                &mobile_heavy
            } else {
                bail!(
                    "a FRODOCK pose has {} atoms but {ligand} was sent with {} ({} without hydrogens)",
                    target.len(),
                    mobile_all.len(),
                    mobile_heavy.len()
                );
            };
            let (fit, _) = molecule::align::superpose(mobile, &target);
            let parts = [
                Part { structure: &re.structure, transform: re.transform, frame: None, chains: rc.clone() },
                Part { structure: &le.structure, transform: fit * le.transform, frame: None, chains: lc.clone() },
            ];
            complexes.push(write_complex(&parts)?);
        }
        let residues = complexes[0].residues.iter().sum();
        let prepared = Prepared {
            complexes,
            receptor: re.name.clone(),
            ligand: le.name.clone(),
            receptor_structure: re.structure_id,
            receptor_transform: re.transform,
            residues,
            note: None,
        };
        let decoys = prepared.complexes.len() as u32 * plan.effort.refine_per_start();
        self.launch_rosetta(&plan, prepared, Method::Local, decoys, cx)
    }

    /// The FRODOCK half of "FRODOCK only" and the hybrid.
    fn start_search_stage(&mut self, plan: DockPlan, cx: &mut Context<Self>) -> Result<oneshot::Receiver<Result<String>>> {
        if plan.approach == Approach::Hybrid {
            ensure!(
                self.licence_accepted("rosetta"),
                "accept the Rosetta licence first: open Dock proteins… in the Jobs tab and tick the box"
            );
        }
        let (r, l) = (self.entity_by_name(&plan.partner1, cx)?, self.entity_by_name(&plan.partner2, cx)?);
        self.dock.receptor = Some(plan.partner1.clone());
        self.dock.ligand = Some(plan.partner2.clone());
        let mut settings = self.dock_settings(r, l, cx);
        if plan.approach == Approach::Hybrid {
            // Enough poses to refine.
            settings.top_n = plan.effort.starts() as usize;
        }
        self.next_plan = Some(plan);
        let started = self.start_frodock(r, l, settings, cx);
        self.next_plan = None;
        started
    }

    fn finish_rosetta(&mut self, job: Id, ctx: Finishing, cx: &mut Context<Self>) -> Result<(String, Value)> {
        let project = self.project.as_ref().context("project closed")?;
        let dir = project.job_path(&project.job(job)?.context("job record missing")?);
        let scores = std::fs::read_to_string(dir.join(rosetta::SCORES))
            .context("Rosetta wrote no scores (see logs/ in the job folder)")?;
        let mut decoys = rosetta::parse_scores(&scores)?;
        anyhow::ensure!(!decoys.is_empty(), "Rosetta made no scored decoys (see logs/ in the job folder)");
        rosetta::rank(&mut decoys);

        // Interface figures for the best few.
        let analysed: Vec<(String, rosetta::Interface)> = decoys
            .iter()
            .take(ctx.analysed as usize)
            .filter_map(|d| {
                let text = std::fs::read_to_string(dir.join(rosetta::INTERFACE_DIR).join(format!("{}.sc", d.name))).ok()?;
                Some((d.name.clone(), rosetta::parse_interface(&text).ok()?))
            })
            .collect();

        // One multi-model file: the best decoys as frames, best first.
        let mut models = String::new();
        let (mut kept, mut atoms_in_first) = (0usize, None::<usize>);
        for d in decoys.iter().take(KEEP_POSES * 2) {
            if kept == KEEP_POSES {
                break;
            }
            let Ok(text) = std::fs::read_to_string(dir.join(rosetta::DECOY_DIR).join(format!("{}.pdb", d.name))) else { continue };
            let atoms: Vec<&str> = text.lines().filter(|l| l.starts_with("ATOM") || l.starts_with("HETATM")).collect();
            // Frames must share one topology.
            if *atoms_in_first.get_or_insert(atoms.len()) != atoms.len() {
                continue;
            }
            kept += 1;
            models.push_str(&format!("MODEL     {kept:>4}\n"));
            for l in text.lines().filter(|l| l.starts_with("ATOM") || l.starts_with("HETATM") || *l == "TER") {
                models.push_str(l);
                models.push('\n');
            }
            models.push_str("ENDMDL\n");
        }
        anyhow::ensure!(kept > 0, "no decoy structures could be read");
        models.push_str("END\n");

        let engine = format!("Rosetta · {}", ctx.method.label().to_lowercase());
        let entry = project.add_structure_bytes(
            &format!("poses_job{job}.pdb"),
            models.as_bytes(),
            &format!("{} on {} (Rosetta)", ctx.ligand, ctx.receptor),
            Some(&format!("rosetta:job{job}")),
        )?;
        self.remember_metadata(
            entry.id,
            &project::Metadata::new(project::Kind::Docked, format!("{} on {} (Rosetta)", ctx.ligand, ctx.receptor))
                .with_origin(project::Origin::new(&format!("{engine}, job {job}"), "", "", project::now_seconds()))
                .fact("decoys kept", kept.to_string())
                .fact("best interface score", decoys.first().map(|d| format!("I_sc {:.1}", d.i_sc)).unwrap_or_default())
                .fact("what this is", "ranked poses: shape and a score, not evidence that the complex forms")
                .because(format!("docking {} onto {} (job {job})", ctx.ligand, ctx.receptor)),
        );
        let rows: Vec<PoseJson> = decoys
            .iter()
            .take(kept)
            .enumerate()
            .map(|(i, d)| {
                let mut label = format!("I_sc {:.1}", d.i_sc);
                if let Some((_, iface)) = analysed.iter().find(|(n, _)| *n == d.name) {
                    label.push_str(&format!(" · ΔG {:.1} · {:.0} Å²", iface.dg_separated, iface.dsasa_int));
                }
                if let Some(rms) = d.rms {
                    label.push_str(&format!(" · {rms:.1} Å from start"));
                }
                PoseJson { rank: i + 1, label, name: d.name.clone() }
            })
            .collect();

        let loaded = self.add_structure_to_scene(entry.id, cx);
        let entity = match &loaded {
            Ok(index) => {
                let name = self.viewer.read(cx).entities()[*index].name.clone();
                // Show the moving partner only: the first is already in the scene.
                let atoms: Vec<usize> = {
                    let e = &self.viewer.read(cx).entities()[*index];
                    (0..e.structure.atoms.len())
                        .filter(|&a| {
                            let c = &e.structure.residue_of(a).chain;
                            c.len() == 1 && ctx.ligand_letters.contains(c.as_str())
                        })
                        .collect()
                };
                self.viewer.update(cx, |v, cx| {
                    v.set_selection(atoms, cx);
                    v.set_components(vec![Component::new(Target::Selection, Representation::Cartoon, Coloring::Chain)], cx);
                });
                name
            }
            Err(_) => entry.name.clone(),
        };

        let best = &decoys[0];
        let mut summary = format!(
            "Rosetta ({}) made {} scored decoys for {} on {}; {} best are loaded as frames of '{entity}'.\n\
             Best interface score I_sc {:.1}",
            ctx.method.label().to_lowercase(),
            decoys.len(),
            ctx.ligand,
            ctx.receptor,
            kept,
            best.i_sc
        );
        if let Some(rms) = best.rms {
            summary.push_str(&format!(", {rms:.1} Å from where the second partner started"));
        }
        if let Some((_, i)) = analysed.first() {
            summary.push_str(&format!(
                "; its binding energy ΔG {:.1}, buried area {:.0} Å², {} unsatisfied H-bonds",
                i.dg_separated, i.dsasa_int, i.unsatisfied_hbonds as i64
            ));
        }
        summary.push_str(
            ".\nThe score ranks poses within this run; it does not show that the complex forms, and a few decoys cannot show convergence.",
        );
        if let Err(e) = &loaded {
            summary.push_str(&format!("\nThe poses are saved in the project but could not be added to the scene: {e}"));
        }
        let value = json!({
            "poses": rows,
            "engine": engine,
            "pose_structure_id": entry.id,
            "pose_entity": entity,
            "receptor": ctx.receptor,
            "ligand": ctx.ligand,
            "decoys": decoys.len(),
            "analysed": analysed.iter().map(|(n, i)| json!({"name": n, "interface": i})).collect::<Vec<_>>(),
        });
        self.docking = Some(DockingResults {
            job,
            engine,
            receptor: ctx.receptor,
            ligand: ctx.ligand,
            pose_entity: entity,
            poses: rows.into_iter().map(|r| PoseRow { rank: r.rank, label: r.label }).collect(),
        });
        Ok((summary, value))
    }

    /// Score the partners as they are placed now.
    pub(crate) fn start_interface_analysis(&mut self, plan: DockPlan, cx: &mut Context<Self>) -> Result<oneshot::Receiver<Result<String>>> {
        ensure!(self.licence_accepted("rosetta"), "accept the Rosetta licence first: open Dock proteins… in the Jobs tab and tick the box");
        let project = self.project.as_ref().context("open or create a project first")?;
        // The placement as it is: no region facing, one conformation.
        let prepared = self.prepare(&DockPlan { knowledge: Knowledge::Placed, ensemble: false, ..plan }, cx)?;
        let complex = &prepared.complexes[0];
        let command = rosetta::analyze_command(&complex.partners)?;
        let job = project.create_job(
            "rosetta",
            &json!({
                "entity": format!("{} + {}", prepared.ligand, prepared.receptor),
                "receptor": prepared.receptor,
                "ligand": prepared.ligand,
                "kind": "analysis",
                "partners": complex.partners,
            }),
        )?;
        let dir = project.job_path(&job);
        std::fs::write(dir.join(rosetta::start_file(1)), &complex.pdb)?;
        let spec = jobs::RunSpec {
            limits: Default::default(),
            image: jobs::ROSETTA,
            project_root: project.root().to_path_buf(),
            job_dir: job.dir(),
            command,
            name: format!("openmols-job-{}-{}", job.id, std::process::id()),
        };
        self.status = Some("Scoring the interface with Rosetta…".into());
        let (receptor, ligand, job_id) = (prepared.receptor.clone(), prepared.ligand.clone(), job.id);
        let finish: Finish = Box::new(move |ws, cx| ws.finish_analysis(job_id, receptor, ligand, cx));
        Ok(self.run_job(job.id, spec, finish, cx))
    }

    fn finish_analysis(&mut self, job: Id, receptor: String, ligand: String, cx: &mut Context<Self>) -> Result<(String, Value)> {
        let project = self.project.as_ref().context("project closed")?;
        let dir = project.job_path(&project.job(job)?.context("job record missing")?);
        let text = std::fs::read_to_string(dir.join(rosetta::INTERFACE_DIR).join("placed.sc")).context("Rosetta wrote no interface scores")?;
        let i = rosetta::parse_interface(&text)?;
        let summary = format!(
            "Interface of {ligand} with {receptor} as placed: binding energy ΔG {:.1} (more negative binds more), buried area {:.0} Å², \
             {} interface residues, {} unsatisfied buried H-bonds, packing {:.2}. A placement that is not touching scores near zero.",
            i.dg_separated, i.dsasa_int, i.interface_residues as i64, i.unsatisfied_hbonds as i64, i.packstat
        );
        self.status = Some(summary.clone());
        cx.notify();
        Ok((summary, json!({ "interface": i, "receptor": receptor, "ligand": ligand })))
    }

    /// For the assistant: what could be docked and how, in plain text.
    pub(crate) fn describe_docking_options(&self, cx: &Context<Self>) -> String {
        let found = candidates(self.viewer.read(cx));
        let (cpus, memory) = self.docker_resources.unwrap_or((4, 8192));
        let mut out = format!(
            "Docker gives containers {cpus} CPUs and {:.1} GB. Rosetta licence accepted: {}. Rosetta image downloaded: {}.\n",
            memory as f64 / 1024.0,
            if self.licence_accepted("rosetta") { "yes" } else { "no (the user must accept it in the Dock proteins dialog)" },
            if jobs::image_present(&jobs::ROSETTA) { "yes" } else { "no (about 2.2 GB on first use)" },
        );
        if found.len() < 2 {
            out.push_str("The scene has fewer than two proteins (20 or more residues); add the partners first.\n");
            return out;
        }
        out.push_str("Proteins in the scene:\n");
        for c in &found {
            let chains: Vec<String> = c.chains.iter().map(|(n, r)| format!("{n}:{r}")).collect();
            out.push_str(&format!(
                "  {} · {} residues · chains {} · {} frame(s){}\n",
                c.name,
                c.residues,
                chains.join(" "),
                c.frames,
                if c.selected > 0 { format!(" · {} atoms selected", c.selected) } else { String::new() }
            ));
        }
        let mut order: Vec<&Candidate> = found.iter().collect();
        order.sort_by_key(|c| std::cmp::Reverse(c.residues));
        let residues = order[0].residues + order[1].residues;
        out.push_str(&format!("For the two largest ({} + {} = {residues} residues):\n", order[0].name, order[1].name));
        for (k, label) in [(Knowledge::Placed, "already placed"), (Knowledge::Region, "around a selected region"), (Knowledge::Unknown, "location unknown")] {
            let (approach, why) = rosetta::recommend(k, residues, cpus.saturating_sub(2).max(1), memory);
            let settings = plan_settings(approach, Effort::Standard, 1, cpus.saturating_sub(2).max(1), "A_B");
            let cost = settings.map(|s| rosetta::estimate(&s, residues, memory));
            out.push_str(&format!(
                "  if {label}: {} — {why}{}\n",
                approach_label(approach),
                cost.map(|c| format!(" Standard effort ≈ {}–{}.", hours(c.seconds.0), hours(c.seconds.1))).unwrap_or_default()
            ));
        }
        out.push_str("Ask the user whether they know where the partners meet before choosing. Effort levels: Quick, Standard, Thorough.\n");
        out
    }
}

impl Workspace {
    /// A plan from the assistant's arguments.
    fn plan_from_args(&self, args: &Value, cx: &Context<Self>) -> Result<DockPlan> {
        let found = candidates(self.viewer.read(cx));
        let entity = |key: &str| -> Result<&Candidate> {
            let wanted = args[key]
                .as_str()
                .map(str::to_string)
                .or_else(|| args[key].as_u64().map(|n| n.to_string()))
                .with_context(|| format!("{key} is required (a protein in the scene, by name or index)"))?;
            let viewer = self.viewer.read(cx);
            let index = viewer.find_entity(&wanted).with_context(|| format!("no entity '{wanted}' in the scene"))?;
            let name = &viewer.entities()[index].name;
            found.iter().find(|c| &c.name == name).with_context(|| format!("'{name}' is not a protein with enough residues"))
        };
        let (a, b) = (entity("partner1")?, entity("partner2")?);
        ensure!(a.name != b.name, "choose two different proteins");
        let chains = |key: &str, c: &Candidate| -> Result<Option<Vec<String>>> {
            let Some(list) = args[key].as_array() else { return Ok(None) };
            let picked: Vec<String> = list.iter().filter_map(|v| v.as_str().map(str::to_string)).collect();
            for p in &picked {
                ensure!(c.chains.iter().any(|(n, _)| n == p), "{} has no chain '{p}' (it has {})", c.name, c.chains.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", "));
            }
            Ok((!picked.is_empty() && picked.len() != c.chains.len()).then_some(picked))
        };
        let (c1, c2) = (chains("chains1", a)?, chains("chains2", b)?);
        let knowledge = args["knowledge"]
            .as_str()
            .and_then(parse_knowledge)
            .context("knowledge must be placed, region or unknown: ask the user whether they know where the partners meet")?;
        let effort = args["effort"].as_str().and_then(parse_effort).unwrap_or(self.config.job_defaults.dock_effort);
        let count = |c: &Candidate, sel: &Option<Vec<String>>| -> usize {
            c.chains.iter().filter(|(n, _)| sel.as_ref().is_none_or(|s| s.contains(n))).map(|(_, r)| r).sum()
        };
        let residues = count(a, &c1) + count(b, &c2);
        let (cpus, memory) = self.docker_resources.unwrap_or((4, 8192));
        let cores = args["cores"].as_u64().map(|n| n as u32).unwrap_or_else(|| cpus.saturating_sub(2).max(1)).clamp(1, 512);
        let approach = match args["approach"].as_str() {
            Some(word) => parse_approach(word).with_context(|| format!("unknown approach '{word}'"))?,
            None => rosetta::recommend(knowledge, residues, cores, memory).0,
        };
        Ok(DockPlan {
            partner1: a.name.clone(),
            chains1: c1,
            partner2: b.name.clone(),
            chains2: c2,
            knowledge,
            approach,
            effort,
            cores,
            ensemble: args["ensemble"].as_bool().unwrap_or(false),
        })
    }

    /// `run_protein_docking` tool.
    pub fn start_protein_docking_tool(&mut self, args: &Value, cx: &mut Context<Self>) -> Result<oneshot::Receiver<Result<String>>> {
        let plan = self.plan_from_args(args, cx)?;
        self.start_protein_docking(plan, cx)
    }

    /// `analyze_interface` tool.
    pub fn start_analysis_tool(&mut self, args: &Value, cx: &mut Context<Self>) -> Result<oneshot::Receiver<Result<String>>> {
        // Scoring the current placement needs no answer about where they meet.
        let mut args = args.clone();
        if args["knowledge"].is_null() {
            args["knowledge"] = json!("placed");
        }
        let plan = self.plan_from_args(&args, cx)?;
        self.start_interface_analysis(plan, cx)
    }

    /// `configure_protein_docking` tool: open the dialog filled in, for the
    /// user to review. Nothing runs.
    pub fn configure_docking_tool(&mut self, args: &Value, cx: &mut Context<Self>) -> Result<String> {
        let names = |key: &str| -> Option<Vec<String>> {
            args[key].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
        };
        let entity = |key: &str| -> Option<String> {
            let wanted = args[key].as_str().map(str::to_string).or_else(|| args[key].as_u64().map(|n| n.to_string()))?;
            let viewer = self.viewer.read(cx);
            viewer.find_entity(&wanted).map(|i| viewer.entities()[i].name.clone())
        };
        self.dock_request = Some(DockRequest {
            partner1: entity("partner1"),
            partner2: entity("partner2"),
            chains1: names("chains1"),
            chains2: names("chains2"),
            knowledge: args["knowledge"].as_str().and_then(parse_knowledge),
            effort: args["effort"].as_str().and_then(parse_effort),
            approach: args["approach"].as_str().and_then(parse_approach),
        });
        cx.notify();
        Ok("The Dock proteins dialog is open with these choices for the user to review and start. Nothing has been run.".into())
    }
}

/// Parse the knowledge word the assistant uses.
pub fn parse_knowledge(word: &str) -> Option<Knowledge> {
    match word {
        "placed" => Some(Knowledge::Placed),
        "region" => Some(Knowledge::Region),
        "unknown" => Some(Knowledge::Unknown),
        _ => None,
    }
}

pub fn parse_effort(word: &str) -> Option<Effort> {
    Effort::ALL.into_iter().find(|e| e.label().eq_ignore_ascii_case(word))
}

pub fn parse_approach(word: &str) -> Option<Approach> {
    match word {
        "refine" => Some(Approach::Rosetta(Method::Refine)),
        "local" => Some(Approach::Rosetta(Method::Local)),
        "global" => Some(Approach::Rosetta(Method::Global)),
        "hybrid" => Some(Approach::Hybrid),
        "frodock" => Some(Approach::Frodock),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_are_spread_evenly_and_never_repeat_beyond_what_exists() {
        assert_eq!(spread(1000, 4), vec![0, 333, 666, 999]);
        assert_eq!(spread(3, 10), vec![0, 1, 2]);
        assert_eq!(spread(1, 5), vec![0]);
        assert_eq!(spread(50, 1), vec![0]);
    }

    #[test]
    fn plans_turn_into_rosetta_settings() {
        let s = plan_settings(Approach::Rosetta(Method::Local), Effort::Standard, 1, 8, "A_B").unwrap();
        assert_eq!((s.method, s.decoys, s.starts, s.cores), (Method::Local, 500, 1, 8));
        // The hybrid refines each FRODOCK pose a little.
        let h = plan_settings(Approach::Hybrid, Effort::Thorough, 1, 8, "A_B").unwrap();
        assert_eq!((h.method, h.starts, h.decoys), (Method::Local, 100, 2000));
        assert!(plan_settings(Approach::Frodock, Effort::Quick, 1, 8, "A_B").is_none());
        // Ensemble starts share the decoys, and each start gets at least one.
        let e = plan_settings(Approach::Rosetta(Method::Refine), Effort::Quick, 20, 8, "A_B").unwrap();
        assert!(e.decoys >= 20 && e.starts == 20);
    }

    #[test]
    fn chain_letters_follow_the_complex_writer() {
        assert_eq!((letters(0, 3), letters(3, 2)), ("ABC".to_string(), "DE".to_string()));
        assert_eq!(letters(60, 4), "89");
    }

    #[test]
    fn the_assistant_words_map_to_choices() {
        assert_eq!(parse_knowledge("region"), Some(Knowledge::Region));
        assert_eq!(parse_effort("thorough"), Some(Effort::Thorough));
        assert_eq!(parse_approach("hybrid"), Some(Approach::Hybrid));
        assert!(parse_approach("magic").is_none() && parse_knowledge("maybe").is_none());
    }

    #[test]
    fn times_read_naturally() {
        assert_eq!(hours(30.0), "30 s");
        assert_eq!(hours(600.0), "10 min");
        assert_eq!(hours(7200.0), "2.0 h");
    }
}
