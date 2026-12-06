//! The Build tab: grow a ligand in the pocket, turn its bonds by hand, and
//! score what you made.
//!
//! The panel is deliberately blunt about what it cannot do. A ligand lifted
//! out of a PDB has no hydrogens to grow from and no real bond orders, so the
//! first thing shown is whether this molecule can be built on at all, and the
//! way to fix it if not.

use crate::viewer::BuildMode;
use crate::workspace::{Workspace, heading, muted, section_body};
use anyhow::{Context as _, Result};
use futures::channel::oneshot;
use gpui::{Context, SharedString, Styled, div, prelude::*};
use gpui_component::{
    Disableable, Sizable,
    button::{Button, ButtonVariants},
};
use jobs::{autodock, fragment};
use molecule::fragments::Fragment;
use molecule::{Structure, topology};
use project::Id;
use serde_json::{Value, json};

/// How far around the ligand the protein is sent to the attach job, so the
/// fragment can be turned away from the pocket wall.
const POCKET_REACH: f32 = 10.0;

/// Why this molecule cannot be grown, if it cannot.
enum Blocked {
    NoHydrogens,
    GuessedBonds,
    NotInProject,
}

impl Blocked {
    fn why(&self) -> &'static str {
        match self {
            Blocked::NoHydrogens => {
                "This ligand has no hydrogens, and a fragment goes where a hydrogen is. \
                 Rebuild it with RDKit to add them."
            }
            Blocked::GuessedBonds => {
                "This ligand's bond orders were guessed from distances, so rings and double bonds \
                 are not known. Rebuild it from its SMILES before growing it."
            }
            Blocked::NotInProject => "Only a molecule kept in a project can be grown, because each version is written to disk.",
        }
    }
}

/// Can this molecule be grown on, and if not, why not?
fn blocked(s: &Structure, id: Option<Id>) -> Option<Blocked> {
    if id.is_none() {
        return Some(Blocked::NotInProject);
    }
    if !s.atoms.iter().any(|a| a.element == molecule::Element::H) {
        return Some(Blocked::NoHydrogens);
    }
    // `perceive_bonds` leaves every order at 1, so a molecule with no bond of
    // any higher order and more than a handful of atoms came from a PDB.
    if s.atoms.len() > 4 && !s.bonds.iter().any(|b| b.order > 1) {
        return Some(Blocked::GuessedBonds);
    }
    None
}

impl Workspace {
    /// Every fragment on offer: the bundled set, then the user's folder.
    fn fragment_library(&self) -> (Vec<Fragment>, Vec<String>) {
        let mut all = molecule::fragments::bundled();
        let mut complaints = Vec::new();
        if let Some(dir) = &self.config.fragments_dir {
            let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
                .map(|entries| {
                    entries
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("tsv")))
                        .collect()
                })
                .unwrap_or_default();
            files.sort();
            if files.is_empty() {
                complaints.push(format!("no .tsv files in {}", dir.display()));
            }
            for file in files {
                match std::fs::read_to_string(&file).map_err(|e| e.to_string()).and_then(|t| {
                    molecule::fragments::parse_library(&t).map_err(|e| format!("{e:#}"))
                }) {
                    Ok((mine, bad)) => {
                        let name = file.file_name().unwrap_or_default().to_string_lossy().into_owned();
                        complaints.extend(bad.into_iter().map(|b| format!("{name}: {b}")));
                        all = molecule::fragments::merge(all, mine);
                    }
                    Err(why) => complaints.push(format!("{}: {why}", file.display())),
                }
            }
        }
        (all, complaints)
    }

    /// The non-polymer object being built on: the active one if it qualifies,
    /// else the smallest one in the scene.
    fn build_target(&self, cx: &Context<Self>) -> Option<usize> {
        let viewer = self.viewer.read(cx);
        let entities = viewer.entities();
        let small = |i: usize| entities[i].structure.atoms.len() <= crate::torsion::MAX_ATOMS;
        if let Some(i) = viewer.active_index().filter(|i| small(*i)) {
            return Some(i);
        }
        (0..entities.len())
            .filter(|i| small(*i) && !entities[*i].structure.atoms.is_empty())
            .min_by_key(|i| entities[*i].structure.atoms.len())
    }

    /// The largest polymer in the scene: the receptor contacts and scores use it.
    fn build_receptor(&self, ligand: usize, cx: &Context<Self>) -> Option<usize> {
        let entities = self.viewer.read(cx).entities();
        (0..entities.len())
            .filter(|i| *i != ligand && entities[*i].structure.atoms.len() > crate::torsion::MAX_ATOMS)
            .max_by_key(|i| entities[*i].structure.atoms.len())
    }

    pub fn render_build_tab(&mut self, cx: &mut Context<Self>) -> gpui::Div {
        let mut panel = section_body();
        let Some(index) = self.build_target(cx) else {
            return panel.child(
                div()
                    .text_xs()
                    .text_color(muted())
                    .child("Add a small molecule to the scene to build on it. A whole complex cannot be grown: split the ligand out first."),
            );
        };

        let (name, atoms, structure, id) = {
            let e = &self.viewer.read(cx).entities()[index];
            (e.name.clone(), e.structure.atoms.len(), e.structure.clone(), e.structure_id)
        };
        let receptor = self.build_receptor(index, cx);
        let receptor_name = receptor.map(|r| self.viewer.read(cx).entities()[r].name.clone());

        // ---- what is being built on
        panel = panel.child(heading("Ligand")).child(
            div().text_xs().child(format!(
                "{name} · {atoms} atoms{}",
                match &receptor_name {
                    Some(r) => format!(" · in {r}"),
                    None => " · no protein in the scene, so nothing to fit against".to_string(),
                }
            )),
        );

        if let Some(stop) = blocked(&structure, id) {
            panel = panel.child(div().text_xs().text_color(muted()).child(stop.why()));
            if !matches!(stop, Blocked::NotInProject) {
                panel = panel.child(
                    Button::new("build-rebuild")
                        .label("Rebuild in 3D with hydrogens")
                        .xsmall()
                        .on_click(cx.listener(move |this, _, _, cx| this.build_3d_for(index, cx))),
                );
            }
            return panel;
        }

        let picked = self.build_hydrogen.filter(|(e, _)| *e == index);
        let mode = self.viewer.read(cx).build_mode();

        // ---- grow
        panel = panel.child(heading("Grow"));
        let attach_label = match picked {
            Some((_, atom)) => format!("Growing from {}", structure.describe_atom(atom)),
            None => "Pick a hydrogen (B), then choose a fragment".to_string(),
        };
        let pick = Button::new("build-pick")
            .label(if mode == Some(BuildMode::Attach) { "Picking… (Esc)" } else { "Pick a hydrogen (B)" })
            .xsmall()
            .tooltip("Click a hydrogen in the 3D view: the fragment replaces it")
            .on_click(cx.listener(|this, _, _, cx| {
                this.viewer.update(cx, |v, cx| {
                    let next = (v.build_mode() != Some(BuildMode::Attach)).then_some(BuildMode::Attach);
                    v.set_build_mode(next, cx);
                });
            }));
        panel = panel
            .child(if mode == Some(BuildMode::Attach) { pick.primary() } else { pick })
            .child(div().text_xs().text_color(muted()).child(attach_label));
        if let Some(m) = mode {
            panel = panel.child(div().text_xs().text_color(muted()).child(format!("In the 3D view: {}", m.prompt())));
        }

        let (library, complaints) = self.fragment_library();
        let query = self.fragment_search.read(cx).value().to_string();
        panel = panel.child(gpui_component::input::Input::new(&self.fragment_search).small());
        let matches = molecule::fragments::search(&library, &query);
        panel = panel.child(
            div()
                .text_xs()
                .text_color(muted())
                .child(format!("{} of {} fragments", matches.len(), library.len())),
        );
        for f in matches.iter().take(60) {
            let (fragment, smiles) = ((*f).clone(), f.smiles.clone());
            panel = panel.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .flex_1()
                            .child(div().text_xs().child(f.name.clone()))
                            .child(div().text_xs().text_color(muted()).child(format!("{smiles} · {}", f.note))),
                    )
                    .child(
                        Button::new(SharedString::from(format!("attach-{}", f.name)))
                            .label("Attach")
                            .xsmall()
                            .disabled(picked.is_none())
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let Some((entity, atom)) = this.build_hydrogen else { return };
                                let f = fragment.clone();
                                if let Err(e) = this.start_attach(entity, atom, &f, cx) {
                                    this.status = Some(format!("{e:#}"));
                                    cx.notify();
                                }
                            })),
                    ),
            );
        }
        for complaint in complaints.iter().take(6) {
            panel = panel.child(div().text_xs().text_color(muted()).child(complaint.clone()));
        }

        // ---- torsions
        let rotatable = topology::rotatable_bonds(&structure);
        panel = panel.child(heading("Turn a bond"));
        if let Some((angle, fit)) = self.viewer.read(cx).twist_state() {
            panel = panel
                .child(div().text_xs().child(format!("{angle:.1}° · {}", fit.summary())))
                .child(
                    div()
                        .text_xs()
                        .text_color(muted())
                        .child("Move the mouse to turn · Enter keeps it · Esc cancels · F turns the other side · wheel steps 5° · Shift snaps"),
                );
        } else if rotatable.is_empty() {
            panel = panel.child(div().text_xs().text_color(muted()).child("This molecule has no bond that turns."));
        } else {
            panel = panel.child(
                div()
                    .text_xs()
                    .text_color(muted())
                    .child(format!("{} bonds turn. Press T and click both atoms, or use a row below.", rotatable.len())),
            );
        }
        let positions: Vec<glam::Vec3> = structure.atoms.iter().map(|a| a.position).collect();
        for bond in rotatable.iter().take(40) {
            let (a, b) = (bond.fixed, bond.moving);
            let label = format!(
                "{}–{} · {:.1}° · moves {} atoms",
                structure.atoms[a as usize].name,
                structure.atoms[b as usize].name,
                bond.angle(&positions),
                bond.side.len()
            );
            panel = panel.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(div().flex_1().text_xs().child(label))
                    .child(
                        Button::new(SharedString::from(format!("twist-{a}-{b}")))
                            .label("Turn")
                            .xsmall()
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let outcome = this.viewer.update(cx, |v, cx| v.start_twist(index, a, b, cx));
                                if let Err(why) = outcome {
                                    this.status = Some(why);
                                }
                                cx.notify();
                            })),
                    ),
            );
        }

        // ---- score
        panel = panel.child(heading("Score"));
        if receptor.is_none() {
            panel = panel.child(div().text_xs().text_color(muted()).child("Scoring needs a protein in the scene."));
        } else {
            let mut row = div().flex().flex_wrap().gap_1();
            for (run, label) in [
                (autodock::Run::Minimise, "Settle and score"),
                (autodock::Run::Score, "Score as it is"),
            ] {
                row = row.child(
                    Button::new(SharedString::from(format!("score-{label}")))
                        .label(label)
                        .xsmall()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let Some(r) = this.build_receptor(index, cx) else { return };
                            if let Err(e) = this.start_score(r, index, run, cx) {
                                this.status = Some(format!("{e:#}"));
                            }
                            cx.notify();
                        })),
                );
            }
            panel = panel.child(row).child(
                div()
                    .text_xs()
                    .text_color(muted())
                    .child(
                        "Settling first removes the noise a hand-built pose has, so the numbers can be \
                         compared with each other. They are Vina scores, not predicted affinities.",
                    ),
            );
        }

        // ---- the design so far
        if let (Some(project), Some(id)) = (self.project.as_ref(), id) {
            let lineage = project.lineage(id).unwrap_or_default();
            let children = project.children(id).unwrap_or_default();
            if lineage.len() > 1 || !children.is_empty() {
                panel = panel.child(heading("How it was made"));
                let mut parent_score = None;
                for (depth, version) in lineage.iter().enumerate() {
                    let edit = version.edit.as_ref();
                    let what = match edit {
                        None => "the molecule it started from".to_string(),
                        Some(e) => match e.kind.as_str() {
                            "attach" => format!("+ {}", e.detail["fragment"].as_str().unwrap_or("a fragment")),
                            "twist" => format!("turned {:.0}°", e.detail["to"].as_f64().unwrap_or_default()),
                            other => other.to_string(),
                        },
                    };
                    let score = edit.and_then(|e| e.score);
                    let number = match (score, parent_score) {
                        (Some(s), Some(p)) => format!(" · {s:.1} kcal/mol ({:+.1})", s - p),
                        (Some(s), None) => format!(" · {s:.1} kcal/mol"),
                        (None, _) => String::new(),
                    };
                    if score.is_some() {
                        parent_score = score;
                    }
                    let here = version.structure.id == id;
                    let vid = version.structure.id;
                    panel = panel.child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .child(div().flex_1().text_xs().child(format!(
                                "{}{what}{number}",
                                "  ".repeat(depth)
                            )))
                            .child(if here {
                                div().text_xs().text_color(muted()).child("here").into_any_element()
                            } else {
                                Button::new(SharedString::from(format!("open-{vid}")))
                                    .label("Open")
                                    .xsmall()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        if let Err(e) = this.open_version(index, vid, cx) {
                                            this.status = Some(format!("{e:#}"));
                                        }
                                        cx.notify();
                                    }))
                                    .into_any_element()
                            }),
                    );
                }
                for kid in &children {
                    let vid = kid.structure.id;
                    let what = kid
                        .edit
                        .as_ref()
                        .map(|e| e.detail["fragment"].as_str().unwrap_or(e.kind.as_str()).to_string())
                        .unwrap_or_default();
                    panel = panel.child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .child(div().flex_1().text_xs().text_color(muted()).child(format!("also tried: {what}")))
                            .child(
                                Button::new(SharedString::from(format!("open-kid-{vid}")))
                                    .label("Open")
                                    .xsmall()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        if let Err(e) = this.open_version(index, vid, cx) {
                                            this.status = Some(format!("{e:#}"));
                                        }
                                        cx.notify();
                                    })),
                            ),
                    );
                }
            }
        }
        panel
    }

    /// A hydrogen was clicked in the viewport while the Build tab was waiting.
    pub(crate) fn build_picked(&mut self, entity: usize, atom: usize, cx: &mut Context<Self>) {
        let s = self.viewer.read(cx).entities()[entity].structure.clone();
        if s.atoms[atom].element != molecule::Element::H {
            self.status = Some(format!(
                "{} is not a hydrogen. A fragment goes where a hydrogen is.",
                s.describe_atom(atom)
            ));
        } else {
            self.build_hydrogen = Some((entity, atom));
            self.status = Some(format!("Growing from {}. Choose a fragment.", s.describe_atom(atom)));
            self.viewer.update(cx, |v, cx| v.set_build_mode(None, cx));
            // Right-clicking an atom and choosing "grow" should land you where
            // the fragments are, not leave you to find the tab.
            self.config.left_tab = crate::config::LeftTab::Build;
            self.config.save();
        }
        cx.notify();
    }

    /// An entity's atoms changed: a picked hydrogen may no longer be the same
    /// atom, and a committed twist is worth keeping on disk.
    pub(crate) fn structure_edited(&mut self, entity: usize, cx: &mut Context<Self>) {
        if self.build_hydrogen.is_some_and(|(e, _)| e == entity) {
            self.build_hydrogen = None;
        }
        if let Err(e) = self.save_conformation(entity, cx) {
            self.status = Some(format!("{e:#}"));
        }
        cx.notify();
    }

    /// The ligand as one SDF record in world coordinates.
    ///
    /// The project's own file is rewritten rather than regenerated, because
    /// parsing drops charges, stereo flags and the property block; only the
    /// coordinates are replaced.
    fn ligand_record(&self, entity: usize, cx: &Context<Self>) -> Result<String> {
        let (structure, id, transform) = {
            let e = self
                .viewer
                .read(cx)
                .entities()
                .get(entity)
                .context("that object is not in the scene")?;
            (e.structure.clone(), e.structure_id, e.transform)
        };
        let id = id.context("only a molecule kept in a project can be grown")?;
        let project = self.project.as_ref().context("open a project first")?;
        let entry = project.structure(id)?.context("the project no longer holds this molecule")?;
        let path = project.structure_path(&entry);
        let record = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let world: Vec<glam::Vec3> = structure
            .atoms
            .iter()
            .map(|a| transform.transform_point3(a.position))
            .collect();
        molecule::sdf::rewrite_coordinates(&record, &world)
            .context("this molecule's file is not an SDF, so its chemistry cannot be preserved; rebuild it from SMILES")
    }

    /// Protein atoms near the ligand, so the attach job can turn the fragment
    /// away from the pocket wall.
    fn pocket_record(&self, ligand: usize, cx: &Context<Self>) -> String {
        let Some(receptor) = self.build_receptor(ligand, cx) else { return String::new() };
        let entities = self.viewer.read(cx).entities();
        let (l, r) = (&entities[ligand], &entities[receptor]);
        let near: Vec<glam::Vec3> = l.structure.atoms.iter().map(|a| l.transform.transform_point3(a.position)).collect();
        let keep: Vec<usize> = r
            .structure
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| {
                let p = r.transform.transform_point3(a.position);
                near.iter().any(|q| p.distance(*q) <= POCKET_REACH)
            })
            .map(|(i, _)| i)
            .collect();
        molecule::write_pdb(&r.structure, r.transform, |i| keep.binary_search(&i).is_ok())
    }

    /// Bond a fragment onto the picked hydrogen.
    pub(crate) fn start_attach(
        &mut self,
        entity: usize,
        hydrogen: usize,
        fragment: &Fragment,
        cx: &mut Context<Self>,
    ) -> Result<oneshot::Receiver<Result<String>>> {
        let (name, parent) = {
            let e = &self.viewer.read(cx).entities()[entity];
            (e.name.clone(), e.structure_id)
        };
        let grown = format!("{name} + {}", fragment.name);
        let input = fragment::Input {
            ligand: self.ligand_record(entity, cx)?,
            fragment: fragment.smiles.clone(),
            hydrogen,
            pocket: self.pocket_record(entity, cx),
            name: grown.clone(),
        };
        fragment::check(&input)?;

        let project = self.project.as_ref().context("open a project first")?;
        let job = project.create_job(fragment::TOOL, &json!({ "entity": name, "fragment": fragment.name }))?;
        let dir = project.job_path(&job);
        std::fs::write(dir.join(fragment::SCRIPT_FILE), fragment::SCRIPT)?;
        for (file, body) in input.files() {
            std::fs::write(dir.join(file), body)?;
        }
        let spec = jobs::RunSpec {
            limits: Default::default(),
            image: jobs::AUTODOCK,
            project_root: project.root().to_path_buf(),
            job_dir: job.dir(),
            command: input.command(),
            name: format!("openmols-job-{}-{}", job.id, std::process::id()),
        };
        let job_id = job.id;
        let f = fragment.clone();
        self.status = Some(format!("Bonding {} onto {name}…", fragment.name));
        Ok(self.run_job(
            job.id,
            spec,
            Box::new(move |ws, cx| ws.finish_attach(job_id, entity, f.clone(), parent, grown.clone(), cx)),
            cx,
        ))
    }

    fn finish_attach(
        &mut self,
        job: Id,
        entity: usize,
        fragment: Fragment,
        parent: Option<Id>,
        name: String,
        cx: &mut Context<Self>,
    ) -> Result<(String, Value)> {
        let project = self.project.as_ref().context("project closed")?;
        let dir = project.job_path(&project.job(job)?.context("job record missing")?);
        if let Ok(why) = std::fs::read_to_string(dir.join(fragment::ERROR)) {
            anyhow::bail!("{}", why.trim());
        }
        let bytes = std::fs::read(dir.join(fragment::OUTPUT)).context("RDKit wrote no molecule (see the job log)")?;
        let map = fragment::parse_map(&std::fs::read_to_string(dir.join(fragment::MAP))?)?;
        let source = format!("fragment:{}", fragment.smiles);
        let entry = project.add_structure_bytes(
            &format!("{}.sdf", crate::add_molecule::slug(&name)),
            &bytes,
            &name,
            Some(&source),
        )?;
        project.record_edit(
            entry.id,
            parent,
            "attach",
            &json!({ "fragment": fragment.name, "smiles": fragment.smiles, "atoms": map.iter().filter(|m| m.is_none()).count() }),
        )?;

        // The job worked in world coordinates, so the result needs no transform.
        let structure = molecule::Structure::load(project.structure_path(&entry))?;
        let new: Vec<usize> = map.iter().enumerate().filter(|(_, m)| m.is_none()).map(|(i, _)| i).collect();
        let added = new.len();
        self.viewer.update(cx, |v, cx| {
            v.replace_structure(entity, structure, Some(entry.id), glam::Mat4::IDENTITY, cx);
            // Light up what was just added.
            v.set_entity_selection(entity, new, cx);
        });
        self.build_hydrogen = None;

        let notes = std::fs::read_to_string(dir.join(fragment::NOTES)).unwrap_or_default();
        let mut summary = format!("Added {} to make {name}: {added} atoms", fragment.name);
        for note in notes.lines().filter(|l| l.contains("overlap") || l.contains("clear")) {
            summary.push_str(&format!("; {note}"));
        }
        self.status = Some(summary.clone());
        Ok((summary, json!({ "structure_id": entry.id })))
    }

    /// Keep a twisted conformation, as a version of its own.
    fn save_conformation(&mut self, entity: usize, cx: &mut Context<Self>) -> Result<()> {
        let (name, parent) = {
            let viewer = self.viewer.read(cx);
            let Some(e) = viewer.entities().get(entity) else { return Ok(()) };
            (e.name.clone(), e.structure_id)
        };
        let Some(parent) = parent else { return Ok(()) };
        if self.project.is_none() || self.viewer.read(cx).is_twisting() {
            return Ok(());
        }
        let record = match self.ligand_record(entity, cx) {
            Ok(r) => r,
            // Not an SDF: the conformation stays in the scene but is not kept.
            Err(_) => return Ok(()),
        };
        let project = self.project.as_ref().unwrap();
        let base = name.split(" (turn").next().unwrap_or(&name).to_string();
        let turns = project.children(parent)?.iter().filter(|v| v.edit.as_ref().is_some_and(|e| e.kind == "twist")).count();
        let versioned = format!("{base} (turn {})", turns + 1);
        let entry = project.add_structure_bytes(
            &format!("{}.sdf", crate::add_molecule::slug(&versioned)),
            record.as_bytes(),
            &versioned,
            Some("twist"),
        )?;
        project.record_edit(entry.id, Some(parent), "twist", &json!({ "from": name }))?;
        self.viewer.update(cx, |v, cx| v.set_structure_version(entity, entry.id, cx));
        self.status = Some(format!("Kept {versioned}"));
        Ok(())
    }

    /// Put an earlier version of the molecule back in the scene, in place.
    pub(crate) fn open_version(&mut self, entity: usize, id: Id, cx: &mut Context<Self>) -> Result<()> {
        let project = self.project.as_ref().context("open a project first")?;
        let entry = project.structure(id)?.context("that version is no longer in the project")?;
        let structure = molecule::Structure::load(project.structure_path(&entry))?;
        let name = entry.name.clone();
        self.viewer
            .update(cx, |v, cx| v.replace_structure(entity, structure, Some(id), glam::Mat4::IDENTITY, cx));
        self.build_hydrogen = None;
        self.status = Some(format!("Opened {name}"));
        Ok(())
    }

    /// Score the ligand where it sits, optionally settling it first.
    pub(crate) fn start_score(
        &mut self,
        receptor: usize,
        ligand: usize,
        run: autodock::Run,
        cx: &mut Context<Self>,
    ) -> Result<oneshot::Receiver<Result<String>>> {
        let id = self.viewer.read(cx).entities()[ligand]
            .structure_id
            .context("only a molecule kept in a project can be scored as a version")?;
        self.start_autodock_run(receptor, ligand, run, id, cx)
    }
}

impl Workspace {
    /// Choose a folder of your own fragment tables.
    pub(crate) fn pick_fragments_dir(&mut self, cx: &mut Context<Self>) {
        let paths = cx.prompt_for_paths(gpui::PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Select a folder of fragment tables".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = paths.await
                && let Some(dir) = paths.into_iter().next()
            {
                this.update(cx, |this, cx| {
                    this.config.fragments_dir = Some(dir);
                    this.config.save();
                    let (all, complaints) = this.fragment_library();
                    this.status = Some(if complaints.is_empty() {
                        format!("{} fragments available", all.len())
                    } else {
                        format!("{} fragments available; {}", all.len(), complaints.join("; "))
                    });
                    cx.notify();
                })
                .ok();
            }
        })
        .detach();
    }
}
