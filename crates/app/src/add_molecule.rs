//! Adding a molecule: paste a SMILES or pick a file. Also what happens to
//! files on the way in (several molecules in one SDF, flat drawings).

use crate::workspace::{Workspace, muted};
use anyhow::{Context as _, Result};
use futures::channel::oneshot;
use gpui::{
    AppContext, Context, Entity, IntoElement, ParentElement, Render, SharedString, Styled, Subscription, WeakEntity,
    Window, div, prelude::*, px, rgb,
};
use gpui_component::{
    Disableable, Sizable, WindowExt as _,
    button::{Button, ButtonVariants},
    input::{Input, InputEvent, InputState},
};
use jobs::molbuild;
use molecule::{Structure, sdf};
use project::{Id, Project, StructureEntry};
use serde_json::{Value, json};
use std::path::Path;

/// Molecules taken from one SDF file. Libraries hold thousands, and each one
/// becomes a project structure and a scene object.
const MAX_FROM_ONE_FILE: usize = 25;

pub struct AddMolecule {
    workspace: WeakEntity<Workspace>,
    smiles: Entity<InputState>,
    name: Entity<InputState>,
    /// Passed in when the dialog opens: it must not read the workspace then.
    has_project: bool,
    error: Option<String>,
    _subscription: Subscription,
}

impl AddMolecule {
    fn build(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let pasted = self.smiles.read(cx).value().to_string();
        let name = self.name.read(cx).value().trim().to_string();
        let started = molbuild::parse_smiles(&pasted).and_then(|(smiles, from_line)| {
            let name = [name.as_str(), from_line.unwrap_or("")]
                .into_iter()
                .find(|n| !n.is_empty())
                .unwrap_or("molecule")
                .to_string();
            let input = molbuild::Input::Smiles(smiles.to_string());
            self.workspace
                .update(cx, |ws, cx| {
                    let started = ws.start_build_3d(input, name, cx);
                    ws.report_start(started, cx);
                })
                .context("the window is closing")
        });
        match started {
            Ok(()) => window.close_dialog(cx),
            Err(e) => {
                self.error = Some(format!("{e:#}"));
                cx.notify();
            }
        }
    }
}

impl Render for AddMolecule {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let heading = |text: &'static str| div().text_sm().font_weight(gpui::FontWeight::SEMIBOLD).child(text);
        let note = |text: &'static str| div().text_xs().text_color(muted()).child(text);
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(heading("From a file"))
            .child(note(
                "SDF or MOL (a file with several molecules adds each, up to 25), molecule CIF (PDB ligand or \
                 small-molecule crystal), or a PDB / mmCIF structure.",
            ))
            .child(
                div().child(
                    Button::new("molecule-file")
                        .label("Choose files…")
                        .small()
                        .tooltip("Pick one or more structure files")
                        .on_click(cx.listener(|this, _, window, cx| {
                            window.close_dialog(cx);
                            this.workspace.update(cx, |ws, cx| ws.prompt_add_structure(cx)).ok();
                        })),
                ),
            )
            .child(div().pt_2().child(heading("From SMILES")))
            .child(Input::new(&self.smiles).small())
            .child(div().w(px(260.0)).child(Input::new(&self.name).small()))
            .child(note(
                "RDKit builds one 3D shape with hydrogens. It runs in Docker, in the AutoDock image: the first \
                 time downloads about 2 GB.",
            ))
            .when(!self.has_project, |d| {
                d.child(div().text_xs().text_color(rgb(0xd8a657)).child(
                    "Building from SMILES needs an open project, to keep the result. Create one in the Project tab.",
                ))
            })
            .children(self.error.clone().map(|e| div().text_xs().text_color(rgb(0xff9b94)).child(e)))
            .child(
                div().flex().justify_end().child(
                    Button::new("molecule-build")
                        .label("Build and add")
                        .primary()
                        .small()
                        .disabled(!self.has_project)
                        .tooltip("Build the 3D shape and add it to the scene (Enter)")
                        .on_click(cx.listener(|this, _, window, cx| this.build(window, cx))),
                ),
            )
    }
}

/// A file-name-safe version of a molecule's name.
pub(crate) fn slug(name: &str) -> String {
    let s: String = name
        .chars()
        .take(48)
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' })
        .collect();
    if s.trim_matches('_').is_empty() { "molecule".into() } else { s }
}

/// Copy a file into the project. An SDF with several molecules becomes one
/// structure each. Returns the new structures and something to tell the user.
pub(crate) fn import_file(project: &Project, path: &Path) -> Result<(Vec<StructureEntry>, Option<String>)> {
    let lower = path.to_string_lossy().to_lowercase();
    let records = lower
        .ends_with(".sdf")
        .then(|| std::fs::read_to_string(path).ok())
        .flatten()
        .map(|text| sdf::records(&text))
        .filter(|r| r.len() > 1);
    let Some(records) = records else {
        return Ok((vec![project.add_structure_file(path, None)?], None));
    };
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut added = Vec::new();
    let mut unreadable = 0;
    for (i, record) in records.iter().take(MAX_FROM_ONE_FILE).enumerate() {
        let Ok(structure) = sdf::parse(record) else {
            unreadable += 1;
            continue;
        };
        let name = match structure.name.trim() {
            "" => format!("{stem} #{}", i + 1),
            title => title.to_string(),
        };
        added.push(project.add_structure_bytes(
            &format!("{}_{}.sdf", slug(&stem), i + 1),
            record.as_bytes(),
            &name,
            Some(&path.to_string_lossy()),
        )?);
    }
    let total = records.len();
    let mut note = format!("{stem}: added {} of {total} molecules", added.len());
    if total > MAX_FROM_ONE_FILE {
        note.push_str(&format!(" (only the first {MAX_FROM_ONE_FILE} are read)"));
    }
    if unreadable > 0 {
        note.push_str(&format!("; {unreadable} could not be read"));
    }
    Ok((added, Some(note)))
}

/// What to say about a molecule that arrived as a flat drawing.
pub(crate) fn flat_note(structure: &Structure) -> Option<String> {
    sdf::is_flat(structure).then(|| {
        format!(
            "{} is a flat 2D drawing. Select it and use More ▾ → Build 3D shape before docking or measuring.",
            structure.name
        )
    })
}

impl Workspace {
    pub(crate) fn open_add_molecule(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let workspace = cx.entity().downgrade();
        let has_project = self.project.is_some();
        let view = cx.new(|cx| {
            let smiles = cx.new(|cx| InputState::new(window, cx).placeholder("SMILES, e.g. CC(=O)Oc1ccccc1C(=O)O"));
            let name = cx.new(|cx| InputState::new(window, cx).placeholder("Name (optional)"));
            let subscription = cx.subscribe_in(
                &smiles,
                window,
                |this: &mut AddMolecule, _, event: &InputEvent, window, cx| {
                    if let InputEvent::PressEnter { .. } = event
                        && this.has_project
                    {
                        this.build(window, cx);
                    }
                },
            );
            AddMolecule { workspace, smiles, name, has_project, error: None, _subscription: subscription }
        });
        window.open_dialog(cx, move |dialog, _, _| {
            dialog
                .title(SharedString::from("Add molecule"))
                .w(px(560.0))
                .close_button(true)
                .child(view.clone())
        });
    }

    /// Run RDKit on a SMILES or a flat molecule and add the 3D result.
    pub(crate) fn start_build_3d(
        &mut self,
        input: molbuild::Input,
        name: String,
        cx: &mut Context<Self>,
    ) -> Result<oneshot::Receiver<Result<String>>> {
        let project = self.project.as_ref().context("open or create a project first")?;
        let (file, contents) = input.file();
        let given = match &input {
            molbuild::Input::Smiles(s) => s.clone(),
            molbuild::Input::Sdf(_) => String::new(),
        };
        let job = project.create_job(molbuild::TOOL, &json!({ "entity": name, "smiles": given }))?;
        let dir = project.job_path(&job);
        std::fs::write(dir.join(file), contents)?;
        std::fs::write(dir.join(molbuild::NAME_FILE), &name)?;
        std::fs::write(dir.join(molbuild::SCRIPT_FILE), molbuild::SCRIPT)?;
        let spec = jobs::RunSpec {
            limits: Default::default(),
            image: jobs::AUTODOCK,
            project_root: project.root().to_path_buf(),
            job_dir: job.dir(),
            command: input.command(),
            name: format!("openmols-job-{}-{}", job.id, std::process::id()),
        };
        let job_id = job.id;
        self.status = Some(format!("Building a 3D shape for {name}…"));
        Ok(self.run_job(
            job.id,
            spec,
            Box::new(move |ws, cx| ws.finish_build_3d(job_id, name, given, cx)),
            cx,
        ))
    }

    fn finish_build_3d(&mut self, job: Id, name: String, smiles: String, cx: &mut Context<Self>) -> Result<(String, Value)> {
        let project = self.project.as_ref().context("project closed")?;
        let dir = project.job_path(&project.job(job)?.context("job record missing")?);
        if let Ok(why) = std::fs::read_to_string(dir.join(molbuild::ERROR)) {
            anyhow::bail!("{}", why.trim());
        }
        let bytes = std::fs::read(dir.join(molbuild::OUTPUT)).context("RDKit wrote no molecule (see the job log)")?;
        let source = if smiles.is_empty() { format!("3d:job{job}") } else { format!("smiles:{smiles}") };
        let entry = project.add_structure_bytes(&format!("{}.sdf", slug(&name)), &bytes, &name, Some(&source))?;
        let index = self.add_structure_to_scene(entry.id, cx)?;
        let atoms = self.viewer.read(cx).entities()[index].structure.atoms.len();
        let notes = std::fs::read_to_string(dir.join(molbuild::NOTES)).unwrap_or_default();
        let mut summary = format!("Added {name}: {atoms} atoms with hydrogens, one computed 3D shape");
        for note in notes.lines().filter(|l| !l.is_empty()) {
            summary.push_str(&format!("; {note}"));
        }
        // It has no place in any protein yet, and docking searches a box.
        if self.viewer.read(cx).entities().len() > 1 {
            summary.push_str(". It is not placed in a binding site: put the docking box on the protein before docking");
        }
        self.status = Some(summary.clone());
        Ok((summary.clone(), json!({ "structure_id": entry.id })))
    }

    /// `add_molecule` tool: a SMILES becomes a 3D entity.
    pub fn start_add_molecule_tool(&mut self, args: &Value, cx: &mut Context<Self>) -> Result<oneshot::Receiver<Result<String>>> {
        let pasted = args["smiles"].as_str().context("smiles is required, e.g. CC(=O)Oc1ccccc1C(=O)O")?;
        let (smiles, from_line) = molbuild::parse_smiles(pasted)?;
        let name = args["name"].as_str().map(str::trim).filter(|n| !n.is_empty()).or(from_line).unwrap_or("molecule").to_string();
        self.start_build_3d(molbuild::Input::Smiles(smiles.to_string()), name, cx)
    }

    /// Replace a flat molecule in the scene by a 3D one.
    pub(crate) fn build_3d_for(&mut self, index: usize, cx: &mut Context<Self>) {
        let found = {
            let viewer = self.viewer.read(cx);
            viewer.entities().get(index).map(|e| (e.name.clone(), e.structure_id))
        };
        let Some((name, Some(id))) = found else {
            self.status = Some("Only molecules kept in a project can be built in 3D".into());
            cx.notify();
            return;
        };
        // The project's file still has the bond orders and wedges.
        let record = self.project.as_ref().and_then(|p| {
            let entry = p.structure(id).ok().flatten()?;
            let text = std::fs::read_to_string(p.structure_path(&entry)).ok()?;
            sdf::records(&text).into_iter().next()
        });
        let started = record
            .context("this needs the molecule as an SDF or MOL file")
            .and_then(|record| self.start_build_3d(molbuild::Input::Sdf(record), format!("{name} 3D"), cx));
        self.report_start(started, cx);
    }
}
