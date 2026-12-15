//! Window layout: projects/scene drawer (left), viewport (centre), assistant
//! drawer (right). Owns the open project and the user config.

use crate::action_bar::BarMenu;
use crate::chat::ChatPanel;
use crate::config::{Config, LeftTab};
use crate::links;
use crate::network_view::{NetworkEvent, NetworkView, Selection};
use crate::jobs_ui::{CavityResults, DockSetup, DockingResults, EnsemblePockets, ResultRef};
use crate::tools;
use crate::viewer::{EntityState, ViewState, Viewer, ViewerEvent};
use anyhow::{Context as _, Result};
use gpui::{
    AppContext, ClickEvent, Context, Entity, ExternalPaths, FontWeight, Hsla, IntoElement, ParentElement,
    PathPromptOptions, Render, SharedString, Styled, Subscription, Window, div, prelude::*, px, rgb,
};
use gpui_component::{
    IconName, Sizable,
    button::{Button, ButtonVariants},
    input::{InputEvent, InputState},
    resizable::{ResizableState, h_resizable, resizable_panel},
};
use molecule::Structure;
use project::{Id, Project, ViewEntry};
use render::{Coloring, Component, Representation, Target};
use std::collections::HashMap;
use std::path::PathBuf;

const LEFT_WIDTH: f32 = 290.0;
const RIGHT_WIDTH: f32 = 400.0;
/// Drag limits for the side drawers.
const SIDE_MIN: f32 = 220.0;
const SIDE_MAX: f32 = 720.0;

pub struct Workspace {
    pub viewer: Entity<Viewer>,
    pub chat: Entity<ChatPanel>,
    /// The Network tab: STRING interaction networks.
    pub(crate) network: Entity<NetworkView>,
    /// The centre shows the Network tab instead of the 3D view.
    pub(crate) centre_network: bool,
    pub project: Option<Project>,
    pub config: Config,
    /// The window title last set, so it is only set when it changes.
    window_title: String,
    /// Recent projects as last described, and the list they describe.
    pub(crate) recent_cache: (Vec<PathBuf>, Vec<crate::project_picker::RecentProject>),
    /// Biological assemblies each project structure's file describes.
    pub(crate) assemblies: HashMap<Id, Vec<molecule::assembly::Assembly>>,
    /// Editable pocket filter rules, one per line.
    pub(crate) pocket_filter: Entity<InputState>,
    /// The hydrogen a fragment will replace: `(entity, atom)`.
    pub(crate) build_hydrogen: Option<(usize, usize)>,
    /// Search box for the fragment library.
    pub(crate) fragment_search: Entity<InputState>,
    /// Filter text waiting to be shown in that editor. Setting an input
    /// needs a Window, which only the render pass has.
    pub(crate) pending_filter_text: Option<String>,
    left_open: bool,
    right_open: bool,
    /// The list open above the action bar.
    pub(crate) bar_menu: Option<BarMenu>,
    pub(crate) help_open: bool,
    /// The structure whose row asks "Remove?".
    pub(crate) confirm_remove: Option<Id>,
    /// The structure whose row is showing what it is and why it is here.
    pub(crate) about_open: Option<Id>,
    /// Tools are being run from a script (`OPENMOLS_TOOL_SCRIPT`): nobody is
    /// there to answer a question, so anything that would ask is refused.
    pub(crate) unattended: bool,
    pub(crate) status: Option<String>,
    /// `docker version` result (checked once at startup).
    pub(crate) docker: Option<Result<String, String>>,
    /// CPUs and memory (MB) Docker gives its containers.
    pub(crate) docker_resources: Option<(u32, u32)>,
    /// Whether Docker can use an NVIDIA GPU; `None` until checked.
    pub(crate) gpu: Option<jobs::gpu::Gpu>,
    /// The assistant asked for the docking dialog to be opened prefilled.
    pub(crate) dock_request: Option<crate::dock_proteins::DockRequest>,
    /// Docking waiting for its rigid search to finish, by FRODOCK job.
    pub(crate) hybrid: HashMap<Id, crate::dock_proteins::DockPlan>,
    /// The plan whose FRODOCK stage is about to be created.
    pub(crate) next_plan: Option<crate::dock_proteins::DockPlan>,
    /// Running jobs → container name (for cancellation).
    pub(crate) running: HashMap<Id, String>,
    /// Runs being stopped on purpose, to be taken up again later: told apart from
    /// a cancellation so the row says paused and keeps its Resume button.
    pub(crate) paused: std::collections::HashSet<Id>,
    pub(crate) cavities: Option<CavityResults>,
    pub(crate) docking: Option<DockingResults>,
    /// The result row marked on the 3D view.
    pub(crate) shown: Option<ResultRef>,
    /// Volume/surface figures of the last Measure run.
    pub(crate) metrics: Option<Vec<(String, String)>>,
    pub(crate) metrics_busy: bool,
    pub(crate) ensemble: Option<EnsemblePockets>,
    /// Which entities the Dock button will send to FRODOCK, and how.
    pub(crate) dock: DockSetup,
    /// Structures being read on a worker thread: id → name, for the status
    /// line and to stop a second click starting the same read again.
    pub(crate) loading: HashMap<Id, String>,
    /// Structures waiting for the current read to finish.
    pub(crate) load_queue: Vec<(Id, bool)>,
    /// Widths of the three resizable columns (drawers + viewport).
    layout: Entity<ResizableState>,
    _subscriptions: Vec<Subscription>,
}

/// ` (1.2 GB)` for a file worth warning about, nothing for a small one.
fn describe_size(bytes: u64) -> String {
    const MB: f64 = 1024.0 * 1024.0;
    match bytes as f64 / MB {
        mb if mb >= 1024.0 => format!(" ({:.1} GB)", mb / 1024.0),
        mb if mb >= 20.0 => format!(" ({mb:.0} MB)"),
        _ => String::new(),
    }
}

/// Does this look like a structure openmols can read?
fn is_structure_file(path: &std::path::Path) -> bool {
    let lower = path.to_string_lossy().to_lowercase();
    let lower = lower.strip_suffix(".gz").unwrap_or(&lower);
    molecule::is_pdb_like(lower)
        || [".cif", ".mmcif", ".sdf", ".mol"].iter().any(|e| lower.ends_with(e))
}

pub(crate) fn muted() -> Hsla {
    rgb(0x7d818c).into()
}

pub(crate) fn section(title: &'static str) -> gpui::Div {
    div().flex().flex_col().gap_1().child(
        div()
            .text_xs()
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(muted())
            .child(title.to_uppercase()),
    )
}

/// A section without its heading: [`Workspace::fold`] supplies a clickable one.
pub(crate) fn section_body() -> gpui::Div {
    div().flex().flex_col().gap_1()
}

/// A small heading for a part of a panel.
pub(crate) fn heading(title: &'static str) -> gpui::Div {
    div()
        .pt_2()
        .text_xs()
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(muted())
        .child(title.to_uppercase())
}

/// A sub-heading with rows under it, for read-only figures.
pub(crate) fn section_rows(title: &'static str) -> gpui::Div {
    div()
        .flex()
        .flex_col()
        .mt_1()
        .child(
            div()
                .text_xs()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(muted())
                .child(title.to_uppercase()),
        )
}

/// `name   value`, the name muted and the value right-aligned.
pub(crate) fn stat_row(name: impl Into<SharedString>, value: impl Into<SharedString>) -> gpui::Div {
    div()
        .flex()
        .justify_between()
        .gap_2()
        .px_2()
        .text_xs()
        .child(div().text_color(muted()).child(name.into()))
        .child(div().child(value.into()))
}

fn list_row(id: impl Into<gpui::ElementId>, label: impl Into<SharedString>, active: bool) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id)
        .px_2()
        .py_1()
        .rounded_md()
        .text_sm()
        .cursor_pointer()
        .when(active, |d| d.bg(rgb(0x24324d)).text_color(rgb(0xe8eefc)))
        .hover(|s| s.bg(rgb(0x2c3039)))
        .child(label.into())
}

impl Workspace {
    pub fn new(initial: Option<PathBuf>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let viewer = cx.new(Viewer::new);
        let network = cx.new(|_| NetworkView::new());
        let weak = cx.entity().downgrade();
        let chat = cx.new(|cx| ChatPanel::new(weak, window, cx));
        let fragment_search = cx.new(|cx| InputState::new(window, cx).placeholder("Search fragments"));
        let pocket_filter = cx.new(|cx| {
            InputState::new(window, cx)
                .multi_line(true)
                .auto_grow(3, 12)
                .placeholder("volume >= 120
hydropathy <= 0
overlap 0.6")
        });
        let subscriptions = vec![
            // Typing in the fragment search redraws the Build tab.
            cx.subscribe(&fragment_search, |_, _, _: &InputEvent, cx| cx.notify()),
            cx.subscribe(&viewer, |this, _, event: &ViewerEvent, cx| {
                match event {
                    ViewerEvent::Picked(pick) => {
                        this.bar_menu = None;
                        this.status = pick.map(|(e, a)| this.viewer.read(cx).describe(e, a));
                    }
                    ViewerEvent::StepResult(by) => this.step_result(*by, cx),
                    ViewerEvent::ToggleHelp => this.help_open = !this.help_open,
                    ViewerEvent::SceneChanged => {}
                    ViewerEvent::BuildPicked(entity, atom) => this.build_picked(*entity, *atom, cx),
                    ViewerEvent::StructureEdited(entity) => this.structure_edited(*entity, cx),
                }
                cx.notify();
            }),
            cx.subscribe(&network, |this, _, event: &NetworkEvent, cx| match event {
                NetworkEvent::LoadPartner(id, name) => this.load_partner_from_view(*id, name.clone(), cx),
                NetworkEvent::Open(id) => this.show_network(*id, None, cx),
            }),
        ];
        let mut this = Self {
            viewer,
            chat,
            network,
            centre_network: false,
            project: None,
            config: Config::load(),
            window_title: String::new(),
            recent_cache: Default::default(),
            assemblies: HashMap::new(),
            pocket_filter,
            build_hydrogen: None,
            fragment_search,
            pending_filter_text: None,
            left_open: true,
            right_open: true,
            bar_menu: None,
            help_open: false,
            confirm_remove: None,
            about_open: None,
            unattended: false,
            status: None,
            docker: None,
            docker_resources: None,
            gpu: None,
            dock_request: None,
            hybrid: HashMap::new(),
            next_plan: None,
            running: HashMap::new(),
            paused: std::collections::HashSet::new(),
            cavities: None,
            docking: None,
            shown: None,
            metrics: None,
            metrics_busy: false,
            ensemble: None,
            dock: DockSetup::default(),
            loading: HashMap::new(),
            load_queue: Vec::new(),
            layout: cx.new(|_| ResizableState::default()),
            _subscriptions: subscriptions,
        };
        this.check_docker(cx);
        {
            let d = &this.config.job_defaults;
            this.dock.top_n = d.dock_top_n;
            this.dock.cluster_rmsd = d.dock_cluster_rmsd;
            this.dock.around_ligand = d.dock_around_ligand;
            this.dock.restrain_to_selection = d.dock_restrain_to_selection;
        }

        match initial {
            Some(path) if Project::is_project(&path) => this.open_project(path, cx),
            Some(path) => this.load_file_without_project(path, cx),
            None => {
                if let Some(last) = this.config.recent_projects.first().cloned()
                    && Project::is_project(&last)
                {
                    this.open_project(last, cx);
                }
            }
        }
        // Developer hook: put the project's structures in the scene and open the
        // docking dialog, to smoke-test it in the real app (it opens during render).
        if std::env::var_os("OPENMOLS_OPEN_DOCK").is_some() {
            let ids: Vec<Id> = this
                .project
                .as_ref()
                .and_then(|p| p.structures().ok())
                .unwrap_or_default()
                .into_iter()
                .filter(|s| s.source.as_deref().and_then(crate::links::result_job).is_none())
                .map(|s| s.id)
                .take(4)
                .collect();
            for id in ids {
                let loaded = this.viewer.read(cx).entities().iter().any(|e| e.structure_id == Some(id));
                if !loaded {
                    let _ = this.add_structure_to_scene(id, cx);
                }
            }
            this.dock_request = Some(Default::default());
        }
        // Developer hook: run scripted tool calls (see tool_script.rs).
        if let Some(script) = std::env::var_os("OPENMOLS_TOOL_SCRIPT") {
            let log = std::env::var("OPENMOLS_TOOL_LOG").unwrap_or_else(|_| "tool-log.jsonl".into());
            let quit = std::env::var_os("OPENMOLS_TOOL_EXIT").is_some();
            this.run_tool_script(script.to_string_lossy().into_owned(), log, quit, cx);
        }
        // Developer hook: send a prompt on startup (scripted demos / smoke tests).
        // Deferred so the chat can read the fully constructed workspace.
        if let Ok(prompt) = std::env::var("OPENMOLS_PROMPT")
            && !prompt.trim().is_empty()
        {
            let chat = this.chat.clone();
            cx.spawn(async move |_, cx| {
                chat.update(cx, |c, cx| c.send_text(prompt, cx)).ok();
            })
            .detach();
        }
        this
    }

    // -------------------------------------------------------------- projects

    pub fn open_project(&mut self, root: PathBuf, cx: &mut Context<Self>) {
        if let Err(e) = self.try_open_project(root, cx) {
            self.status = Some(format!("{e:#}"));
        }
        cx.notify();
    }

    pub(crate) fn try_open_project(&mut self, root: PathBuf, cx: &mut Context<Self>) -> Result<()> {
        if self.project.as_ref().is_some_and(|p| p.root() == root) {
            return Ok(());
        }
        let project = Project::open(&root)?;
        self.set_project(project, cx);
        Ok(())
    }

    pub(crate) fn set_project(&mut self, project: Project, cx: &mut Context<Self>) {
        self.config.touch_recent(project.root().to_path_buf());
        let first = project.structures().ok().and_then(|s| s.first().map(|e| e.id));
        self.project = Some(project);
        self.assemblies.clear();
        self.running.clear();
        self.shown = None;
        self.restore_live_runs(cx);
        self.restore_cavity_results();
        self.restore_docking_results();
        self.restore_ensemble_results(cx);
        self.viewer.update(cx, |v, cx| v.clear(cx));
        self.centre_network = false;
        self.network.update(cx, |n, cx| n.clear(cx));
        self.refresh_networks(cx);
        if let Some(id) = first {
            self.load_structure(id, cx).ok();
        }
        let (conversation, messages) = self
            .project
            .as_ref()
            .and_then(|p| {
                let last = p.conversations().ok()?.pop()?;
                let messages = p
                    .messages(last.id)
                    .ok()?
                    .into_iter()
                    .filter_map(|v| serde_json::from_value(v).ok())
                    .collect();
                Some((Some(last.id), messages))
            })
            .unwrap_or_default();
        // The project's other chats, for the drawer's History button.
        let history: Vec<(project::Id, String, usize)> = self
            .project
            .as_ref()
            .and_then(|p| p.conversation_sizes().ok())
            .map(|v| v.into_iter().map(|(c, n)| (c.id, c.title, n)).collect())
            .unwrap_or_default();
        self.chat.update(cx, |c, cx| {
            c.show_conversation(conversation, messages, cx);
            c.set_history(history, cx);
        });
        cx.notify();
    }

    // -------------------------------------------------------------- networks

    /// Tell the Network tab which networks the project holds.
    pub(crate) fn refresh_networks(&mut self, cx: &mut Context<Self>) {
        let list: Vec<(Id, String)> = self
            .project
            .as_ref()
            .and_then(|p| p.networks().ok())
            .unwrap_or_default()
            .into_iter()
            .map(|n| (n.id, n.title))
            .collect();
        self.network.update(cx, |v, cx| v.set_networks(list, cx));
    }

    /// Show a stored network in the Network tab and bring the tab forward.
    pub(crate) fn show_network(&mut self, id: Id, selection: Option<Selection>, cx: &mut Context<Self>) {
        self.refresh_networks(cx);
        let Some(entry) = self.project.as_ref().and_then(|p| p.network(id).ok().flatten()) else {
            return;
        };
        match serde_json::from_value::<sources::string::Network>(entry.data) {
            Ok(net) => {
                self.network.update(cx, |v, cx| v.show(entry.id, entry.title, net, selection, cx));
                self.centre_network = true;
            }
            Err(e) => self.status = Some(format!("network {id} cannot be read: {e}")),
        }
        cx.notify();
    }

    fn close_project(&mut self, cx: &mut Context<Self>) {
        self.project = None;
        self.shown = None;
        self.cavities = None;
        self.docking = None;
        self.ensemble = None;
        self.viewer.update(cx, |v, cx| v.clear(cx));
        self.chat.update(cx, |c, cx| c.new_conversation(cx));
        cx.notify();
    }

    // ------------------------------------------------------------ structures

    /// Take a structure out of the project: out of the scene (undoable there),
    /// then its record and its file.
    pub fn remove_structure(&mut self, id: Id, cx: &mut Context<Self>) -> Result<String> {
        anyhow::ensure!(
            !self.loading.contains_key(&id) && !self.load_queue.iter().any(|(q, _)| *q == id),
            "it is still being read; remove it once it has loaded"
        );
        let project = self.project.as_ref().context("no project is open")?;
        let entry = project.structure(id)?.with_context(|| format!("no structure with id {id}"))?;
        self.viewer.update(cx, |v, cx| {
            let shown: Vec<usize> = v.entities().iter().enumerate().filter(|(_, e)| e.structure_id == Some(id)).map(|(i, _)| i).collect();
            for i in shown.into_iter().rev() {
                v.remove_entity(i, cx);
            }
        });
        let project = self.project.as_ref().context("no project is open")?;
        project.remove_structure(id)?;
        self.confirm_remove = None;
        cx.notify();
        Ok(format!("Removed {} from the project and deleted {}", entry.name, entry.file))
    }

    pub(crate) fn read_structure(&self, id: Id) -> Result<Structure> {
        let project = self.project.as_ref().context("no project is open")?;
        let entry = project
            .structure(id)?
            .with_context(|| format!("no structure with id {id}"))?;
        let mut structure = Structure::load(project.structure_path(&entry))?;
        structure.name = entry.name.clone();
        Ok(structure)
    }

    /// Read a project structure on a worker thread, then put it in the scene.
    ///
    /// Parsing is the slow part of opening a structure — seconds for a
    /// trajectory of a thousand frames, which is over a gigabyte of text —
    /// and on the UI thread that freezes the window. Only the finished
    /// structure comes back to be added, which takes milliseconds.
    /// Queued behind any read already in flight, so adding a folder of
    /// trajectories does not try to hold them all in memory at once.
    pub fn load_structure_async(&mut self, id: Id, replace: bool, cx: &mut Context<Self>) {
        if self.loading.contains_key(&id) || self.load_queue.iter().any(|(q, _)| *q == id) {
            return;
        }
        if self.loading.is_empty() {
            self.begin_structure_load(id, replace, cx);
        } else {
            self.load_queue.push((id, replace));
            cx.notify();
        }
    }

    fn begin_structure_load(&mut self, id: Id, replace: bool, cx: &mut Context<Self>) {
        let entry = match self
            .project
            .as_ref()
            .context("no project is open")
            .and_then(|p| p.structure(id))
        {
            Ok(Some(entry)) => entry,
            Ok(None) => {
                self.status = Some(format!("no structure with id {id}"));
                return;
            }
            Err(e) => {
                self.status = Some(format!("{e:#}"));
                return;
            }
        };
        let Some(project) = self.project.as_ref() else { return };
        let path = project.structure_path(&entry);
        let name = entry.name.clone();
        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        self.loading.insert(id, name.clone());
        self.status = Some(format!("Reading {name}{}…", describe_size(size)));
        cx.notify();

        let (tx, rx) = futures::channel::oneshot::channel();
        let thread_name = name.clone();
        std::thread::spawn(move || {
            let result = Structure::load(&path).map(|mut s| {
                s.name = thread_name;
                s
            });
            let _ = tx.send(result.map_err(|e| format!("{e:#}")));
        });

        cx.spawn(async move |this, cx| {
            let result = rx.await;
            this.update(cx, |ws, cx| {
                ws.loading.remove(&id);
                match result {
                    Ok(Ok(structure)) => {
                        let (atoms, frames) = (structure.atoms.len(), structure.frame_count());
                        let flat = crate::add_molecule::flat_note(&structure);
                        let added = ws.viewer.update(cx, |v, cx| {
                            if replace {
                                v.set_structure(structure, Some(id), cx);
                                None
                            } else {
                                Some(v.add_structure(structure, Some(id), cx))
                            }
                        });
                        let note = added.and_then(|index| ws.link_result(index, id, cx));
                        ws.status = note.or(flat).or_else(|| {
                            Some(match frames {
                                1 => format!("{name}: {atoms} atoms"),
                                n => format!("{name}: {atoms} atoms, {n} frames"),
                            })
                        });
                    }
                    Ok(Err(e)) => ws.status = Some(e),
                    Err(_) => ws.status = Some(format!("reading {name} was interrupted")),
                }
                if !ws.load_queue.is_empty() {
                    let (next, replace) = ws.load_queue.remove(0);
                    ws.begin_structure_load(next, replace, cx);
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// Replace the scene with one project structure.
    pub fn load_structure(&mut self, id: Id, cx: &mut Context<Self>) -> Result<()> {
        let structure = self.read_structure(id)?;
        self.viewer
            .update(cx, |v, cx| v.set_structure(structure, Some(id), cx));
        cx.notify();
        Ok(())
    }

    /// If the structure just added at `index` is a job's result and its
    /// receptor is in the scene, put it on the receptor and let it follow.
    /// Returns something worth telling the user, if anything.
    pub(crate) fn link_result(&mut self, index: usize, structure: Id, cx: &mut Context<Self>) -> Option<String> {
        let project = self.project.as_ref()?;
        let source = project.structure(structure).ok().flatten()?.source?;
        let job = project.job(links::result_job(&source)?).ok().flatten()?;
        let origin = links::origin(job.id, &job.tool, &job.params)?;
        let viewer = self.viewer.read(cx);
        let receptor = viewer
            .entities()
            .iter()
            .position(|e| e.name == origin.receptor)
            .or_else(|| {
                let wanted = origin.receptor_structure?;
                viewer.entities().iter().position(|e| e.structure_id == Some(wanted))
            })
            .filter(|&r| r != index);
        let Some(receptor) = receptor else {
            return Some(format!(
                "{} is not in the scene, so this result is not attached to anything. Add it, then use More ▾ → Attach to.",
                origin.receptor
            ));
        };
        let name = viewer.entities()[receptor].name.clone();
        self.viewer.update(cx, |v, cx| v.attach_result(index, receptor, origin.home, cx));
        if matches!(job.tool.as_str(), "frodock" | "rosetta" | "autodock") {
            let evidence = format!("{} job {}, placed on {name}", job.tool, origin.job);
            let placement = crate::placement::Placement::new(crate::placement::Source::Docked, evidence)
                .with_score("a ranked pose: shape and score only, no evidence a complex forms");
            self.viewer.update(cx, |v, cx| v.set_placement(index, placement, cx));
        }
        origin.assumed.then(|| {
            format!(
                "Job #{} did not record where {name} was; the result is placed as if it had not been moved then.",
                origin.job
            )
        })
    }

    /// Add a project structure to the scene; returns its entity index.
    pub fn add_structure_to_scene(&mut self, id: Id, cx: &mut Context<Self>) -> Result<usize> {
        let structure = self.read_structure(id)?;
        let index = self
            .viewer
            .update(cx, |v, cx| v.add_structure(structure, Some(id), cx));
        let source = self
            .project
            .as_ref()
            .and_then(|p| p.structure(id).ok().flatten())
            .and_then(|s| s.source);
        let placement = crate::placement::from_source(source.as_deref());
        self.viewer.update(cx, |v, cx| v.set_placement(index, placement, cx));
        let flat = crate::add_molecule::flat_note(&self.viewer.read(cx).entities()[index].structure);
        if let Some(note) = self.link_result(index, id, cx).or(flat) {
            self.status = Some(note);
        }
        cx.notify();
        Ok(index)
    }

    fn add_files(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        let Some(project) = &self.project else {
            if let Some(path) = paths.into_iter().next() {
                self.load_file_without_project(path, cx);
            }
            return;
        };
        let (mut one_each, mut several, mut notes) = (Vec::new(), Vec::new(), Vec::new());
        for path in paths {
            match crate::add_molecule::import_file(project, &path) {
                Ok((entries, None)) => one_each.extend(entries.iter().map(|e| e.id)),
                Ok((entries, Some(note))) => {
                    several.extend(entries.iter().map(|e| e.id));
                    notes.push(note);
                }
                Err(e) => self.status = Some(format!("{e:#}")),
            }
        }
        for id in one_each {
            self.load_structure_async(id, false, cx);
        }
        // Records from one SDF are small; added here, their summary stays on screen.
        for id in several {
            if let Err(e) = self.add_structure_to_scene(id, cx) {
                notes.push(format!("{e:#}"));
            }
        }
        if !notes.is_empty() {
            self.status = Some(notes.join(" · "));
        }
        cx.notify();
    }

    fn load_file_without_project(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        match Structure::load(&path) {
            Ok(s) => {
                let flat = crate::add_molecule::flat_note(&s);
                self.viewer.update(cx, |v, cx| {
                    v.add_structure(s, None, cx);
                });
                self.status = Some(
                    flat.unwrap_or_else(|| "Opened without a project: create a project to keep it".into()),
                );
            }
            Err(e) => self.status = Some(format!("{e:#}")),
        }
        cx.notify();
    }

    pub(crate) fn prompt_add_structure(&mut self, cx: &mut Context<Self>) {
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: true,
            prompt: Some("Add structures".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = paths.await {
                this.update(cx, |this, cx| this.add_files(paths, cx)).ok();
            }
        })
        .detach();
    }

    /// Add every structure file in a folder.
    ///
    /// Windows' dialog shows either files or folders, never both, so picking
    /// a folder of structures needs its own action.
    fn prompt_add_folder(&mut self, cx: &mut Context<Self>) {
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Add every structure in this folder".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = paths.await
                && let Some(folder) = paths.into_iter().next()
            {
                this.update(cx, |this, cx| this.add_folder(folder, cx)).ok();
            }
        })
        .detach();
    }

    fn add_folder(&mut self, folder: PathBuf, cx: &mut Context<Self>) {
        let Ok(entries) = std::fs::read_dir(&folder) else {
            self.status = Some(format!("Could not read {}", folder.display()));
            cx.notify();
            return;
        };
        let mut files: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.is_file() && is_structure_file(p))
            .collect();
        files.sort();
        if files.is_empty() {
            self.status = Some(format!(
                "No .pdb, .cif, .sdf or .mol files in {}",
                folder.display()
            ));
            cx.notify();
            return;
        }
        let count = files.len();
        self.add_files(files, cx);
        self.status = Some(format!("Added {count} structure file(s) from {}", folder.display()));
        cx.notify();
    }

    /// Write an entity's posed coordinates into the project as a new structure.
    pub fn export_pose(&mut self, index: usize, cx: &mut Context<Self>) -> Result<String> {
        let project = self.project.as_ref().context("no project is open")?;
        let (name, source_id, text) = {
            let viewer = self.viewer.read(cx);
            let entity = viewer.entities().get(index).context("no such entity")?;
            (
                entity.name.clone(),
                entity.structure_id,
                entity.placement.remarks() + &molecule::write_pdb(&entity.structure, entity.transform, |_| true),
            )
        };
        // What the exported file holds, not only where it was put: a pose
        // leaving the project is the copy most likely to be read by someone
        // with no access to the project at all.
        let about = source_id.and_then(|id| project.structure_metadata(id).ok().flatten());
        let text = match &about {
            Some(about) => about.remarks() + &text,
            None => text,
        };
        let slug: String = name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let entry = project.add_structure_bytes(
            &format!("{slug}_pose.pdb"),
            text.as_bytes(),
            &format!("{name} (posed)"),
            Some(&format!("pose:{name}")),
        )?;
        // The pose is a new structure, and what it is depends on what it was
        // made from: the exported copy of a measured structure is still a
        // model the moment it has been moved.
        let mut posed = about.unwrap_or_default();
        posed.kind = project::Kind::Derived;
        posed.title = format!("{name}, as posed in the scene");
        self.remember_metadata(entry.id, &posed);
        cx.notify();
        Ok(format!("exported {name} as structure id={} ({})", entry.id, entry.file))
    }

    // ----------------------------------------------------------------- views

    pub fn save_view(&mut self, name: &str, cx: &mut Context<Self>) -> Result<()> {
        let project = self.project.as_ref().context("no project is open")?;
        let viewer = self.viewer.read(cx);
        anyhow::ensure!(!viewer.entities().is_empty(), "the scene is empty");
        project.save_view(name, viewer.structure_id(), &tools::view_state_json(&viewer.view_state()))?;
        cx.notify();
        Ok(())
    }

    pub fn apply_view(&mut self, view: ViewEntry, cx: &mut Context<Self>) -> Result<()> {
        let mut state: ViewState = serde_json::from_value(view.state).context("view state is invalid")?;
        if state.entities.is_empty() {
            // Legacy single-structure view.
            state.entities.push(EntityState {
                name: String::new(),
                structure_id: view.structure_id,
                transform: glam::Mat4::IDENTITY,
                components: std::mem::take(&mut state.components),
                selection: std::mem::take(&mut state.selection),
                frame: 0,
                visible: true,
                link: None,
                placement: crate::placement::Placement::file(),
            });
        }
        let mut loaded = Vec::new();
        let mut missing = 0;
        for entity in &state.entities {
            let id = entity.structure_id.context("view references a structure outside the project")?;
            let removed = self.project.as_ref().is_some_and(|p| p.structure(id).ok().flatten().is_none());
            if removed {
                // Taken out of the project since the view was saved.
                missing += 1;
                continue;
            }
            loaded.push((self.read_structure(id)?, id, entity.clone()));
        }
        anyhow::ensure!(!loaded.is_empty(), "every structure in this view has been removed from the project");
        if missing > 0 {
            self.status = Some(format!(
                "Opened view '{}' without {missing} structure(s) removed from the project since it was saved",
                view.name
            ));
        }
        self.viewer.update(cx, |v, cx| {
            v.clear(cx);
            for (structure, id, entity) in loaded {
                let index = v.add_structure(structure, Some(id), cx);
                let mut entity = entity;
                if entity.name.is_empty() {
                    entity.name = v.entities()[index].name.clone();
                }
                v.apply_entity_state(index, &entity, cx);
            }
            v.set_active_index(state.active);
            v.set_annotations(state.annotations.clone(), cx);
            v.set_annotation_hidden(state.annotation_hidden.clone(), cx);
            v.set_camera(state.camera, cx);
        });
        cx.notify();
        Ok(())
    }

    fn quick_save_view(&mut self, cx: &mut Context<Self>) {
        let count = self
            .project
            .as_ref()
            .and_then(|p| p.views().ok())
            .map(|v| v.len())
            .unwrap_or(0);
        if let Err(e) = self.save_view(&format!("View {}", count + 1), cx) {
            self.status = Some(format!("{e:#}"));
        }
        cx.notify();
    }

    fn apply_preset(&mut self, preset: &str, cx: &mut Context<Self>) {
        let Some(structure) = self.viewer.read(cx).structure().cloned() else { return };
        let ligand = Component::new(Target::Ligand, Representation::BallAndStick, Coloring::Element);
        let polymer = |r, c| Component::new(Target::Polymer, r, c);
        let mut components = match preset {
            "surface" => vec![polymer(Representation::GaussianSurface, Coloring::Chain), ligand],
            "cartoon+surface" => vec![
                polymer(Representation::Cartoon, Coloring::Chain),
                polymer(Representation::GaussianSurface, Coloring::Chain),
                ligand,
            ],
            "secondary" => vec![polymer(Representation::Cartoon, Coloring::Secondary), ligand],
            "ball" => vec![Component::new(Target::All, Representation::BallAndStick, Coloring::Element)],
            "spacefill" => vec![Component::new(Target::All, Representation::Spacefill, Coloring::Element)],
            "backbone" => vec![polymer(Representation::Backbone, Coloring::Chain), ligand],
            _ => render::default_preset(&structure),
        };
        let viewer = self.viewer.read(cx);
        if viewer.water_visible() {
            components.push(Component::new(Target::Water, Representation::BallAndStick, Coloring::Element));
        }
        if !viewer.selection().is_empty() {
            components.push(Component::new(Target::Selection, Representation::BallAndStick, Coloring::Element));
        }
        self.viewer.update(cx, |v, cx| v.set_components(components, cx));
    }

    // ---------------------------------------------------------------- render

    /// The objects in the scene, each followed by what is attached to it.
    /// What a structure is, under its row in the Project tab: the title the
    /// source gave it, where it came from, every fact kept about it, and why
    /// it is in the project. A structure whose coordinates are a model says so
    /// in amber, because that is the thing most easily forgotten about a file
    /// that looks exactly like a measured one.
    fn render_about(about: &project::Metadata, entry: &project::StructureEntry) -> gpui::Div {
        let mut block = div().flex().flex_col().gap_1().mx_2().mb_1().px_2().py_1().rounded_md().bg(rgb(0x23262e));
        if !about.title.is_empty() && about.title != entry.name {
            block = block.child(div().text_xs().text_color(rgb(0xe8eefc)).child(about.title.clone()));
        }
        let mut line = div().flex().gap_1().items_center().child(
            div().text_xs().text_color(muted()).child(about.kind.label()),
        );
        if !about.kind.is_measured() {
            line = line.child(
                div()
                    .text_xs()
                    .px_1()
                    .rounded_sm()
                    .bg(rgb(0x3a3220))
                    .text_color(rgb(0xd8a657))
                    .child("model, not an observation"),
            );
        }
        block = block.child(line);
        if let Some(origin) = &about.origin {
            let described = origin.describe();
            if !described.is_empty() {
                block = block.child(div().text_xs().text_color(muted()).child(format!("from {described}")));
            }
        }
        for fact in &about.facts {
            block = block.child(div().text_xs().text_color(muted()).child(format!("{}: {}", fact.label, fact.value)));
        }
        block = block.child(div().text_xs().text_color(muted()).child(format!("file: {}", entry.file)));
        block.child(if about.purpose.is_empty() {
            div()
                .text_xs()
                .text_color(rgb(0x8a8f98))
                .child("Why it is here: not recorded. Tell the assistant, and it will keep it with the structure.")
        } else {
            div().text_xs().text_color(rgb(0xcfd6e4)).child(format!("Why it is here: {}", about.purpose))
        })
    }

    fn render_scene_section(&mut self, cx: &mut Context<Self>) -> gpui::Div {
        let viewer = self.viewer.read(cx);
        let active = viewer.active_index();
        let count = viewer.entities().len();
        let mut scene = section_body();
        if count > 1 {
            let show_all = |id: &'static str, label: &'static str, visible: bool| {
                Button::new(id)
                    .icon(if visible { IconName::Eye } else { IconName::EyeOff })
                    .label(label)
                    .ghost()
                    .xsmall()
                    .tooltip(if visible { "Show every object" } else { "Hide every object" })
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.viewer.update(cx, |v, cx| {
                            for j in 0..v.entities().len() {
                                v.set_visible(j, visible, cx);
                            }
                        });
                    }))
            };
            scene = scene.child(
                div()
                    .flex()
                    .gap_1()
                    .child(show_all("show-all", "Show all", true))
                    .child(show_all("hide-all", "Hide all", false)),
            );
        }

        // Roots in scene order, each followed by its followers, indented.
        fn add(viewer: &Viewer, i: usize, depth: usize, order: &mut Vec<(usize, usize)>) {
            if order.iter().any(|&(j, _)| j == i) {
                return;
            }
            order.push((i, depth));
            for j in 0..viewer.entities().len() {
                if viewer.leader_of(j) == Some(i) {
                    add(viewer, j, depth + 1, order);
                }
            }
        }
        let mut order = Vec::new();
        for i in 0..count {
            if viewer.leader_of(i).is_none() {
                add(viewer, i, 0, &mut order);
            }
        }
        // Anything a damaged view left in a loop is still listed.
        for i in 0..count {
            add(viewer, i, 0, &mut order);
        }

        for (i, depth) in order {
            let e = &viewer.entities()[i];
            let is_active = Some(i) == active;
            let visible = e.visible;
            let row = div()
                .flex()
                .items_center()
                .gap_1()
                .pl(px(14.0 * depth.min(4) as f32))
                .when(depth > 0, |d| d.child(div().text_xs().text_color(muted()).child("↳")))
                .child(
                    // The eye: click to show or hide, shift-click to show only this one.
                    Button::new(("vis", i))
                        .icon(if visible { IconName::Eye } else { IconName::EyeOff })
                        .ghost()
                        .xsmall()
                        .tooltip(if visible { "Hide (shift-click: show only this)" } else { "Show (shift-click: show only this)" })
                        .on_click(cx.listener(move |this, event: &ClickEvent, _, cx| {
                            let solo = event.modifiers().shift;
                            this.viewer.update(cx, |v, cx| {
                                if solo {
                                    for j in 0..v.entities().len() {
                                        v.set_visible(j, j == i, cx);
                                    }
                                } else {
                                    v.set_visible(i, !visible, cx);
                                }
                            });
                        })),
                )
                .child(div().flex_1().min_w_0().when(!visible, |d| d.opacity(0.45)).child(
                    list_row(("entity", i), e.name.clone(), is_active).on_click(cx.listener(move |this, _, _, cx| {
                        this.bar_menu = None;
                        this.viewer.update(cx, |v, cx| v.set_active(i, cx));
                    })),
                ))
                .when(viewer.is_offset(i), |d| d.child(div().text_xs().text_color(rgb(0xd8a657)).child("moved")))
                .child(
                    Button::new(("remove-entity", i))
                        .label("×")
                        .ghost()
                        .xsmall()
                        .tooltip("Remove from the scene (Ctrl+Z brings it back; the project keeps its file)")
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.bar_menu = None;
                            this.viewer.update(cx, |v, cx| v.remove_entity(i, cx));
                        })),
                );
            scene = scene.child(row);
        }
        scene.child(div().text_xs().text_color(muted()).child(
            "Click an object to select it: its actions are in the bar under the 3D view. \
             Indented objects move with the one above.",
        ))
    }

    fn render_left(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let tab = self.config.left_tab;
        let mut panel = div()
            .id("left-drawer")
            .flex()
            .flex_col()
            .gap_2()
            .flex_1()
            .h_full()
            .min_w_0()
            .p_2()
            .overflow_y_scroll();

        // Project.
        let mut project_section = section_body();
        match &self.project {
            _ if tab != LeftTab::Project => {}
            Some(project) => {
                project_section = project_section
                    .child(div().text_base().font_weight(FontWeight::SEMIBOLD).child(project.name()))
                    .child(
                        div()
                            .text_xs()
                            .text_color(muted())
                            .child(project.root().display().to_string()),
                    )
                    .child(
                        div()
                            .flex()
                            .gap_1()
                            .child(
                                Button::new("switch-project")
                                    .label("Switch…")
                                    .tooltip("Open a recent project or another folder (Ctrl+O)")
                                    .small()
                                    .on_click(cx.listener(|this, _, window, cx| this.open_project_picker(false, window, cx))),
                            )
                            .child(
                                Button::new("new-project")
                                    .label("New…")
                                    .tooltip("Create another project (Ctrl+N)")
                                    .small()
                                    .on_click(cx.listener(|this, _, window, cx| this.open_project_picker(true, window, cx))),
                            )
                            .child(
                                Button::new("close-project")
                                    .label("Close").tooltip("Close this project; its files stay on disk")
                                    .small()
                                    .on_click(cx.listener(|this, _, _, cx| this.close_project(cx))),
                            ),
                    );
            }
            None => {
                project_section = project_section
                    .child(div().text_sm().child("No project open"))
                    .child(div().text_xs().text_color(muted()).child(
                        "A project is a folder that keeps your structures, jobs, results and chats together.",
                    ))
                    .child(
                        div()
                            .flex()
                            .gap_1()
                            .child(
                                Button::new("create-project")
                                    .label("New project…")
                                    .tooltip("Create a project (Ctrl+N)")
                                    .primary()
                                    .small()
                                    .on_click(cx.listener(|this, _, window, cx| this.open_project_picker(true, window, cx))),
                            )
                            .child(
                                Button::new("open-project")
                                    .label("Open…")
                                    .tooltip("Open a recent project or a project folder (Ctrl+O)")
                                    .small()
                                    .on_click(cx.listener(|this, _, window, cx| this.open_project_picker(false, window, cx))),
                            ),
                    );
                for (i, entry) in self
                    .recent_list()
                    .into_iter()
                    .filter(|r| r.exists)
                    .take(5)
                    .enumerate()
                {
                    if i == 0 {
                        project_section = project_section.child(div().pt_2().text_xs().text_color(muted()).child("Recent"));
                    }
                    let path = entry.path.clone();
                    let tip = SharedString::from(entry.path.display().to_string());
                    project_section = project_section.child(
                        list_row(("recent", i), entry.name, false)
                            .tooltip(move |window, cx| gpui_component::tooltip::Tooltip::new(tip.clone()).build(window, cx))
                            .on_click(cx.listener(move |this, _, _, cx| this.open_project(path.clone(), cx))),
                    );
                }
            }
        }
        if matches!(tab, LeftTab::Project | LeftTab::Scene) {
            panel = panel.child(
                Button::new("add-molecule")
                    .label("+ Add molecule…")
                    .primary()
                    .small()
                    .tooltip("From SMILES, or from an SDF, MOL, CIF or PDB file")
                    .on_click(cx.listener(|this, _, window, cx| this.open_add_molecule(window, cx))),
            );
        }
        if tab == LeftTab::Project {
            panel = panel.child(project_section);
            // Only where there is nothing yet to work on: before a project is
            // open, or while it holds no structures.
            let empty = self.project.as_ref().is_none_or(|p| p.structures().map(|s| s.is_empty()).unwrap_or(true));
            if empty {
                panel = panel.child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .pt_2()
                        .child(div().flex_1().text_xs().text_color(muted()).child("New here? Try 1HSG, ready to dock."))
                        .child(
                            Button::new("load-example")
                                .label("Load example")
                                .tooltip(
                                    "HIV-1 protease with its inhibitor indinavir (1HSG), split into receptor and ligand with a search box. \
                                     Creates a project if none is open.",
                                )
                                .ghost()
                                .small()
                                .on_click(cx.listener(|this, _, _, cx| this.load_example(cx))),
                        ),
                );
            }
        }

        if let (LeftTab::Project, Some(project)) = (tab, &self.project) {
            // Structures: click adds to the scene, shift-click replaces it.
            let in_scene: Vec<Id> = self
                .viewer
                .read(cx)
                .entities()
                .iter()
                .filter_map(|e| e.structure_id)
                .collect();
            let mut structures = section_body();
            for entry in project.structures().unwrap_or_default() {
                let id = entry.id;
                let about = project.structure_metadata(id).ok().flatten().unwrap_or_default();
                let label = if self.loading.contains_key(&id) {
                    format!("{}  ·  reading…", entry.name)
                } else if self.load_queue.iter().any(|(q, _)| *q == id) {
                    format!("{}  ·  queued", entry.name)
                } else {
                    format!("{}  ·  {}", entry.name, about.kind.label())
                };
                if self.confirm_remove == Some(id) {
                    structures = structures.child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .px_2()
                            .py_1()
                            .rounded_md()
                            .bg(rgb(0x3a2326))
                            .child(div().text_sm().child(format!("Remove {}?", entry.name)))
                            .child(div().text_xs().text_color(muted()).child(format!(
                                "Deletes {} from the project folder and takes it out of the scene.",
                                entry.file
                            )))
                            .child(
                                div()
                                    .flex()
                                    .gap_1()
                                    .child(
                                        Button::new(("remove-structure-yes", id as usize))
                                            .label("Remove")
                                            .danger()
                                            .small()
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.status = Some(match this.remove_structure(id, cx) {
                                                    Ok(done) => done,
                                                    Err(e) => format!("Could not remove it: {e:#}"),
                                                });
                                                this.confirm_remove = None;
                                                cx.notify();
                                            })),
                                    )
                                    .child(
                                        Button::new(("remove-structure-no", id as usize))
                                            .label("Cancel")
                                            .small()
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.confirm_remove = None;
                                                cx.notify();
                                            })),
                                    ),
                            ),
                    );
                    continue;
                }
                structures = structures.child(
                    div()
                        .flex()
                        .items_center()
                        .child(
                            list_row(("structure", id as usize), label, in_scene.contains(&id))
                                .flex_1()
                                .min_w_0()
                                .on_click(cx.listener(move |this, event: &ClickEvent, _, cx| {
                                    // Off the UI thread: a trajectory takes seconds to parse.
                                    this.load_structure_async(id, event.modifiers().shift, cx);
                                })),
                        )
                        .child(
                            Button::new(("about-structure", id as usize))
                                .label("i")
                                .ghost()
                                .xsmall()
                                .tooltip("What this is, where it came from, and why it is in the project")
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.about_open = (this.about_open != Some(id)).then_some(id);
                                    cx.notify();
                                })),
                        )
                        .child(
                            Button::new(("remove-structure", id as usize))
                                .label("×")
                                .ghost()
                                .xsmall()
                                .tooltip("Remove from the project (asks first)")
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.confirm_remove = Some(id);
                                    cx.notify();
                                })),
                        ),
                );
                if self.about_open == Some(id) {
                    structures = structures.child(Self::render_about(&about, &entry));
                }
            }
            structures = structures
                .child(
                    div()
                        .flex()
                        .gap_1()
                        .child(
                            Button::new("add-structure")
                                .label("Add files…").tooltip("Copy structure files into the project and add them to the scene")
                                .small()
                                .on_click(cx.listener(|this, _, _, cx| this.prompt_add_structure(cx))),
                        )
                        .child(
                            Button::new("add-folder")
                                .label("Add folder…").tooltip("Add every structure file in a folder")
                                .small()
                                .on_click(cx.listener(|this, _, _, cx| this.prompt_add_folder(cx))),
                        ),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(muted())
                        .child("Click a row to add it to the scene, shift-click to replace."),
                );
            panel = panel.child(heading("Structures")).child(structures);
        }

        if tab == LeftTab::Scene {
            if self.viewer.read(cx).entities().is_empty() {
                panel = panel.child(div().text_xs().text_color(muted()).child("The scene is empty. Add a molecule above, or click a structure in the Project tab."));
            } else {
                let scene = self.render_scene_section(cx);
                panel = panel.child(scene);
            }
        }

        if tab == LeftTab::Measure {
            let measure = self.render_measure_tab(cx);
            panel = panel.child(measure);
        }

        if tab == LeftTab::Build {
            let build = self.render_build_tab(cx);
            panel = panel.child(build);
        }

        if tab == LeftTab::Jobs {
            if self.project.is_none() {
                panel = panel.child(div().text_xs().text_color(muted()).child("Open a project to run jobs."));
            } else {
                let jobs = self.render_jobs_section(cx);
                panel = panel.child(jobs);
            }
        }

        if tab == LeftTab::Results && self.project.is_some() {
            let mut any = false;
            if let Some(controls) = self.render_result_controls(cx) {
                panel = panel.child(controls);
            }
            if let Some(cavities) = self.render_cavities_section(cx) {
                panel = panel.child(cavities);
                any = true;
            }
            if let Some(ensemble) = self.render_ensemble_section(cx) {
                panel = panel.child(ensemble);
                any = true;
            }
            if let Some(docking) = self.render_docking_section(cx) {
                panel = panel.child(docking);
                any = true;
            }
            if !any {
                panel = panel.child(div().text_xs().text_color(muted()).child("No results yet. Run a job from the Jobs tab."));
            }
        }

        if let (LeftTab::Views, Some(project)) = (tab, &self.project) {
            // Views.
            let mut views = section_body();
            for view in project.views().unwrap_or_default() {
                let id = view.id;
                views = views.child(
                    div()
                        .flex()
                        .items_center()
                        .child(div().flex_1().child(list_row(("view", id as usize), view.name.clone(), false).on_click(
                            cx.listener(move |this, _, _, cx| {
                                if let Err(e) = this.apply_view(view.clone(), cx) {
                                    this.status = Some(format!("{e:#}"));
                                    cx.notify();
                                }
                            }),
                        )))
                        .child(
                            Button::new(("delete-view", id as usize))
                                .label("×").tooltip("Delete this saved view")
                                .ghost()
                                .xsmall()
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if let Some(p) = &this.project {
                                        p.delete_view(id).ok();
                                    }
                                    cx.notify();
                                })),
                        ),
                );
            }
            views = views.child(
                Button::new("save-view")
                    .label("Save current view").tooltip("Remember the camera, objects, styles and measurements")
                    .small()
                    .on_click(cx.listener(|this, _, _, cx| this.quick_save_view(cx))),
            );
            panel = panel.child(views);

            let notes = project.notes().unwrap_or_default();
            if !notes.is_empty() {
                let mut section_notes = section_body();
                for note in notes.iter().rev().take(8) {
                    section_notes = section_notes.child(
                        div()
                            .flex()
                            .flex_col()
                            .child(div().text_sm().child(note.title.clone()))
                            .child(div().text_xs().text_color(muted()).child(note.body.chars().take(140).collect::<String>())),
                    );
                }
                panel = panel.child(heading("Notes")).child(section_notes);
            }
        }

        // Representation of the active entity.
        let viewer = self.viewer.read(cx);
        if tab == LeftTab::Scene && viewer.structure().is_some() {
            let mut scene = section_body();
            let presets = [
                ("default", "Default"),
                ("cartoon+surface", "Cartoon + surface"),
                ("surface", "Surface"),
                ("secondary", "Sec. structure"),
                ("ball", "Ball & stick"),
                ("spacefill", "Spacefill"),
                ("backbone", "Backbone"),
            ];
            let mut row = div().flex().flex_wrap().gap_1();
            for (key, label) in presets {
                row = row.child(
                    Button::new(SharedString::from(format!("preset-{key}")))
                        .label(label)
                        .tooltip("Redraw the selected object in this style")
                        .xsmall()
                        .on_click(cx.listener(move |this, _, _, cx| this.apply_preset(key, cx))),
                );
            }
            scene = scene.child(row);
            for (i, c) in viewer.components().iter().enumerate() {
                scene = scene.child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_xs()
                        .child(format!("{} · {} · {}", c.target.label(), c.representation.label(), c.coloring.label()))
                        .child(
                            Button::new(("remove-component", i))
                                .label("×")
                                .tooltip("Stop drawing this layer")
                                .ghost()
                                .xsmall()
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.viewer.update(cx, |v, cx| v.remove_component(i, cx));
                                })),
                        ),
                );
            }
            let water = viewer.water_visible();
            scene = scene.child(
                div()
                    .flex()
                    .gap_1()
                    .child({
                        let b = Button::new("water").label("Show water").tooltip("Draw the selected object's water molecules").small().on_click(cx.listener(move |this, _, _, cx| {
                            this.viewer.update(cx, |v, cx| v.set_water_visible(!water, cx));
                        }));
                        if water { b.primary() } else { b }
                    })
                    .child(
                        Button::new("reset-view")
                            .label("Fit all")
                            .tooltip("Move the camera to show everything (Home)")
                            .small()
                            .on_click(cx.listener(|this, _, _, cx| this.viewer.update(cx, |v, cx| v.reset_view(cx)))),
                    )
                    .when(!viewer.selection().is_empty(), |el| {
                        el.child(
                            Button::new("clear-selection")
                                .label("Clear selection")
                                .tooltip("Deselect the atoms of the selected object")
                                .small()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.viewer.update(cx, |v, cx| v.set_selection(Vec::new(), cx));
                                })),
                        )
                    }),
            );
            panel = panel.child(heading("Representation (active)")).child(scene);
        }

        let status = self
            .status
            .clone()
            .map(|s| div().p_2().border_t_1().border_color(rgb(0x2a2d35)).text_xs().text_color(rgb(0xc9ccd3)).child(s));

        // Rail: one button per panel; a dot marks running jobs and results.
        let running = !self.running.is_empty();
        let has_results = self.cavities.is_some() || self.docking.is_some() || self.ensemble.is_some();
        let mut rail = div()
            .flex()
            .flex_col()
            .gap_1()
            .w(px(56.0))
            .flex_none()
            .h_full()
            .p_1()
            .bg(rgb(0x14161a))
            .border_r_1()
            .border_color(rgb(0x2a2d35));
        for t in LeftTab::ALL {
            let dot = match t {
                LeftTab::Jobs if running => Some(0x8fb8de),
                LeftTab::Results if has_results => Some(0x7fd18b),
                _ => None,
            };
            rail = rail.child(
                div()
                    .id(SharedString::from(format!("rail-{}", t.label())))
                    .flex()
                    .items_center()
                    .justify_center()
                    .gap_1()
                    .py_1()
                    .rounded_md()
                    .text_xs()
                    .cursor_pointer()
                    .when(t == tab, |d| d.bg(rgb(0x24324d)).text_color(rgb(0xe8eefc)))
                    .when(t != tab, |d| d.hover(|s| s.bg(rgb(0x2c3039))))
                    .child(t.label())
                    .children(dot.map(|c| div().size(px(5.0)).rounded_full().bg(rgb(c))))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.config.left_tab = t;
                        this.config.save();
                        cx.notify();
                    })),
            );
        }

        div()
            .flex()
            .size_full()
            .bg(rgb(0x181a1f))
            .border_r_1()
            .border_color(rgb(0x2a2d35))
            .child(rail)
            .child(div().flex().flex_col().flex_1().min_w_0().h_full().child(panel).children(status))
    }
}

impl Render for Workspace {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Filter text set while a job finished: an input can only be written
        // where a Window is in hand, which is here.
        if let Some(text) = self.pending_filter_text.take() {
            self.pocket_filter
                .update(cx, |input, cx| input.set_value(text, window, cx));
        }
        if let Some(request) = self.dock_request.take() {
            self.open_dock_proteins(Some(request), window, cx);
        }
        let title = match &self.project {
            Some(p) => format!("{} — openmols", p.name()),
            None => "openmols".to_string(),
        };
        if title != self.window_title {
            window.set_window_title(&title);
            self.window_title = title;
        }
        let toggle = |id: &'static str, label: &'static str, tip: &'static str| {
            Button::new(id).label(label).tooltip(tip).ghost().xsmall()
        };
        let has_networks = self.network.read(cx).has_networks();
        if !has_networks {
            self.centre_network = false;
        }
        let tab = |id: &'static str, label: &'static str, tip: &'static str, on: bool| {
            use gpui_component::Selectable as _;
            Button::new(id).label(label).tooltip(tip).ghost().xsmall().selected(on)
        };
        let centre_tabs = has_networks.then(|| {
            div()
                .flex()
                .gap_1()
                .child(tab("centre-3d", "3D", "The 3D view", !self.centre_network).on_click(cx.listener(|this, _, _, cx| {
                    this.centre_network = false;
                    cx.notify();
                })))
                .child(tab("centre-network", "Network", "Interaction networks from STRING", self.centre_network).on_click(
                    cx.listener(|this, _, _, cx| {
                        if this.network.read(cx).current_id().is_none()
                            && let Some(latest) = this.project.as_ref().and_then(|p| p.latest_network().ok().flatten())
                        {
                            this.show_network(latest.id, None, cx);
                        }
                        this.centre_network = true;
                        cx.notify();
                    }),
                ))
        });
        let toolbar = div()
            .absolute()
            .top_2()
            .left_2()
            .right_2()
            .flex()
            .justify_between()
            .child(
                div()
                    .occlude()
                    .flex()
                    .gap_2()
                    .child(
                        toggle(
                            "toggle-left",
                            if self.left_open { "◀ Hide panel" } else { "▶ Show panel" },
                            "The left panel: project, scene, jobs, results, measure and views",
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.left_open = !this.left_open;
                            cx.notify();
                        })),
                    )
                    .children(centre_tabs),
            )
            .child(
                div()
                    .occlude()
                    .flex()
                    .gap_1()
                    .child(toggle("fit-all", "Fit all", "Move the camera to show everything (Home)").on_click(
                        cx.listener(|this, _, _, cx| this.viewer.update(cx, |v, cx| v.reset_view(cx))),
                    ))
                    .child(toggle("open-help", "?", "Mouse and keyboard controls").on_click(cx.listener(
                        |this, _, _, cx| {
                            this.help_open = !this.help_open;
                            cx.notify();
                        },
                    )))
                    .child(toggle("open-settings", "⚙ Settings", "Assistant providers, tools and general settings").on_click(
                        cx.listener(|this, _, window, cx| {
                            this.open_settings(crate::settings::Tab::Llm, window, cx);
                        }),
                    ))
                    .child(
                        toggle(
                            "toggle-right",
                            if self.right_open { "Assistant ▶" } else { "◀ Assistant" },
                            "Show or hide the assistant",
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.right_open = !this.right_open;
                            cx.notify();
                        })),
                    ),
            );
        let help = (self.help_open && !self.centre_network).then(|| div().absolute().top_10().right_2().child(self.render_help(cx)));
        let action_bar = self
            .render_action_bar(cx)
            .filter(|_| !self.centre_network)
            .map(|bar| div().absolute().bottom_3().left_2().right_2().flex().justify_center().child(bar));
        // The 3D view stays mounted under the Network tab, so switching back is instant.
        let network = self
            .centre_network
            .then(|| div().absolute().inset_0().pt_10().bg(rgb(0x14161a)).occlude().child(self.network.clone()));

        let left = resizable_panel()
            .size(px(LEFT_WIDTH))
            .size_range(px(SIDE_MIN)..px(SIDE_MAX))
            .visible(self.left_open)
            .child(
                div()
                    .size_full()
                    .bg(rgb(0x181a1f))
                    .border_r_1()
                    .border_color(rgb(0x2a2d35))
                    .child(self.render_left(cx)),
            );

        let welcome = (self.project.is_none() && !self.centre_network && self.viewer.read(cx).entities().is_empty())
            .then(|| self.render_welcome(cx).into_any_element());

        let centre = resizable_panel().child(
            div()
                .relative()
                .size_full()
                .child(self.viewer.clone())
                .children(network)
                .children(welcome)
                .child(toolbar)
                .children(action_bar)
                .children(help),
        );

        let right = resizable_panel()
            .size(px(RIGHT_WIDTH))
            .size_range(px(SIDE_MIN)..px(SIDE_MAX))
            .visible(self.right_open)
            .child(
                div()
                    .size_full()
                    .bg(rgb(0x181a1f))
                    .border_l_1()
                    .border_color(rgb(0x2a2d35))
                    .child(self.chat.clone()),
            );

        div()
            .id("workspace")
            .size_full()
            .bg(rgb(0x131418))
            .text_color(rgb(0xc9ccd3))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                // A project folder dropped on the window opens it.
                match paths.paths() {
                    [one] if Project::is_project(one) => this.open_project(one.clone(), cx),
                    many => this.add_files(many.to_vec(), cx),
                }
            }))
            .on_action(cx.listener(|this, _: &crate::project_picker::NewProject, window, cx| {
                this.open_project_picker(true, window, cx)
            }))
            .on_action(cx.listener(|this, _: &crate::project_picker::OpenProject, window, cx| {
                this.open_project_picker(false, window, cx)
            }))
            .child(
                h_resizable("columns")
                    .with_state(&self.layout)
                    .child(left)
                    .child(centre)
                    .child(right),
            )
            .children(gpui_component::Root::render_dialog_layer(window, cx))
    }
}
