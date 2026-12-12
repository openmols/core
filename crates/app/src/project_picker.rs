//! Starting work: create a project, open one, or go back to a recent one.
//!
//! One dialog serves the Project tab, the welcome card in the empty viewport
//! and the Ctrl+N / Ctrl+O shortcuts, so the way in is the same everywhere.

use crate::workspace::{Workspace, muted};
use anyhow::Result;
use gpui::{
    AppContext, Context, Entity, FontWeight, IntoElement, ParentElement, PathPromptOptions, Render, SharedString,
    Styled, Subscription, WeakEntity, Window, div, prelude::*, px, rgb,
};
use gpui_component::{
    Sizable, WindowExt as _,
    button::{Button, ButtonVariants},
    input::{Input, InputEvent, InputState},
};
use project::Project;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

gpui::actions!(openmols, [NewProject, OpenProject]);

/// A project from the recent list, described for display.
#[derive(Clone)]
pub(crate) struct RecentProject {
    pub path: PathBuf,
    pub name: String,
    pub modified: Option<SystemTime>,
    /// The folder still holds a project.
    pub exists: bool,
}

pub(crate) fn recent_projects(paths: &[PathBuf]) -> Vec<RecentProject> {
    paths
        .iter()
        .map(|path| {
            let exists = Project::is_project(path);
            let folder = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            RecentProject {
                path: path.clone(),
                name: exists.then(|| Project::read_name(path)).flatten().unwrap_or(folder),
                modified: exists.then(|| Project::last_modified(path)).flatten(),
                exists,
            }
        })
        .collect()
}

/// "5 min ago", "yesterday", "3 weeks ago".
pub(crate) fn ago(t: SystemTime) -> String {
    let s = SystemTime::now().duration_since(t).map(|d| d.as_secs()).unwrap_or(0);
    let (m, h, d) = (60, 3600, 86_400);
    match s {
        _ if s < m => "just now".into(),
        _ if s < h => format!("{} min ago", s / m),
        _ if s < d => format!("{} h ago", s / h),
        _ if s < 2 * d => "yesterday".into(),
        _ if s < 14 * d => format!("{} days ago", s / d),
        _ if s < 60 * d => format!("{} weeks ago", s / (7 * d)),
        _ if s < 365 * d => format!("{} months ago", s / (30 * d)),
        _ => format!("{} years ago", s / (365 * d)),
    }
}

/// A folder name for a project called `name`.
fn slug(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' })
        .collect();
    let s = s.split('-').filter(|p| !p.is_empty()).collect::<Vec<_>>().join("-");
    if s.is_empty() { "project".into() } else { s }
}

/// A folder in `parent` for a new project called `name`, not yet taken.
pub(crate) fn free_folder(parent: &Path, name: &str) -> PathBuf {
    let slug = slug(name);
    let mut root = parent.join(&slug);
    let mut n = 2;
    while root.exists() {
        root = parent.join(format!("{slug}-{n}"));
        n += 1;
    }
    root
}

pub struct ProjectPicker {
    workspace: WeakEntity<Workspace>,
    pub(crate) name: Entity<InputState>,
    /// Where new projects go.
    location: PathBuf,
    recent: Vec<RecentProject>,
    /// The project open now, marked in the list.
    current: Option<PathBuf>,
    /// A folder that was picked to open but holds no project.
    not_project: Option<PathBuf>,
    error: Option<String>,
    _subscriptions: Vec<Subscription>,
}

impl ProjectPicker {
    fn finish(&mut self, done: Result<()>, window: &mut Window, cx: &mut Context<Self>) {
        match done {
            Ok(()) => window.close_dialog(cx),
            Err(e) => {
                self.error = Some(format!("{e:#}"));
                cx.notify();
            }
        }
    }

    fn create(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let name = self.name.read(cx).value().trim().to_string();
        if name.is_empty() {
            self.error = Some("Give the project a name".into());
            cx.notify();
            return;
        }
        let root = free_folder(&self.location, &name);
        let location = self.location.clone();
        let done = self
            .workspace
            .update(cx, |ws, cx| {
                // Remember where projects were last made: that is where the next one goes.
                if ws.config.projects_dir != location {
                    ws.config.projects_dir = location;
                    ws.config.save();
                }
                ws.create_project_at(root, &name, cx)
            })
            .unwrap_or_else(Err);
        self.finish(done, window, cx);
    }

    fn create_here(&mut self, folder: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        let name = folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "project".into());
        let done = self
            .workspace
            .update(cx, |ws, cx| ws.create_project_at(folder, &name, cx))
            .unwrap_or_else(Err);
        self.finish(done, window, cx);
    }

    fn open(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        let done = self
            .workspace
            .update(cx, |ws, cx| ws.try_open_project(path, cx))
            .unwrap_or_else(Err);
        self.finish(done, window, cx);
    }

    fn browse_location(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Where to keep new projects".into()),
        });
        cx.spawn_in(window, async move |this, cx| {
            if let Ok(Ok(Some(paths))) = paths.await
                && let Some(folder) = paths.into_iter().next()
            {
                this.update(cx, |this, cx| {
                    this.location = folder;
                    this.error = None;
                    cx.notify();
                })
                .ok();
            }
        })
        .detach();
    }

    fn browse_open(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Open project folder".into()),
        });
        cx.spawn_in(window, async move |this, cx| {
            if let Ok(Ok(Some(paths))) = paths.await
                && let Some(folder) = paths.into_iter().next()
            {
                this.update_in(cx, |this, window, cx| {
                    if Project::is_project(&folder) {
                        this.open(folder, window, cx);
                    } else {
                        this.error = None;
                        this.not_project = Some(folder);
                        cx.notify();
                    }
                })
                .ok();
            }
        })
        .detach();
    }

    fn forget(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.recent.retain(|r| r.path != path);
        self.workspace
            .update(cx, |ws, _| {
                ws.config.recent_projects.retain(|p| p != &path);
                ws.config.save();
            })
            .ok();
        cx.notify();
    }
}

impl Render for ProjectPicker {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let heading = |text: &'static str| div().text_sm().font_weight(FontWeight::SEMIBOLD).child(text);
        let name = self.name.read(cx).value().trim().to_string();
        let target = free_folder(&self.location, if name.is_empty() { "project" } else { &name });

        let new_project = div()
            .flex()
            .flex_col()
            .gap_2()
            .child(heading("New project"))
            .child(
                div()
                    .flex()
                    .gap_2()
                    .child(div().flex_1().child(Input::new(&self.name).small()))
                    .child(
                        Button::new("picker-create")
                            .label("Create")
                            .primary()
                            .small()
                            .tooltip("Create the project and open it (Enter)")
                            .on_click(cx.listener(|this, _, window, cx| this.create(window, cx))),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_xs()
                            .text_color(muted())
                            .child(format!("Saved as {}", target.display())),
                    )
                    .child(
                        Button::new("picker-location")
                            .label("Change…")
                            .ghost()
                            .xsmall()
                            .tooltip("Choose the folder new projects are made in")
                            .on_click(cx.listener(|this, _, window, cx| this.browse_location(window, cx))),
                    ),
            );

        let open = div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .pt_2()
            .child(heading("Open a project"))
            .child(
                Button::new("picker-open")
                    .label("Open folder…")
                    .small()
                    .tooltip("A folder made by openmols (it holds project.db)")
                    .on_click(cx.listener(|this, _, window, cx| this.browse_open(window, cx))),
            );

        let not_project = self.not_project.clone().map(|folder| {
            let shown = folder.display().to_string();
            div()
                .flex()
                .flex_col()
                .gap_1()
                .p_2()
                .rounded_md()
                .bg(rgb(0x3a3323))
                .child(div().text_sm().child(format!("{shown} is not an openmols project.")))
                .child(div().text_xs().text_color(muted()).child(
                    "Make it one: openmols adds project.db and a structures folder and leaves the files already there alone.",
                ))
                .child(
                    div()
                        .flex()
                        .gap_1()
                        .child(
                            Button::new("picker-create-here")
                                .label("Make it a project")
                                .primary()
                                .small()
                                .on_click(cx.listener(move |this, _, window, cx| {
                                    this.create_here(folder.clone(), window, cx)
                                })),
                        )
                        .child(Button::new("picker-not-here").label("Cancel").small().on_click(cx.listener(
                            |this, _, _, cx| {
                                this.not_project = None;
                                cx.notify();
                            },
                        ))),
                )
        });

        let mut recent = div().flex().flex_col().gap_1();
        if !self.recent.is_empty() {
            recent = recent.child(div().pt_2().child(heading("Recent")));
        }
        for (i, entry) in self.recent.iter().enumerate() {
            let is_current = self.current.as_ref() == Some(&entry.path);
            let when = match (&entry.modified, entry.exists) {
                (_, false) => "missing".to_string(),
                (Some(t), _) => ago(*t),
                (None, _) => String::new(),
            };
            let path = entry.path.clone();
            let forget_path = entry.path.clone();
            let exists = entry.exists;
            let row = div()
                .id(("picker-recent", i))
                .flex()
                .items_center()
                .gap_2()
                .px_2()
                .py_1()
                .rounded_md()
                .when(exists && !is_current, |d| d.cursor_pointer().hover(|s| s.bg(rgb(0x2c3039))))
                .when(is_current, |d| d.bg(rgb(0x24324d)))
                .when(!exists, |d| d.opacity(0.5))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .flex_1()
                        .min_w_0()
                        .child(div().text_sm().child(entry.name.clone()))
                        .child(div().text_xs().text_color(muted()).child(entry.path.display().to_string())),
                )
                .child(div().text_xs().text_color(muted()).child(if is_current { "open now".into() } else { when }))
                .child(
                    Button::new(("picker-forget", i))
                        .label("×")
                        .ghost()
                        .xsmall()
                        .tooltip("Take it off this list (the folder is not touched)")
                        .on_click(cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.forget(forget_path.clone(), cx);
                        })),
                )
                .when(exists && !is_current, |d| {
                    d.on_click(cx.listener(move |this, _, window, cx| this.open(path.clone(), window, cx)))
                });
            recent = recent.child(row);
        }

        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(new_project)
            .child(open)
            .children(not_project)
            .children(self.error.clone().map(|e| div().text_xs().text_color(rgb(0xff9b94)).child(e)))
            .child(div().id("picker-recent-list").max_h(px(320.0)).overflow_y_scroll().child(recent))
    }
}

impl Workspace {
    /// The project dialog. `new` puts the cursor in the name box.
    pub(crate) fn open_project_picker(&mut self, new: bool, window: &mut Window, cx: &mut Context<Self>) {
        let workspace = cx.entity().downgrade();
        // Read now: the dialog's builder runs while the workspace renders.
        let location = self.config.projects_dir.clone();
        let recent = recent_projects(&self.config.recent_projects);
        let current = self.project.as_ref().map(|p| p.root().to_path_buf());
        let view = cx.new(|cx| {
            let name = cx.new(|cx| InputState::new(window, cx).placeholder("Project name, e.g. AR-V7 pockets"));
            let subscriptions = vec![cx.subscribe_in(&name, window, |this: &mut ProjectPicker, _, event, window, cx| {
                match event {
                    InputEvent::PressEnter { .. } => this.create(window, cx),
                    InputEvent::Change => {
                        this.error = None;
                        cx.notify();
                    }
                    _ => {}
                }
            })];
            ProjectPicker {
                workspace,
                name,
                location,
                recent,
                current,
                not_project: None,
                error: None,
                _subscriptions: subscriptions,
            }
        });
        let name = view.read(cx).name.clone();
        let title = if self.project.is_some() { "Projects" } else { "Start a project" };
        window.open_dialog(cx, move |dialog, _, _| {
            dialog.title(SharedString::from(title)).w(px(560.0)).close_button(true).child(view.clone())
        });
        // After opening: the dialog takes the focus for itself when it opens.
        if new {
            name.update(cx, |input, cx| input.focus(window, cx));
        }
    }

    /// The recent projects, read again only when the list changes.
    pub(crate) fn recent_list(&mut self) -> Vec<RecentProject> {
        if self.recent_cache.0 != self.config.recent_projects {
            self.recent_cache = (self.config.recent_projects.clone(), recent_projects(&self.config.recent_projects));
        }
        self.recent_cache.1.clone()
    }

    /// The card in the empty viewport before anything is open.
    pub(crate) fn render_welcome(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let recent: Vec<RecentProject> = self
            .recent_list()
            .into_iter()
            .filter(|r| r.exists)
            .take(6)
            .collect();
        let mut list = div().flex().flex_col().gap_1();
        if !recent.is_empty() {
            list = list.child(div().pt_3().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(muted()).child("RECENT"));
        }
        for (i, entry) in recent.into_iter().enumerate() {
            let path = entry.path.clone();
            list = list.child(
                div()
                    .id(("welcome-recent", i))
                    .flex()
                    .items_center()
                    .gap_3()
                    .px_2()
                    .py_1()
                    .rounded_md()
                    .cursor_pointer()
                    .hover(|s| s.bg(rgb(0x2c3039)))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .min_w_0()
                            .child(div().text_sm().child(entry.name))
                            .child(div().text_xs().text_color(muted()).child(entry.path.display().to_string())),
                    )
                    .child(div().text_xs().text_color(muted()).child(entry.modified.map(ago).unwrap_or_default()))
                    .on_click(cx.listener(move |this, _, _, cx| this.open_project(path.clone(), cx))),
            );
        }
        div().absolute().inset_0().flex().items_center().justify_center().child(
            div()
                .id("welcome")
                .occlude()
                .w(px(460.0))
                .flex()
                .flex_col()
                .gap_2()
                .p_5()
                .rounded_lg()
                .bg(rgb(0x181a1f))
                .border_1()
                .border_color(rgb(0x2a2d35))
                .child(div().text_xl().font_weight(FontWeight::SEMIBOLD).child("openmols"))
                .child(div().text_sm().text_color(muted()).child(
                    "Start a project to keep structures, jobs, results and chats together, or drop a structure file here to look at it.",
                ))
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .pt_2()
                        .child(
                            Button::new("welcome-new")
                                .label("New project")
                                .primary()
                                .tooltip("Ctrl+N")
                                .on_click(cx.listener(|this, _, window, cx| this.open_project_picker(true, window, cx))),
                        )
                        .child(
                            Button::new("welcome-open")
                                .label("Open…")
                                .tooltip("A recent project or a project folder (Ctrl+O)")
                                .on_click(cx.listener(|this, _, window, cx| this.open_project_picker(false, window, cx))),
                        )
                        .child(
                            Button::new("welcome-example")
                                .label("Try the example")
                                .ghost()
                                .tooltip("HIV-1 protease with indinavir (1HSG), ready to dock")
                                .on_click(cx.listener(|this, _, _, cx| this.load_example(cx))),
                        ),
                )
                .child(list),
        )
    }

    /// Create a project in `root` (a new or existing folder) and open it.
    pub(crate) fn create_project_at(&mut self, root: PathBuf, name: &str, cx: &mut Context<Self>) -> Result<()> {
        let project = Project::create(&root, name)?;
        self.set_project(project, cx);
        self.status = Some(format!("Created {name} in {}", root.display()));
        cx.notify();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folder_names_are_tidy_and_free() {
        assert_eq!(slug("AR-V7  pockets!"), "ar-v7-pockets");
        assert_eq!(slug("  ✓ "), "project");
        let dir = std::env::temp_dir().join(format!("openmols-picker-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("kinase")).unwrap();
        assert_eq!(free_folder(&dir, "Kinase"), dir.join("kinase-2"));
        assert_eq!(free_folder(&dir, "GPCR"), dir.join("gpcr"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn recent_projects_show_stored_names() {
        let dir = std::env::temp_dir().join(format!("openmols-recent-{}", std::process::id()));
        let root = dir.join("p");
        drop(Project::create(&root, "My kinase project").unwrap());
        let missing = dir.join("gone");
        let list = recent_projects(&[root.clone(), missing]);
        assert_eq!(list[0].name, "My kinase project");
        assert!(list[0].exists && list[0].modified.is_some());
        assert_eq!(list[1].name, "gone");
        assert!(!list[1].exists);
        std::fs::remove_dir_all(&dir).ok();
    }
}
