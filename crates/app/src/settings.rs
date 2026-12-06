//! Settings dialog: LLM providers, external tools, general info.
//!
//! Opened from the toolbar gear (or the chat's provider chip). Edits write
//! straight into `Workspace.config` and save, so there is no Apply step.

use crate::workspace::{Workspace, muted};
use gpui::{
    AppContext, Context, Entity, IntoElement, ParentElement, Render, SharedString, Styled, Subscription, WeakEntity,
    Window, div, prelude::*, px, rgb,
};
use gpui_component::{
    Disableable, Sizable,
    button::{Button, ButtonVariants},
    input::{Input, InputEvent, InputState},
};
use llm::Provider;

#[derive(Copy, Clone, PartialEq, Eq)]
pub enum Tab {
    Llm,
    Tools,
    General,
}

/// Which fetched models are listed. The flags only apply where the provider
/// says (OpenRouter does; local servers list ids only).
#[derive(Clone, Copy, Debug, PartialEq)]
struct ModelFilter {
    free: bool,
    vision: bool,
    /// The assistant acts through tool calls; a model without them can only talk.
    tools: bool,
}

impl Default for ModelFilter {
    fn default() -> Self {
        Self { free: false, vision: false, tools: true }
    }
}

impl ModelFilter {
    fn keeps(&self, m: &llm::ModelInfo, search: &str) -> bool {
        let wants = |on: bool, has: Option<bool>| !on || has.unwrap_or(true);
        let search = search.trim().to_lowercase();
        let matches = search.is_empty()
            || search.split_whitespace().all(|w| {
                m.id.to_lowercase().contains(w) || m.name.as_deref().is_some_and(|n| n.to_lowercase().contains(w))
            });
        matches && wants(self.free, m.free) && wants(self.vision, m.vision) && wants(self.tools, m.tools)
    }
}

/// `free · vision · tools · 128k` for a model row.
fn model_tags(m: &llm::ModelInfo) -> String {
    let mut tags = Vec::new();
    if m.free == Some(true) {
        tags.push("free".to_string());
    }
    if m.vision == Some(true) {
        tags.push("vision".to_string());
    }
    if m.tools == Some(false) {
        tags.push("no tools".to_string());
    }
    if let Some(c) = m.context {
        tags.push(if c >= 1_000_000 { format!("{}M", c / 1_000_000) } else { format!("{}k", c / 1000) });
    }
    tags.join(" · ")
}

pub struct SettingsView {
    workspace: WeakEntity<Workspace>,
    tab: Tab,
    /// Provider being edited (index into `config.providers`).
    selected: usize,
    name: Entity<InputState>,
    base_url: Entity<InputState>,
    model: Entity<InputState>,
    api_key: Entity<InputState>,
    api_key_env: Entity<InputState>,
    models: Vec<llm::ModelInfo>,
    /// Narrows the fetched model list by id or name.
    model_search: Entity<InputState>,
    model_filter: ModelFilter,
    /// Result of the last "Test connection" / "Fetch models".
    note: Option<Result<String, String>>,
    _subscriptions: Vec<Subscription>,
}

/// Run a blocking closure on its own thread and await the result.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = futures::channel::oneshot::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.await.expect("worker thread panicked")
}

impl SettingsView {
    pub fn new(
        workspace: WeakEntity<Workspace>,
        tab: Tab,
        selected: usize,
        initial: Option<Provider>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let field = |window: &mut Window, cx: &mut Context<Self>, placeholder: &'static str| {
            cx.new(|cx| InputState::new(window, cx).placeholder(placeholder))
        };
        let name = field(window, cx, "Display name");
        let base_url = field(window, cx, "https://host/v1");
        let model = field(window, cx, "model id");
        let api_key = cx.new(|cx| InputState::new(window, cx).placeholder("API key").masked(true));
        let api_key_env = field(window, cx, "ENV_VAR_NAME (optional)");
        let model_search = field(window, cx, "Filter models: name or id, e.g. claude, qwen, gemma");

        // One subscription per field: write the value into the provider as it changes.
        type Setter = fn(&mut Provider, String);
        let fields: [(&Entity<InputState>, Setter); 5] = [
            (&name, |p, v| p.name = v),
            (&base_url, |p, v| p.base_url = v),
            (&model, |p, v| p.model = v),
            (&api_key, |p, v| p.api_key = Some(v).filter(|v| !v.is_empty())),
            (&api_key_env, |p, v| p.api_key_env = Some(v).filter(|v| !v.is_empty())),
        ];
        let subscriptions = fields
            .into_iter()
            .map(|(input, set)| {
                cx.subscribe_in(input, window, move |this, input, event: &InputEvent, _, cx| {
                    if let InputEvent::Change = event {
                        let value = input.read(cx).value().to_string();
                        this.edit_provider(cx, |p| set(p, value));
                    }
                })
            })
            .collect::<Vec<_>>();
        let mut subscriptions = subscriptions;
        subscriptions.push(cx.subscribe_in(&model_search, window, |_, _, event: &InputEvent, _, cx| {
            if let InputEvent::Change = event {
                cx.notify();
            }
        }));

        let mut this = Self {
            workspace,
            tab,
            selected,
            name,
            base_url,
            model,
            api_key,
            api_key_env,
            models: Vec::new(),
            model_search,
            model_filter: ModelFilter::default(),
            note: None,
            _subscriptions: subscriptions,
        };
        this.show_provider(initial, window, cx);
        this
    }

    fn provider(&self, cx: &Context<Self>) -> Option<Provider> {
        let ws = self.workspace.upgrade()?;
        ws.read(cx).config.providers.get(self.selected).cloned()
    }

    fn edit_provider(&mut self, cx: &mut Context<Self>, f: impl FnOnce(&mut Provider)) {
        let Some(ws) = self.workspace.upgrade() else { return };
        let i = self.selected;
        let changed = ws.update(cx, |ws, cx| {
            let changed = ws.config.providers.get_mut(i).map(f).is_some();
            if changed {
                ws.config.save();
                cx.notify(); // the chat chip shows provider and model
            }
            changed
        });
        if changed {
            cx.notify();
        }
    }

    /// Show the selected provider in the form. Setting an input needs a Window.
    fn load_fields(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let p = self.provider(cx);
        self.show_provider(p, window, cx);
    }

    fn show_provider(&mut self, p: Option<Provider>, window: &mut Window, cx: &mut Context<Self>) {
        let p = p.unwrap_or_else(|| Provider {
            name: String::new(),
            base_url: String::new(),
            api_key: None,
            api_key_env: None,
            model: String::new(),
        });
        let set = |input: &Entity<InputState>, value: String, window: &mut Window, cx: &mut Context<Self>| {
            input.update(cx, |i, cx| i.set_value(value, window, cx));
        };
        set(&self.name, p.name, window, cx);
        set(&self.base_url, p.base_url, window, cx);
        set(&self.model, p.model, window, cx);
        set(&self.api_key, p.api_key.unwrap_or_default(), window, cx);
        set(&self.api_key_env, p.api_key_env.unwrap_or_default(), window, cx);
        self.models.clear();
        self.note = None;
    }

    fn select(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        self.selected = index;
        self.load_fields(window, cx);
        cx.notify();
    }

    fn add_provider(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(ws) = self.workspace.upgrade() else { return };
        let index = ws.update(cx, |ws, _| {
            ws.config.providers.push(Provider {
                name: "New provider".into(),
                base_url: "http://localhost:1234/v1".into(),
                api_key: None,
                api_key_env: None,
                model: String::new(),
            });
            ws.config.save();
            ws.config.providers.len() - 1
        });
        self.select(index, window, cx);
    }

    fn remove_provider(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(ws) = self.workspace.upgrade() else { return };
        let i = self.selected;
        let index = ws.update(cx, |ws, cx| {
            // Keep at least one provider: chat always needs something to talk to.
            if ws.config.providers.len() > 1 && i < ws.config.providers.len() {
                ws.config.providers.remove(i);
                let last = ws.config.providers.len() - 1;
                ws.config.active_provider = ws.config.active_provider.min(last);
                if ws.config.active_provider > i {
                    ws.config.active_provider -= 1;
                }
                ws.config.save();
                cx.notify();
            }
            i.min(ws.config.providers.len() - 1)
        });
        self.select(index, window, cx);
    }

    fn set_active(&mut self, cx: &mut Context<Self>) {
        let Some(ws) = self.workspace.upgrade() else { return };
        let i = self.selected;
        ws.update(cx, |ws, cx| {
            ws.config.active_provider = i;
            ws.config.save();
            cx.notify();
        });
        cx.notify();
    }

    fn fetch_models(&mut self, cx: &mut Context<Self>) {
        let Some(provider) = self.provider(cx) else { return };
        self.note = Some(Ok("contacting the server…".into()));
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = blocking(move || llm::list_models(&provider)).await;
            this.update(cx, |this, cx| {
                match result {
                    Ok(models) => {
                        let free = models.iter().filter(|m| m.free == Some(true)).count();
                        let vision = models.iter().filter(|m| m.vision == Some(true)).count();
                        this.note = Some(Ok(if models.iter().any(|m| m.free.is_some() || m.vision.is_some()) {
                            format!("connected · {} models ({free} free, {vision} with vision)", models.len())
                        } else {
                            format!("connected · {} models", models.len())
                        }));
                        this.models = models;
                    }
                    Err(e) => this.note = Some(Err(format!("{e:#}"))),
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn pick_model(&mut self, model: String, window: &mut Window, cx: &mut Context<Self>) {
        self.model.update(cx, |i, cx| i.set_value(model, window, cx));
        self.models.clear();
        cx.notify();
    }

    fn label(text: &'static str) -> gpui::Div {
        div().text_xs().text_color(muted()).child(text)
    }

    fn render_llm(&mut self, cx: &mut Context<Self>) -> gpui::Div {
        let (providers, active) = self
            .workspace
            .upgrade()
            .map(|ws| {
                let c = &ws.read(cx).config;
                (c.providers.iter().map(|p| p.name.clone()).collect::<Vec<_>>(), c.active_provider)
            })
            .unwrap_or_default();

        let mut list = div().flex().flex_col().gap_1().w(px(190.0));
        for (i, name) in providers.iter().enumerate() {
            let label = if i == active { format!("● {name}") } else { name.clone() };
            list = list.child(
                div()
                    .id(("settings-provider", i))
                    .px_2()
                    .py_1()
                    .rounded_md()
                    .text_sm()
                    .cursor_pointer()
                    .when(i == self.selected, |d| d.bg(rgb(0x24324d)).text_color(rgb(0xe8eefc)))
                    .hover(|s| s.bg(rgb(0x2c3039)))
                    .child(label)
                    .on_click(cx.listener(move |this, _, window, cx| this.select(i, window, cx))),
            );
        }
        list = list
            .child(
                Button::new("settings-add-provider").tooltip("Add another model provider")
                    .label("+ Add provider")
                    .small()
                    .on_click(cx.listener(|this, _, window, cx| this.add_provider(window, cx))),
            )
            .child(div().text_xs().text_color(muted()).child("● = used by the assistant"));

        let is_active = self.selected == active;
        let mut form = div()
            .flex()
            .flex_col()
            .gap_2()
            .flex_1()
            .child(Self::label("Name"))
            .child(Input::new(&self.name).small())
            .child(Self::label("Base URL (OpenAI-compatible, with /v1)"))
            .child(Input::new(&self.base_url).small())
            .child(Self::label("API key (stored in the OS keychain)"))
            .child(Input::new(&self.api_key).small())
            .child(Self::label("…or read it from this environment variable"))
            .child(Input::new(&self.api_key_env).small())
            .child(Self::label("Model"))
            .child(
                div()
                    .flex()
                    .gap_1()
                    .child(div().flex_1().child(Input::new(&self.model).small()))
                    .child(
                        Button::new("settings-fetch-models").tooltip("Ask the provider which models it offers")
                            .label("Fetch models")
                            .small()
                            .on_click(cx.listener(|this, _, _, cx| this.fetch_models(cx))),
                    ),
            );
        if !self.models.is_empty() {
            let search = self.model_search.read(cx).value().to_string();
            let filter = self.model_filter;
            let shown: Vec<llm::ModelInfo> = self.models.iter().filter(|m| filter.keeps(m, &search)).cloned().collect();
            let described = self.models.iter().any(|m| m.free.is_some() || m.vision.is_some() || m.tools.is_some());
            let toggle = |id: &'static str, label: &'static str, tip: &'static str, on: bool, flip: fn(&mut ModelFilter)| {
                Button::new(id)
                    .label(label)
                    .small()
                    .tooltip(tip)
                    .when(on, |b| b.primary())
                    .on_click(cx.listener(move |this, _, _, cx| {
                        flip(&mut this.model_filter);
                        cx.notify();
                    }))
            };
            let mut controls = div().flex().gap_1().items_center().child(div().flex_1().child(Input::new(&self.model_search).small()));
            if described {
                controls = controls
                    .child(toggle("models-free", "Free", "Only models that cost nothing per token", filter.free, |f| f.free = !f.free))
                    .child(toggle("models-vision", "Vision", "Only models that accept images", filter.vision, |f| f.vision = !f.vision))
                    .child(toggle(
                        "models-tools",
                        "Tool calls",
                        "Only models that can call tools. The assistant needs them to act in the app",
                        filter.tools,
                        |f| f.tools = !f.tools,
                    ));
            }
            form = form.child(controls).child(div().text_xs().text_color(muted()).child(format!(
                "{} of {} models{}",
                shown.len(),
                self.models.len(),
                if described && filter.tools { " · hiding those without tool calls" } else { "" }
            )));
            let mut models = div()
                .id("settings-models")
                .flex()
                .flex_col()
                .max_h(px(220.0))
                .overflow_y_scroll()
                .rounded_md()
                .border_1()
                .border_color(rgb(0x343842));
            for (i, m) in shown.iter().enumerate() {
                let model = m.id.clone();
                let tags = model_tags(m);
                models = models.child(
                    div()
                        .id(("settings-model", i))
                        .flex()
                        .justify_between()
                        .gap_2()
                        .px_2()
                        .py_1()
                        .text_xs()
                        .cursor_pointer()
                        .hover(|s| s.bg(rgb(0x2c3039)))
                        .child(div().min_w_0().overflow_hidden().child(m.id.clone()))
                        .child(div().flex_none().text_color(muted()).child(tags))
                        .on_click(cx.listener(move |this, _, window, cx| this.pick_model(model.clone(), window, cx))),
                );
            }
            if shown.is_empty() {
                models = models.child(div().px_2().py_1().text_xs().text_color(muted()).child("No model matches. Loosen the filter."));
            }
            form = form.child(models);
        }
        match &self.note {
            Some(Ok(msg)) => form = form.child(div().text_xs().text_color(rgb(0x8fd19e)).child(msg.clone())),
            Some(Err(msg)) => form = form.child(div().text_xs().text_color(rgb(0xff9b94)).child(msg.clone())),
            None => {}
        }
        form = form.child(
            div()
                .flex()
                .gap_2()
                .child(
                    Button::new("settings-use").tooltip("Use this provider for the assistant")
                        .label(if is_active { "In use" } else { "Use this provider" })
                        .small()
                        .primary()
                        .disabled(is_active)
                        .on_click(cx.listener(|this, _, _, cx| this.set_active(cx))),
                )
                .child(
                    Button::new("settings-remove").tooltip("Delete this provider and its saved key")
                        .label("Remove")
                        .small()
                        .disabled(providers.len() <= 1)
                        .on_click(cx.listener(|this, _, window, cx| this.remove_provider(window, cx))),
                ),
        );

        div().flex().gap_4().child(list).child(form)
    }

    fn render_tools(&mut self, cx: &mut Context<Self>) -> gpui::Div {
        let (docker, gpu, frodock, rosetta, fragments) = self
            .workspace
            .upgrade()
            .map(|ws| {
                let ws = ws.read(cx);
                let docker = match (&ws.docker, ws.docker_resources) {
                    (None, _) => "checking…".to_string(),
                    (Some(Ok(v)), Some((cpus, mb))) => {
                        format!("Docker {v} ✓ · {cpus} CPUs, {:.1} GB for containers", mb as f64 / 1024.0)
                    }
                    (Some(Ok(v)), None) => format!("Docker {v} ✓"),
                    (Some(Err(e)), _) => format!("unavailable: {e}"),
                };
                let gpu = ws.gpu.as_ref().map(|g| g.describe()).unwrap_or_default();
                (docker, gpu, ws.config.frodock_dir.clone(), ws.licence_accepted("rosetta"), ws.config.fragments_dir.clone())
            })
            .unwrap_or_default();
        let workspace_licence = self.workspace.clone();
        let workspace_fragments = self.workspace.clone();
        let workspace = self.workspace.clone();
        let workspace2 = self.workspace.clone();
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(Self::label("Docker"))
            .child(div().text_sm().child(docker))
            .when(!gpu.is_empty(), |d| d.child(div().text_sm().child(gpu)))
            .child(
                Button::new("settings-recheck-docker").tooltip("Check whether Docker is running")
                    .label("Check again")
                    .small()
                    .on_click(move |_, _, cx| {
                        workspace2.update(cx, |ws, cx| ws.check_docker(cx)).ok();
                    }),
            )
            .child(div().pt_2().child(Self::label("Rosetta (non-commercial licence)")))
            .child(div().text_sm().child(if rosetta {
                "Licence accepted. The image comes from RosettaCommons.".to_string()
            } else {
                "Not accepted yet: you are asked the first time you dock with it.".to_string()
            }))
            .when(rosetta, |d| {
                d.child(
                    Button::new("settings-withdraw-rosetta")
                        .tooltip("Forget the acceptance; you will be asked again before the next Rosetta run")
                        .label("Withdraw acceptance")
                        .small()
                        .on_click(move |_, _, cx| {
                            workspace_licence
                                .update(cx, |ws, cx| {
                                    ws.config.accepted_licences.retain(|k| k != "rosetta");
                                    ws.config.save();
                                    cx.notify();
                                })
                                .ok();
                        }),
                )
            })
            .child(div().pt_2().child(Self::label("FRODOCK folder (optional: only needed to build the image yourself if it cannot be downloaded)")))
            .child(div().text_sm().child(match frodock {
                Some(dir) => dir.display().to_string(),
                None => "not set".to_string(),
            }))
            .child(
                Button::new("settings-frodock").tooltip("Your own copy of FRODOCK, only needed if the image cannot be downloaded")
                    .label("Choose folder…")
                    .small()
                    .on_click(move |_, _, cx| {
                        workspace.update(cx, |ws, cx| ws.pick_frodock_dir(cx)).ok();
                    }),
            )
            .child(div().pt_2().child(Self::label(
                "Fragment folder (optional: your own .tsv tables, merged after the bundled set in the Build tab)",
            )))
            .child(div().text_sm().child(match fragments {
                Some(dir) => dir.display().to_string(),
                None => "not set — using the bundled fragments only".to_string(),
            }))
            .child(
                Button::new("settings-fragments")
                    .tooltip("One fragment per line: name, SMILES with one [*], class, note")
                    .label("Choose folder…")
                    .small()
                    .on_click(move |_, _, cx| {
                        workspace_fragments.update(cx, |ws, cx| ws.pick_fragments_dir(cx)).ok();
                    }),
            )
    }

    fn render_general(&mut self, cx: &mut Context<Self>) -> gpui::Div {
        let (projects_dir, adapter, frame) = self
            .workspace
            .upgrade()
            .map(|ws| {
                let ws = ws.read(cx);
                let viewer = ws.viewer.read(cx);
                (
                    ws.config.projects_dir.display().to_string(),
                    viewer.adapter_name().to_string(),
                    viewer.last_render().as_secs_f64() * 1000.0,
                )
            })
            .unwrap_or_default();
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(Self::label("New projects are created in"))
            .child(div().text_sm().child(projects_dir))
            .child(div().pt_2().child(Self::label("Renderer")))
            .child(div().text_sm().child(format!("{adapter} · {frame:.2} ms / frame")))
            .child(div().pt_2().child(Self::label("Viewport controls")))
            .child(div().text_sm().child("drag: rotate · right/shift-drag: pan · wheel: zoom · G/R: move/rotate active"))
            .child(self.render_web_sites(cx))
    }

    /// Sites the assistant may read without asking, each removable.
    fn render_web_sites(&mut self, cx: &mut Context<Self>) -> gpui::Div {
        let sites = self.workspace.upgrade().map(|ws| ws.read(cx).config.web_sites.clone()).unwrap_or_default();
        let mut section = div()
            .flex()
            .flex_col()
            .gap_1()
            .child(div().pt_2().child(Self::label("Web sites the assistant may read without asking")));
        if sites.is_empty() {
            return section.child(div().text_sm().text_color(muted()).child(
                "None. The assistant asks in the chat before reading a page on a new site. Database links (UniProt, PDB, ChEMBL, PubMed…) need no permission: only their identifiers are sent.",
            ));
        }
        for (i, site) in sites.into_iter().enumerate() {
            let workspace = self.workspace.clone();
            let remove = site.clone();
            section = section.child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(div().text_sm().flex_1().child(format!("{site} (and its subdomains)")))
                    .child(
                        Button::new(("settings-web-site", i))
                            .label("Remove")
                            .small()
                            .tooltip("Ask again before reading this site")
                            .on_click(move |_, _, cx| {
                                workspace
                                    .update(cx, |ws, cx| {
                                        ws.config.web_sites.retain(|s| *s != remove);
                                        ws.config.save();
                                        cx.notify();
                                    })
                                    .ok();
                            }),
                    ),
            );
        }
        section
    }
}

impl Render for SettingsView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let tab = |id: &'static str, label: &'static str, which: Tab, current: Tab, cx: &mut Context<Self>| {
            let b = Button::new(id)
                .label(label)
                .small()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.tab = which;
                    cx.notify();
                }));
            if which == current { b.primary() } else { b.ghost() }
        };
        let current = self.tab;
        let body = match current {
            Tab::Llm => self.render_llm(cx),
            Tab::Tools => self.render_tools(cx),
            Tab::General => self.render_general(cx),
        };
        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(
                div()
                    .flex()
                    .gap_1()
                    .child(tab("settings-tab-llm", "LLM", Tab::Llm, current, cx))
                    .child(tab("settings-tab-tools", "Tools", Tab::Tools, current, cx))
                    .child(tab("settings-tab-general", "General", Tab::General, current, cx)),
            )
            .child(body)
    }
}

impl Workspace {
    /// Open the settings dialog on `tab`.
    pub fn open_settings(&mut self, tab: Tab, window: &mut Window, cx: &mut Context<Self>) {
        use gpui_component::WindowExt;
        let weak = cx.entity().downgrade();
        let selected = self.config.active_provider;
        let initial = self.config.providers.get(selected).cloned();
        let view = cx.new(|cx| SettingsView::new(weak, tab, selected, initial, window, cx));
        window.open_dialog(cx, move |dialog, _, _| {
            dialog
                .title(SharedString::from("Settings"))
                .w(px(780.0))
                .child(view.clone())
        });
    }
}

#[cfg(test)]
mod model_filter_tests {
    use super::*;

    fn model(id: &str, free: Option<bool>, vision: Option<bool>, tools: Option<bool>) -> llm::ModelInfo {
        llm::ModelInfo { id: id.into(), name: Some(format!("Vendor: {id}")), free, vision, tools, context: Some(131_072) }
    }

    #[test]
    fn filters_combine_and_unknowns_pass() {
        let paid_vision = model("a/vision-pro", Some(false), Some(true), Some(true));
        let free_text = model("b/text:free", Some(true), Some(false), Some(true));
        let free_no_tools = model("c/music:free", Some(true), Some(false), Some(false));
        let local = model("qwen3-8b", None, None, None);
        let f = |free, vision, tools| ModelFilter { free, vision, tools };
        let keeps = |filter: ModelFilter, search: &str| {
            [&paid_vision, &free_text, &free_no_tools, &local].iter().filter(|m| filter.keeps(m, search)).map(|m| m.id.clone()).collect::<Vec<_>>()
        };
        assert_eq!(keeps(ModelFilter::default(), ""), ["a/vision-pro", "b/text:free", "qwen3-8b"]);
        assert_eq!(keeps(f(true, false, true), ""), ["b/text:free", "qwen3-8b"]);
        assert_eq!(keeps(f(false, true, false), ""), ["a/vision-pro", "qwen3-8b"]);
        assert_eq!(keeps(f(true, false, false), ""), ["b/text:free", "c/music:free", "qwen3-8b"]);
        assert_eq!(keeps(f(false, false, false), "vendor PRO"), ["a/vision-pro"], "words match id or name, any case");
        assert_eq!(model_tags(&free_text), "free · 131k");
        assert_eq!(model_tags(&free_no_tools), "free · no tools · 131k");
    }
}
