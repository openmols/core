//! The molecular dynamics dialog: build a system from scene objects (all-atom,
//! Martini 3 or CALVADOS), then run a finished build. It drives the same code
//! as the assistant's `build_md_system` and `run_md`, and checks the spec as
//! you type so a refused combination shows before anything starts.

use crate::workspace::{Workspace, muted};
use gpui::{
    AppContext, Context, Entity, InteractiveElement, IntoElement, ParentElement, Render, SharedString,
    StatefulInteractiveElement, Styled, Subscription, WeakEntity, Window, div, px, rgb,
};
use gpui_component::{
    Disableable, Sizable, WindowExt,
    button::{Button, ButtonVariants},
    checkbox::Checkbox,
    input::{Input, InputEvent, InputState},
};
use jobs::md::{
    BoxShape, CgProteinModel, Component, DomainSource, Engine, FillMissing, LigandFf, Membrane, Placement, Protonation,
    ProteinFf, Resolution, SystemSpec, Water,
};
use molecule::AtomKind;
use project::Id;
use serde_json::json;

#[derive(Copy, Clone, PartialEq, Eq)]
enum Mode {
    Build,
    Run,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Domains {
    Plddt,
    Dssp,
    Ranges,
    Free,
}

/// One scene object: whether it goes in, and what it would be.
struct Pick {
    name: String,
    on: bool,
    component: Component,
}

/// A finished build that can be run.
struct Build {
    job: Id,
    name: String,
    resolution: Resolution,
}

/// Everything the dialog opens with, read from the workspace before it exists.
struct Start {
    workspace: WeakEntity<Workspace>,
    mode: Mode,
    spec: SystemSpec,
    picks: Vec<Pick>,
    builds: Vec<Build>,
    gpu: Option<jobs::gpu::Gpu>,
}

pub struct MdDialog {
    workspace: WeakEntity<Workspace>,
    mode: Mode,
    spec: SystemSpec,
    picks: Vec<Pick>,
    name: Entity<InputState>,
    padding: Entity<InputState>,
    salt: Entity<InputState>,
    ph: Entity<InputState>,
    membrane_on: bool,
    lipids: Entity<InputState>,
    membrane_size: Entity<InputState>,
    placement: Placement,
    cg_temperature: Entity<InputState>,
    cg_ionic: Entity<InputState>,
    cg_cutoff: Entity<InputState>,
    domains: Domains,
    ranges: Entity<InputState>,
    // Run.
    builds: Vec<Build>,
    build: Option<Id>,
    production: Entity<InputState>,
    equilibration: Entity<InputState>,
    temperature: Entity<InputState>,
    timestep: Entity<InputState>,
    frames: Entity<InputState>,
    gpu: bool,
    gpu_note: Option<String>,
    error: Option<String>,
    _subscriptions: Vec<Subscription>,
}

fn parse<T: std::str::FromStr>(input: &Entity<InputState>, cx: &Context<MdDialog>, what: &str) -> Result<T, String> {
    input.read(cx).value().trim().parse::<T>().map_err(|_| format!("{what} must be a number"))
}

/// "POPC:7, POPE:3" (a lone name counts 1).
fn parse_lipids(text: &str) -> Result<Vec<(String, f32)>, String> {
    let mut out = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (name, ratio) = part.split_once(':').unwrap_or((part, "1"));
        let ratio = ratio.trim().parse::<f32>().map_err(|_| format!("'{part}': write lipids as NAME:ratio, e.g. POPC:7, POPE:3"))?;
        out.push((name.trim().to_uppercase(), ratio));
    }
    if out.is_empty() {
        return Err("name at least one lipid, e.g. POPC".into());
    }
    Ok(out)
}

/// "1-120, 150-300" as residue ranges.
fn parse_ranges(text: &str) -> Result<Vec<(i64, i64)>, String> {
    let mut out = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (a, b) = part.split_once('-').ok_or_else(|| format!("'{part}': write ranges as start-end, e.g. 1-120"))?;
        let (a, b) = (a.trim().parse::<i64>(), b.trim().parse::<i64>());
        match (a, b) {
            (Ok(a), Ok(b)) if a <= b => out.push((a, b)),
            _ => return Err(format!("'{part}' is not a range like 1-120")),
        }
    }
    if out.is_empty() {
        return Err("give at least one domain range".into());
    }
    Ok(out)
}

impl MdDialog {
    fn new(start: Start, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let Start { workspace, mode, spec, picks, builds, gpu } = start;
        let mut subscriptions = Vec::new();
        let mut field = |window: &mut Window, cx: &mut Context<Self>, value: String, hint: &'static str| {
            let state = cx.new(|cx| InputState::new(window, cx).default_value(value).placeholder(hint));
            // Re-check the spec on every keystroke.
            subscriptions.push(cx.subscribe(&state, |_, _, _: &InputEvent, cx| cx.notify()));
            state
        };
        let membrane = spec.membrane.clone();
        let lipids = membrane
            .as_ref()
            .map(|m| m.lipids.iter().map(|(n, r)| format!("{n}:{r}")).collect::<Vec<_>>().join(", "))
            .unwrap_or_else(|| "POPC:7, POPE:3".into());
        let size = membrane.as_ref().and_then(|m| m.size_nm).map(|s| s.to_string()).unwrap_or_default();
        let c = spec.calvados.clone();
        let (domains, ranges) = match &c.domains {
            DomainSource::Plddt => (Domains::Plddt, String::new()),
            DomainSource::SecondaryStructure => (Domains::Dssp, String::new()),
            DomainSource::None => (Domains::Free, String::new()),
            DomainSource::Ranges(r) => (Domains::Ranges, r.iter().map(|(a, b)| format!("{a}-{b}")).collect::<Vec<_>>().join(", ")),
        };
        let default_name = picks.iter().filter(|p| p.on).map(|p| p.name.as_str()).collect::<Vec<_>>().join(" + ");
        let build = builds.first().map(|b| b.job);
        let (gpu_on, gpu_note) = match &gpu {
            Some(jobs::gpu::Gpu::Unavailable(why)) => (false, Some(format!("No GPU for Docker: {why}. Runs use the CPU."))),
            Some(jobs::gpu::Gpu::Available(name)) => (true, Some(format!("GPU: {name}"))),
            None => (true, Some("GPU not checked yet: tried first, the CPU if Docker refuses it.".into())),
        };
        Self {
            name: field(window, cx, default_name, "system name"),
            padding: field(window, cx, spec.padding_nm.to_string(), "nm"),
            salt: field(window, cx, spec.salt_molar.to_string(), "M NaCl"),
            ph: field(window, cx, spec.ph.to_string(), "pH"),
            lipids: field(window, cx, lipids, "POPC:7, POPE:3"),
            membrane_size: field(window, cx, size, "nm, blank = protein + padding"),
            cg_temperature: field(window, cx, c.temperature_k.to_string(), "K"),
            cg_ionic: field(window, cx, c.ionic_strength_molar.to_string(), "M"),
            cg_cutoff: field(window, cx, c.plddt_cutoff.to_string(), "pLDDT"),
            ranges: field(window, cx, ranges, "1-120, 150-300"),
            production: field(window, cx, "100".into(), "ns"),
            equilibration: field(window, cx, String::new(), "ns, blank = default"),
            temperature: field(window, cx, String::new(), "K, blank = default"),
            timestep: field(window, cx, String::new(), "fs, blank = default"),
            frames: field(window, cx, String::new(), "blank = about 1000 frames"),
            membrane_on: membrane.is_some(),
            placement: membrane.map(|m| m.placement).unwrap_or(Placement::Peripheral),
            domains,
            workspace,
            mode,
            spec,
            picks,
            builds,
            build,
            gpu: gpu_on,
            gpu_note,
            error: None,
            _subscriptions: subscriptions,
        }
    }

    /// The spec as the form says now (components included), or why not.
    fn current(&self, cx: &Context<Self>) -> Result<SystemSpec, String> {
        let mut spec = self.spec.clone();
        spec.name = self.name.read(cx).value().trim().to_string();
        spec.components = self.picks.iter().filter(|p| p.on).map(|p| p.component.clone()).collect();
        spec.padding_nm = parse::<f32>(&self.padding, cx, "Padding")?;
        spec.salt_molar = parse::<f32>(&self.salt, cx, "Salt")?;
        spec.ph = parse::<f32>(&self.ph, cx, "pH")?;
        spec.membrane = if self.membrane_on && spec.resolution != Resolution::Calvados {
            let size = self.membrane_size.read(cx).value().trim().to_string();
            Some(Membrane {
                lipids: parse_lipids(&self.lipids.read(cx).value())?,
                size_nm: if size.is_empty() { None } else { Some(size.parse::<f32>().map_err(|_| "Membrane size must be a number".to_string())?) },
                placement: self.placement,
                anchor: None,
            })
        } else {
            None
        };
        spec.calvados.temperature_k = parse::<f32>(&self.cg_temperature, cx, "Temperature")?;
        spec.calvados.ionic_strength_molar = parse::<f32>(&self.cg_ionic, cx, "Ionic strength")?;
        spec.calvados.ph = spec.ph;
        spec.calvados.plddt_cutoff = parse::<f32>(&self.cg_cutoff, cx, "pLDDT cutoff")?;
        spec.calvados.domains = match self.domains {
            Domains::Plddt => DomainSource::Plddt,
            Domains::Dssp => DomainSource::SecondaryStructure,
            Domains::Free => DomainSource::None,
            Domains::Ranges => DomainSource::Ranges(parse_ranges(&self.ranges.read(cx).value())?),
        };
        if spec.resolution == Resolution::Calvados {
            spec.engine = Engine::Openmm;
        }
        Ok(spec)
    }

    fn label(text: impl Into<SharedString>) -> gpui::Div {
        div().text_xs().text_color(muted()).child(text.into())
    }

    fn field(label: &'static str, input: &Entity<InputState>) -> gpui::Div {
        div().flex().flex_col().gap_1().flex_1().child(Self::label(label)).child(Input::new(input).small())
    }

    /// A row of buttons, one per option, the chosen one highlighted.
    fn choice<T: Copy + PartialEq + 'static>(
        &self,
        id: &'static str,
        label: &'static str,
        options: &[(T, &'static str)],
        current: T,
        set: fn(&mut MdDialog, T),
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let mut row = div().flex().flex_wrap().gap_1();
        for (i, (value, text)) in options.iter().copied().enumerate() {
            let b = Button::new((id, i)).label(text).xsmall().on_click(cx.listener(move |this, _, _, cx| {
                set(this, value);
                cx.notify();
            }));
            row = row.child(if current == value { b.primary() } else { b });
        }
        div().flex().flex_col().gap_1().child(Self::label(label)).child(row)
    }

    fn build_body(&mut self, cx: &mut Context<Self>) -> gpui::Div {
        let s = self.spec.clone();
        let mut body = div().flex().flex_col().gap_3();

        // What goes in.
        let mut list = div().flex().flex_col().gap_1().child(Self::label("Objects in the system, in their current poses:"));
        if self.picks.is_empty() {
            list = list.child(div().text_xs().text_color(rgb(0xd8a657)).child("The scene is empty: load a protein first."));
        }
        for (i, p) in self.picks.iter().enumerate() {
            let what = match &p.component {
                Component::Protein { plddt: true, .. } => "protein (AlphaFold, with pLDDT)",
                Component::Protein { .. } => "protein",
                Component::Ligand { file, smiles, .. } if file.ends_with(".sdf") || smiles.is_some() => "small molecule",
                Component::Ligand { .. } => "small molecule without bond orders (rebuild it with Add molecule)",
            };
            list = list.child(
                Checkbox::new(("md-pick", i))
                    .label(format!("{} — {what}", p.name))
                    .checked(p.on)
                    .on_click(cx.listener(move |this, checked: &bool, _, cx| {
                        this.picks[i].on = *checked;
                        cx.notify();
                    })),
            );
        }
        body = body.child(list).child(Self::field("Name", &self.name));

        body = body.child(self.choice(
            "md-res",
            "Resolution",
            &[(Resolution::AllAtom, "All-atom"), (Resolution::Martini3, "Martini 3 (coarse-grained)"), (Resolution::Calvados, "CALVADOS (one bead per residue)")],
            s.resolution,
            |t, v| t.spec.resolution = v,
            cx,
        ));

        match s.resolution {
            Resolution::AllAtom => {
                body = body
                    .child(self.choice("md-engine", "Engine", &[(Engine::Gromacs, "GROMACS"), (Engine::Openmm, "OpenMM")], s.engine, |t, v| t.spec.engine = v, cx))
                    .child(self.choice(
                        "md-ff",
                        "Protein force field",
                        &[(ProteinFf::Charmm36m, "CHARMM36m"), (ProteinFf::Amber19sb, "AMBER ff19SB"), (ProteinFf::Amber14sb, "AMBER ff14SB")],
                        s.protein_ff,
                        |t, v| t.spec.protein_ff = v,
                        cx,
                    ))
                    .child(self.choice(
                        "md-water",
                        "Water",
                        &[
                            (None, "the force field's own"),
                            (Some(Water::Tip3pCharmm), "CHARMM TIP3P"),
                            (Some(Water::Tip3p), "TIP3P"),
                            (Some(Water::Opc), "OPC"),
                            (Some(Water::Tip4pEw), "TIP4P-Ew"),
                            (Some(Water::Spce), "SPC/E"),
                        ],
                        s.water,
                        |t, v| t.spec.water = v,
                        cx,
                    ))
                    .child(self.choice("md-lig", "Small-molecule parameters", &[(LigandFf::Openff, "OpenFF"), (LigandFf::Gaff2, "GAFF2")], s.ligand_ff, |t, v| t.spec.ligand_ff = v, cx))
                    .child(self.choice("md-prot", "Protonation", &[(Protonation::Standard, "standard pKa"), (Protonation::Propka, "PROPKA")], s.protonation, |t, v| t.spec.protonation = v, cx))
                    .child(self.choice(
                        "md-fill",
                        "Rebuild missing parts",
                        &[(FillMissing::Atoms, "atoms only"), (FillMissing::InternalLoops, "atoms and internal loops"), (FillMissing::Everything, "everything, termini too")],
                        s.fill_missing,
                        |t, v| t.spec.fill_missing = v,
                        cx,
                    ))
                    .child(
                        Checkbox::new("md-mixed")
                            .label("Allow CHARMM36m protein with OpenFF/GAFF2 ligands (not a validated combination)")
                            .checked(s.allow_mixed)
                            .on_click(cx.listener(|this, checked: &bool, _, cx| {
                                this.spec.allow_mixed = *checked;
                                cx.notify();
                            })),
                    )
                    .child(
                        Checkbox::new("md-water-keep")
                            .label("Keep crystal waters")
                            .checked(s.keep_crystal_water)
                            .on_click(cx.listener(|this, checked: &bool, _, cx| {
                                this.spec.keep_crystal_water = *checked;
                                cx.notify();
                            })),
                    );
            }
            Resolution::Martini3 => {
                body = body
                    .child(self.choice("md-engine", "Engine", &[(Engine::Gromacs, "GROMACS"), (Engine::Openmm, "OpenMM (martini_openmm)")], s.engine, |t, v| t.spec.engine = v, cx))
                    .child(self.choice(
                        "md-cg",
                        "Holding the fold",
                        &[(CgProteinModel::ElasticNetwork, "elastic network"), (CgProteinModel::Go, "Go model"), (CgProteinModel::None, "nothing (disordered)")],
                        s.cg_protein,
                        |t, v| t.spec.cg_protein = v,
                        cx,
                    ))
                    .child(self.choice("md-fill", "Rebuild missing parts", &[(FillMissing::Atoms, "atoms only"), (FillMissing::InternalLoops, "internal loops"), (FillMissing::Everything, "everything")], s.fill_missing, |t, v| t.spec.fill_missing = v, cx));
            }
            Resolution::Calvados => {
                body = body
                    .child(
                        div()
                            .flex()
                            .gap_2()
                            .child(Self::field("Temperature (K)", &self.cg_temperature))
                            .child(Self::field("Ionic strength (M)", &self.cg_ionic)),
                    )
                    .child(self.choice(
                        "md-dom",
                        "Folded domains (held together; the rest moves freely)",
                        &[(Domains::Plddt, "from pLDDT"), (Domains::Dssp, "from secondary structure"), (Domains::Ranges, "residue ranges"), (Domains::Free, "none: fully disordered")],
                        self.domains,
                        |t, v| t.domains = v,
                        cx,
                    ));
                body = match self.domains {
                    Domains::Plddt => body.child(Self::field("pLDDT above which a residue is folded", &self.cg_cutoff)),
                    Domains::Ranges => body.child(Self::field("Domains (positions along the chain, from 1)", &self.ranges)),
                    _ => body,
                };
                body = body.child(Self::label("Implicit water and salt. Each object must be one chain; missing residues are built so the chain is whole."));
            }
        }

        // Box and solution.
        let mut solution = div().flex().gap_2();
        if s.resolution != Resolution::Calvados {
            solution = solution.child(Self::field("Padding (nm)", &self.padding)).child(Self::field("Salt (M NaCl)", &self.salt));
        }
        solution = solution.child(Self::field("pH", &self.ph));
        body = body.child(solution);
        if s.resolution != Resolution::Calvados && !self.membrane_on {
            body = body.child(self.choice(
                "md-box",
                "Box",
                &[(BoxShape::Dodecahedron, "dodecahedron"), (BoxShape::Octahedron, "octahedron"), (BoxShape::Cubic, "cube")],
                s.box_shape,
                |t, v| t.spec.box_shape = v,
                cx,
            ));
        }

        // Membrane.
        if s.resolution != Resolution::Calvados {
            body = body.child(
                Checkbox::new("md-membrane")
                    .label("Membrane")
                    .checked(self.membrane_on)
                    .on_click(cx.listener(|this, checked: &bool, _, cx| {
                        this.membrane_on = *checked;
                        cx.notify();
                    })),
            );
            if self.membrane_on {
                let known = if s.resolution == Resolution::AllAtom { jobs::md::AA_LIPIDS } else { jobs::md::MARTINI_LIPIDS };
                body = body
                    .child(div().flex().gap_2().child(Self::field("Lipids and ratios", &self.lipids)).child(Self::field("Size (nm)", &self.membrane_size)))
                    .child(Self::label(format!("Available: {}", known.join(" "))))
                    .child(self.choice(
                        "md-place",
                        "The protein",
                        &[(Placement::Peripheral, "rests on the membrane"), (Placement::Transmembrane, "crosses it (OPM/PPM orientation)")],
                        self.placement,
                        |t, v| t.placement = v,
                        cx,
                    ));
            }
        }

        // What the builder will say, before it runs.
        match self.current(cx).and_then(|spec| spec.check().map_err(|e| format!("{e:#}"))) {
            Ok(warnings) => {
                for w in warnings {
                    body = body.child(div().text_xs().text_color(rgb(0xd8a657)).child(w));
                }
                if let Ok(spec) = self.current(cx) {
                    body = body.child(Self::label(format!(
                        "Runs in the {} image, pulled on first use; the build is checked by minimisation.",
                        spec.image().label
                    )));
                }
            }
            Err(e) => body = body.child(div().text_xs().text_color(rgb(0xff9b94)).child(e)),
        }
        body
    }

    fn run_body(&mut self, cx: &mut Context<Self>) -> gpui::Div {
        let mut body = div().flex().flex_col().gap_3();
        if self.builds.is_empty() {
            return body.child(div().text_sm().text_color(muted()).child("No finished builds in this project yet: build a system first."));
        }
        let mut list = div().flex().flex_col().gap_1().child(Self::label("Built system to run:"));
        for (i, b) in self.builds.iter().enumerate() {
            let job = b.job;
            let res = match b.resolution {
                Resolution::AllAtom => "all-atom",
                Resolution::Martini3 => "Martini 3",
                Resolution::Calvados => "CALVADOS",
            };
            let button = Button::new(("md-build-pick", i)).label(format!("job {} · {} · {res}", b.job, b.name)).xsmall().on_click(cx.listener(move |this, _, _, cx| {
                this.build = Some(job);
                cx.notify();
            }));
            list = list.child(if self.build == Some(job) { button.primary() } else { button });
        }
        body = body
            .child(list)
            .child(div().flex().gap_2().child(Self::field("Production (ns)", &self.production)).child(Self::field("Equilibration (ns)", &self.equilibration)))
            .child(div().flex().gap_2().child(Self::field("Temperature (K)", &self.temperature)).child(Self::field("Time step (fs)", &self.timestep)).child(Self::field("Frames per ns", &self.frames)))
            .child(Self::label(
                "Defaults: all-atom 2 fs (4 with heavy hydrogens, OpenMM) and 1 ns restrained equilibration; Martini 20 fs; CALVADOS 10 fs. \
                 Water and ions are left out of the trajectory loaded into the scene.",
            ));
        let usable = !matches!(self.gpu_note.as_deref(), Some(n) if n.starts_with("No GPU"));
        body = body.child(
            Checkbox::new("md-gpu")
                .label("Use the GPU")
                .checked(self.gpu && usable)
                .disabled(!usable)
                .on_click(cx.listener(|this, checked: &bool, _, cx| {
                    this.gpu = *checked;
                    cx.notify();
                })),
        );
        if let Some(note) = &self.gpu_note {
            body = body.child(Self::label(note.clone()));
        }
        body
    }

    fn submit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(ws) = self.workspace.upgrade() else { return };
        let result: Result<(), String> = match self.mode {
            Mode::Build => (|| {
                let spec = self.current(cx)?;
                spec.check().map_err(|e| format!("{e:#}"))?;
                let entities: Vec<String> = self.picks.iter().filter(|p| p.on).map(|p| p.name.clone()).collect();
                let mut options = serde_json::to_value(&spec).map_err(|e| e.to_string())?;
                if let Some(o) = options.as_object_mut() {
                    o.remove("components");
                    o.remove("name");
                }
                let args = json!({ "entities": entities, "name": spec.name, "options": options });
                ws.update(cx, |ws, cx| {
                    let mut remembered = spec.clone();
                    remembered.components.clear();
                    ws.config.job_defaults.md = remembered;
                    ws.config.save();
                    let started = ws.start_build_md_tool(&args, cx);
                    let failed = started.as_ref().err().map(|e| format!("{e:#}"));
                    ws.report_start(started, cx);
                    failed.map_or(Ok(()), Err)
                })
            })(),
            Mode::Run => (|| {
                let job = self.build.ok_or("choose a build to run")?;
                let mut args = json!({ "build_job": job, "production_ns": parse::<f32>(&self.production, cx, "Production")?, "gpu": self.gpu, "wait": false });
                for (key, input, what) in [
                    ("equilibration_ns", &self.equilibration, "Equilibration"),
                    ("temperature_k", &self.temperature, "Temperature"),
                    ("timestep_fs", &self.timestep, "Time step"),
                ] {
                    if !input.read(cx).value().trim().is_empty() {
                        args[key] = json!(parse::<f32>(input, cx, what)?);
                    }
                }
                if !self.frames.read(cx).value().trim().is_empty() {
                    args["frames_per_ns"] = json!(parse::<u64>(&self.frames, cx, "Frames per ns")?);
                }
                ws.update(cx, |ws, cx| match ws.start_run_md_tool(&args, cx) {
                    Ok(crate::md_tools::Started::Background(text)) => {
                        ws.status = Some(text.lines().next().unwrap_or_default().to_string());
                        cx.notify();
                        Ok(())
                    }
                    Ok(crate::md_tools::Started::Wait(rx)) => {
                        ws.report_start(Ok(rx), cx);
                        Ok(())
                    }
                    Err(e) => Err(format!("{e:#}")),
                })
            })(),
        };
        match result {
            Ok(()) => window.close_dialog(cx),
            Err(e) => {
                self.error = Some(e);
                cx.notify();
            }
        }
    }
}

impl Render for MdDialog {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let mut tabs = div().flex().gap_1();
        for (i, (mode, text)) in [(Mode::Build, "Build a system"), (Mode::Run, "Run a built system")].into_iter().enumerate() {
            let b = Button::new(("md-mode", i)).label(text).small().on_click(cx.listener(move |this, _, _, cx| {
                this.mode = mode;
                this.error = None;
                cx.notify();
            }));
            tabs = tabs.child(if self.mode == mode { b.primary() } else { b });
        }
        let body = match self.mode {
            Mode::Build => self.build_body(cx),
            Mode::Run => self.run_body(cx),
        };
        let blocked = match self.mode {
            Mode::Build => self.current(cx).and_then(|s| s.check().map(|_| ()).map_err(|e| e.to_string())).is_err(),
            Mode::Run => self.build.is_none(),
        };
        let mut footer = div().flex().flex_col().gap_2();
        if let Some(e) = &self.error {
            footer = footer.child(div().text_xs().text_color(rgb(0xff9b94)).child(e.clone()));
        }
        footer = footer.child(
            div()
                .flex()
                .justify_end()
                .gap_2()
                .child(Button::new("md-cancel").label("Cancel").small().on_click(|_, window, cx| window.close_dialog(cx)))
                .child(
                    Button::new("md-submit")
                        .label(if self.mode == Mode::Build { "Build" } else { "Run" })
                        .tooltip("Start the job; progress shows in the Jobs tab")
                        .small()
                        .primary()
                        .disabled(blocked)
                        .on_click(cx.listener(|this, _, window, cx| this.submit(window, cx))),
                ),
        );
        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(tabs)
            .child(div().id("md-dialog-body").max_h(px(520.0)).overflow_y_scroll().pr_2().child(body))
            .child(footer)
    }
}

impl Workspace {
    /// What each scene object would be in a system (the same rules as `build_md_system`).
    fn md_picks(&self, cx: &Context<Self>) -> Vec<Pick> {
        let viewer = self.viewer.read(cx);
        viewer
            .entities()
            .iter()
            .map(|e| {
                let s = &e.structure;
                let entry = e.structure_id.and_then(|id| self.project.as_ref()?.structure(id).ok().flatten());
                let source = entry.as_ref().and_then(|x| x.source.clone()).unwrap_or_default();
                let polymer = (0..s.atoms.len()).any(|i| s.kind(i) == AtomKind::Polymer);
                let component = if polymer {
                    Component::Protein { name: e.name.clone(), file: String::new(), plddt: source.starts_with("alphafold:") }
                } else {
                    let sdf = entry.as_ref().is_some_and(|x| {
                        let f = x.file.to_lowercase();
                        f.ends_with(".sdf") || f.ends_with(".mol")
                    });
                    Component::Ligand {
                        name: e.name.clone(),
                        file: if sdf { "x.sdf".into() } else { "x.pdb".into() },
                        smiles: source.strip_prefix("smiles:").map(str::to_string),
                        cgenff: None,
                        martini_itp: None,
                    }
                };
                // Waters and lone ions are not worth a component.
                let on = e.visible && s.atoms.len() > 3;
                Pick { name: e.name.clone(), on, component }
            })
            .collect()
    }

    fn md_builds(&self) -> Vec<Build> {
        let Some(project) = &self.project else { return Vec::new() };
        let mut builds: Vec<Build> = project
            .jobs()
            .unwrap_or_default()
            .into_iter()
            .filter(|j| j.tool == jobs::md::TOOL && j.status == "done")
            .filter_map(|j| {
                // The spec the build actually used is written in its folder.
                let path = project.job_path(&j).join(jobs::md::SPEC_FILE);
                let spec: SystemSpec = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
                Some(Build { job: j.id, name: spec.name, resolution: spec.resolution })
            })
            .collect();
        builds.sort_by_key(|b| std::cmp::Reverse(b.job));
        builds
    }

    pub fn open_md_dialog(&mut self, run: bool, window: &mut Window, cx: &mut Context<Self>) {
        let weak = cx.entity().downgrade();
        let spec = self.config.job_defaults.md.clone();
        let picks = self.md_picks(cx);
        let builds = self.md_builds();
        let gpu = self.gpu.clone();
        let mode = if run && !builds.is_empty() { Mode::Run } else { Mode::Build };
        let start = Start { workspace: weak, mode, spec, picks, builds, gpu };
        let view = cx.new(|cx| MdDialog::new(start, window, cx));
        window.open_dialog(cx, move |dialog, _, _| {
            dialog.title("Molecular dynamics").w(px(640.0)).close_button(true).child(view.clone())
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lipids_and_ranges_read_as_written() {
        assert_eq!(parse_lipids("POPC:7, pope:3").unwrap(), vec![("POPC".into(), 7.0), ("POPE".into(), 3.0)]);
        assert_eq!(parse_lipids("POPE").unwrap(), vec![("POPE".into(), 1.0)]);
        assert!(parse_lipids("POPC:x").unwrap_err().contains("NAME:ratio"));
        assert!(parse_lipids(" ").is_err());
        assert_eq!(parse_ranges("1-120, 150-300").unwrap(), vec![(1, 120), (150, 300)]);
        assert!(parse_ranges("120-1").is_err());
        assert!(parse_ranges("12").unwrap_err().contains("start-end"));
    }
}
