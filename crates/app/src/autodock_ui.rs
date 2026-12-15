//! AutoDock Vina / AutoDock4 jobs: exporting the two bodies and the search
//! box, starting the container, and loading the poses as a multi-frame entity.

use crate::jobs_ui::{DockingResults, Finish, PoseRow};
use crate::workspace::Workspace;
use anyhow::{Context as _, Result};
use futures::channel::oneshot;
use gpui::Context;
use jobs::autodock::{self, Covalent, Engine, Settings, Warhead};
use molecule::AtomKind;
use serde_json::{Value, json};

/// Padding around the ligand when the box is made automatically, Å.
const BOX_PADDING: f32 = 8.0;
/// Smallest automatic box edge, Å.
const BOX_MIN: f32 = 20.0;

/// Table rows for poses: energies in kcal/mol, or "covalent pose" when the engine gives none.
pub fn pose_rows(poses: &[autodock::Pose]) -> Vec<PoseRow> {
    poses
        .iter()
        .map(|p| PoseRow {
            rank: p.rank,
            label: match p.energy {
                Some(e) => format!("{e:.2} kcal/mol"),
                None => "covalent pose".to_string(),
            },
        })
        .collect()
}

/// Display name of a run, e.g. `AutoDock Vina (covalent)`.
pub fn engine_label(settings: &Settings) -> String {
    match &settings.covalent {
        Some(_) => format!("{} (covalent)", settings.engine.label()),
        None => settings.engine.label().to_string(),
    }
}

impl Workspace {
    /// A residue to suggest for covalent docking: the one Cys, Lys, Ser or Tyr selected on the receptor, as `A:CYS:481`.
    pub(crate) fn suggested_residue(&self, cx: &gpui::App) -> String {
        let fallback = "A:CYS:".to_string();
        let Some((receptor, _)) = self.dock_pair(cx) else { return fallback };
        let viewer = self.viewer.read(cx);
        let e = &viewer.entities()[receptor];
        let mut residues: Vec<usize> = e.selection.iter().map(|&a| e.structure.atoms[a].residue as usize).collect();
        residues.sort_unstable();
        residues.dedup();
        match residues[..] {
            [r] if autodock::RESIDUES.contains(&e.structure.residues[r].name.to_ascii_uppercase().as_str()) => {
                let r = &e.structure.residues[r];
                format!("{}:{}:{}", r.chain, r.name.to_ascii_uppercase(), r.number)
            }
            _ => fallback,
        }
    }

    /// The search box: the one in the scene, else around the ligand (and, for
    /// covalent runs, the target cysteine's sulfur).
    pub(crate) fn autodock_box(
        &self,
        receptor: usize,
        ligand: usize,
        covalent: Option<&Covalent>,
        cx: &gpui::App,
    ) -> ([f32; 3], [f32; 3]) {
        let viewer = self.viewer.read(cx);
        if let Some(found) = viewer.dock_box() {
            return found;
        }
        let entities = viewer.entities();
        let l = &entities[ligand];
        let mut points: Vec<glam::Vec3> = (0..l.structure.atoms.len())
            .filter(|&i| l.structure.kind(i) != AtomKind::Water)
            .map(|i| l.transform.transform_point3(l.structure.atoms[i].position))
            .collect();
        if let Some((chain, number)) = covalent.and_then(|c| c.parse().ok()) {
            let r = &entities[receptor];
            let sulfur = r
                .structure
                .residues
                .iter()
                .position(|x| x.number == number as isize && x.chain.eq_ignore_ascii_case(&chain))
                .and_then(|res| r.structure.residue_atom(res, "SG"));
            if let Some(a) = sulfur {
                points.push(r.transform.transform_point3(r.structure.atoms[a].position));
            }
        }
        match crate::annotations::box_around(&points, BOX_PADDING) {
            Some(crate::annotations::Annotation::DockBox { center, size, .. }) => {
                (center, size.map(|s| s.max(BOX_MIN)))
            }
            _ => ([0.0; 3], [BOX_MIN; 3]),
        }
    }

    /// Start a docking run on the pair chosen in the dock setup.
    pub(crate) fn run_autodock(&mut self, settings: Settings, cx: &mut Context<Self>) {
        let Some((receptor, ligand)) = self.dock_pair(cx) else {
            self.status = Some("add a receptor and a ligand to the scene first".into());
            cx.notify();
            return;
        };
        let started = self.start_autodock(receptor, ligand, settings, cx);
        self.report_start(started, cx);
    }

    /// Dock `ligand` into `receptor` with AutoDock Vina or AutoDock4.
    ///
    /// Both bodies are exported at their current positions, so the poses
    /// come back in the frame the receptor has in the scene.
    pub fn start_autodock(
        &mut self,
        receptor: usize,
        ligand: usize,
        mut settings: Settings,
        cx: &mut Context<Self>,
    ) -> Result<oneshot::Receiver<Result<String>>> {
        anyhow::ensure!(receptor != ligand, "pick two different structures");
        let project = self.project.as_ref().context("open or create a project first")?;
        if let Some(c) = &settings.covalent {
            c.parse()?;
        }
        let export = |index: usize, keep: &dyn Fn(AtomKind) -> bool| -> Result<(String, String)> {
            let viewer = self.viewer.read(cx);
            let e = viewer.entities().get(index).context("no such entity")?;
            let want = |i: usize| keep(e.structure.kind(i));
            anyhow::ensure!((0..e.structure.atoms.len()).any(want), "{} has nothing to export", e.name);
            Ok((e.name.clone(), molecule::write_pdb(&e.structure, e.transform, want)))
        };
        // The receptor is the polymer: other molecules (waters, a bound
        // ligand, unusual hets) would not survive Meeko's templates anyway.
        let (receptor_name, receptor_pdb) = export(receptor, &|k| k == AtomKind::Polymer)?;
        let (ligand_name, ligand_pdb) = export(ligand, &|k| k != AtomKind::Water)?;

        let (center, size) = self.autodock_box(receptor, ligand, settings.covalent.as_ref(), cx);
        // A molecule made from SMILES or read from a file sits wherever its
        // coordinates say, which is rarely in a binding site.
        let reach = size.into_iter().fold(0.0f32, f32::max) / 2.0;
        let on_receptor = {
            let e = &self.viewer.read(cx).entities()[receptor];
            let local = e.transform.inverse().transform_point3(glam::Vec3::from(center));
            (0..e.structure.atoms.len())
                .filter(|&i| e.structure.kind(i) == AtomKind::Polymer)
                .any(|i| e.structure.atoms[i].position.distance(local) <= reach)
        };
        anyhow::ensure!(
            on_receptor,
            "the docking box is not on {receptor_name}: right-click an atom of the binding site and choose \
             \"Docking box around this atom\", then run again"
        );
        settings.center = center;
        settings.size = size;
        let command = autodock::command(&settings)?;
        let engine = engine_label(&settings);
        let (receptor_transform, receptor_structure_id) = {
            let e = &self.viewer.read(cx).entities()[receptor];
            (e.transform, e.structure_id)
        };

        let job = project.create_job(
            "autodock",
            &json!({
                "entity": format!("{ligand_name} → {receptor_name}"),
                "receptor": receptor_name,
                "receptor_structure_id": receptor_structure_id,
                "receptor_transform": receptor_transform,
                "ligand": ligand_name,
                "engine": engine,
                "settings": settings,
            }),
        )?;
        let dir = project.job_path(&job);
        std::fs::write(dir.join(autodock::RECEPTOR), receptor_pdb)?;
        std::fs::write(dir.join(autodock::LIGAND), ligand_pdb)?;
        std::fs::write(dir.join(autodock::COVALENT_PREP_FILE), autodock::COVALENT_PREP)?;
        let spec = jobs::RunSpec {
            limits: Default::default(),
            image: settings.engine.image(),
            project_root: project.root().to_path_buf(),
            job_dir: job.dir(),
            command,
            name: format!("openmols-job-{}-{}", job.id, std::process::id()),
        };
        let job_id = job.id;
        let finish: Finish =
            Box::new(move |ws, cx| ws.finish_autodock(job_id, receptor_name, ligand_name, settings, cx));
        Ok(self.run_job(job.id, spec, finish, cx))
    }

    fn finish_autodock(
        &mut self,
        job: project::Id,
        receptor: String,
        ligand: String,
        settings: Settings,
        cx: &mut Context<Self>,
    ) -> Result<(String, Value)> {
        let project = self.project.as_ref().context("project closed")?;
        let dir = project.job_path(&project.job(job)?.context("job record missing")?);
        let covalent = settings.covalent.is_some();
        let poses = match settings.engine {
            Engine::Vina => {
                let text = std::fs::read_to_string(dir.join(autodock::VINA_OUT)).context("reading Vina's output")?;
                // Vina leaves a flexible residue's energy out of its figure.
                autodock::parse_vina(&text, !covalent)?
            }
            // AutoDock-GPU writes the same DLG, pose for pose.
            Engine::AutoDock4 | Engine::AutoDockGpu => {
                let text = std::fs::read_to_string(dir.join(autodock::AD4_OUT))
                    .with_context(|| format!("reading {}'s log", settings.engine.label()))?;
                autodock::parse_dlg(&text, covalent)?
            }
        };
        let engine = engine_label(&settings);
        // Saved in the project first: a failure adding them to the scene must not lose the run.
        let entry = project.add_structure_bytes(
            &format!("poses_job{job}.pdb"),
            poses.pdb.as_bytes(),
            &format!("{ligand} poses ({engine})"),
            Some(&format!("autodock:job{job}")),
        )?;
        self.remember_metadata(
            entry.id,
            &project::Metadata::new(project::Kind::Docked, format!("{ligand} docked into {receptor}"))
                .with_origin(project::Origin::new(&format!("{engine}, job {job}"), "", "", project::now_seconds()))
                .fact("poses", poses.poses.len().to_string())
                .fact(
                    "best score",
                    poses.poses.first().and_then(|p| p.energy).map(|e| format!("{e:.2} kcal/mol")).unwrap_or_default(),
                )
                .fact("what this is", "ranked poses: shape and a score, not evidence that the complex forms")
                .because(format!("docking {ligand} into {receptor} (job {job})")),
        );
        let loaded = self
            .add_structure_to_scene(entry.id, cx)
            .map(|index| self.viewer.read(cx).entities()[index].name.clone());
        let entity = loaded.as_ref().map(String::as_str).unwrap_or(&entry.name).to_string();

        let mut summary = match &loaded {
            Ok(name) => format!(
                "{engine} docked {ligand} into {receptor}: {} poses, loaded as '{name}' (frames, best first).\n",
                poses.poses.len()
            ),
            Err(e) => format!(
                "{engine} docked {ligand} into {receptor}: {} poses, saved as '{}' but not added to the scene: {e}\n",
                poses.poses.len(),
                entry.name
            ),
        };
        for p in poses.poses.iter().take(10) {
            match p.energy {
                Some(e) => summary.push_str(&format!("  rank {}: {e:.2} kcal/mol\n", p.rank)),
                None => summary.push_str(&format!("  rank {}\n", p.rank)),
            }
        }
        if covalent {
            summary.push_str(
                "Covalent poses are ranked by the search but carry no binding energy: the engines leave the bonded residue out of their score.\n",
            );
        }
        let value = json!({
            "poses": poses.poses,
            "engine": engine,
            "pose_structure_id": entry.id,
            "pose_entity": entity,
            "receptor": receptor,
            "ligand": ligand,
        });
        self.docking = Some(DockingResults {
            job,
            engine,
            receptor,
            ligand,
            pose_entity: entity,
            poses: pose_rows(&poses.poses),
        });
        Ok((summary, value))
    }

    /// `run_autodock` tool.
    pub fn start_autodock_tool(&mut self, args: &Value, cx: &mut Context<Self>) -> Result<oneshot::Receiver<Result<String>>> {
        // The tool is described as taking a name or an index, as list_entities shows them.
        let find = |key: &Value, what: &str| -> Result<usize> {
            let key = match key {
                Value::String(s) if !s.trim().is_empty() => s.trim().to_string(),
                Value::Number(n) => n.to_string(),
                _ => anyhow::bail!("{what} is required: an entity name or index (see list_entities)"),
            };
            self.viewer
                .read(cx)
                .find_entity(&key)
                .with_context(|| format!("no entity '{key}' in the scene (see list_entities)"))
        };
        let (receptor, ligand) = (find(&args["receptor"], "receptor")?, find(&args["ligand"], "ligand")?);
        // A word the tool does not know is an error, not a silent fallback.
        let engine = match args["engine"].as_str() {
            None => None,
            Some("vina") => Some(Engine::Vina),
            Some("autodock4") => Some(Engine::AutoDock4),
            Some("autodock-gpu" | "autodock_gpu" | "gpu") => Some(Engine::AutoDockGpu),
            Some(other) => anyhow::bail!("engine must be vina, autodock4 or autodock-gpu, not '{other}'"),
        };
        if let Some(w) = args["warhead"].as_str() {
            anyhow::ensure!(
                Warhead::ALL.into_iter().any(|x| x.key() == w),
                "unknown warhead '{w}' (acrylamide, chloroacetamide, vinylsulfonamide, sulfonylfluoride, aldehyde)"
            );
        }
        for (key, max) in [("exhaustiveness", 512u64), ("num_modes", 100)] {
            if let Some(v) = args.get(key).filter(|v| !v.is_null()) {
                let n = v.as_u64().with_context(|| format!("{key} must be a whole number"))?;
                anyhow::ensure!((1..=max).contains(&n), "{key} must be between 1 and {max}, not {n}");
            }
        }
        let saved = &self.config.job_defaults;
        let covalent = args["covalent_residue"].as_str().map(|residue| Covalent {
            residue: residue.to_string(),
            warhead: Warhead::ALL
                .into_iter()
                .find(|w| Some(w.key()) == args["warhead"].as_str())
                .unwrap_or(saved.ad_warhead),
        });
        let settings = Settings {
            engine: engine.unwrap_or(saved.ad_engine),
            exhaustiveness: args["exhaustiveness"].as_u64().map(|n| n as u32).unwrap_or(saved.ad_exhaustiveness),
            num_modes: args["num_modes"].as_u64().map(|n| n as u32).unwrap_or(saved.ad_modes),
            covalent,
            ..Settings::default()
        };
        self.start_autodock(receptor, ligand, settings, cx)
    }
}

impl Workspace {
    /// Score a ligand exactly where it sits, optionally settling it into the
    /// nearest minimum of the receptor's field first.
    ///
    /// The box is the ligand's own extent rather than the docking box, because
    /// nothing is being searched: that removes the whole "the box is not on
    /// the receptor" class of error from a run whose answer does not depend on
    /// the box at all.
    pub(crate) fn start_autodock_run(
        &mut self,
        receptor: usize,
        ligand: usize,
        run: autodock::Run,
        structure: project::Id,
        cx: &mut Context<Self>,
    ) -> Result<oneshot::Receiver<Result<String>>> {
        anyhow::ensure!(receptor != ligand, "pick two different structures");
        let project = self.project.as_ref().context("open or create a project first")?;
        let export = |index: usize, keep: &dyn Fn(AtomKind) -> bool| -> Result<(String, String)> {
            let viewer = self.viewer.read(cx);
            let e = viewer.entities().get(index).context("no such entity")?;
            let want = |i: usize| keep(e.structure.kind(i));
            anyhow::ensure!((0..e.structure.atoms.len()).any(want), "{} has nothing to export", e.name);
            Ok((e.name.clone(), molecule::write_pdb(&e.structure, e.transform, want)))
        };
        let (receptor_name, receptor_pdb) = export(receptor, &|k| k == AtomKind::Polymer)?;
        let (ligand_name, ligand_pdb) = export(ligand, &|k| k != AtomKind::Water)?;

        // The ligand's own box, with room for the atoms Vina moves.
        let (center, size) = {
            let viewer = self.viewer.read(cx);
            let e = &viewer.entities()[ligand];
            let points: Vec<glam::Vec3> =
                e.structure.atoms.iter().map(|a| e.transform.transform_point3(a.position)).collect();
            let first = *points.first().context("the ligand has no atoms")?;
            let (lo, hi) = points.iter().fold((first, first), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
            let c = (lo + hi) * 0.5;
            let s = (hi - lo) + glam::Vec3::splat(8.0);
            ([c.x, c.y, c.z], [s.x.max(8.0), s.y.max(8.0), s.z.max(8.0)])
        };

        let settings = Settings { engine: Engine::Vina, center, size, run, ..Default::default() };
        let command = autodock::command(&settings)?;
        let job = project.create_job(
            "autodock",
            &json!({
                "entity": format!("{ligand_name} in {receptor_name}"),
                "receptor": receptor_name,
                "ligand": ligand_name,
                "engine": run.label(),
                "settings": settings,
            }),
        )?;
        let dir = project.job_path(&job);
        std::fs::write(dir.join(autodock::RECEPTOR), receptor_pdb)?;
        std::fs::write(dir.join(autodock::LIGAND), ligand_pdb)?;
        std::fs::write(dir.join(autodock::COVALENT_PREP_FILE), autodock::COVALENT_PREP)?;
        let spec = jobs::RunSpec {
            limits: Default::default(),
            image: jobs::AUTODOCK,
            project_root: project.root().to_path_buf(),
            job_dir: job.dir(),
            command,
            name: format!("openmols-job-{}-{}", job.id, std::process::id()),
        };
        let job_id = job.id;
        self.status = Some(match run {
            autodock::Run::Minimise => format!("Settling {ligand_name} in {receptor_name} and scoring…"),
            _ => format!("Scoring {ligand_name} in {receptor_name}…"),
        });
        let finish: Finish = Box::new(move |ws, cx| ws.finish_autodock_run(job_id, run, structure, cx));
        Ok(self.run_job(job.id, spec, finish, cx))
    }

    fn finish_autodock_run(
        &mut self,
        job: project::Id,
        run: autodock::Run,
        structure: project::Id,
        cx: &mut Context<Self>,
    ) -> Result<(String, Value)> {
        let project = self.project.as_ref().context("project closed")?;
        let dir = project.job_path(&project.job(job)?.context("job record missing")?);
        let affinity = match run {
            autodock::Run::Minimise => {
                let text = std::fs::read_to_string(dir.join(autodock::MINIMISED_OUT))
                    .context("Vina wrote no minimised pose (see the job log)")?;
                let poses = autodock::parse_vina(&text, true)?;
                poses
                    .poses
                    .first()
                    .and_then(|p| p.energy)
                    .context("the minimised pose carries no score")?
            }
            _ => {
                let text = std::fs::read_to_string(dir.join(autodock::SCORE_OUT))
                    .context("Vina printed nothing (see the job log)")?;
                autodock::parse_score(&text)?.affinity
            }
        };
        let key = match run {
            autodock::Run::Minimise => "minimise",
            _ => "score",
        };
        // Only a version made by an edit has somewhere to keep the number.
        let recorded = project.set_edit_score(structure, Some(affinity), key, Some(job)).is_ok();
        let how = match run {
            autodock::Run::Minimise => "after settling in the pocket",
            _ => "for the pose exactly as built",
        };
        let summary = format!(
            "Vina score {affinity:.2} kcal/mol {how}{}",
            if recorded { "" } else { " (not kept: this molecule is not a version of another)" }
        );
        self.status = Some(summary.clone());
        cx.notify();
        Ok((summary, json!({ "affinity": affinity, "run": key })))
    }
}
