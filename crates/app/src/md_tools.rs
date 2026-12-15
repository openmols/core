//! Assistant tools for molecular dynamics: `build_md_system` prepares a
//! system (all-atom, Martini 3 or CALVADOS) from scene entities in their
//! current poses, `run_md` runs a built system (GPU when there is one) and
//! loads the trajectory back as frames, `md_status` reports on a run.
//!
//! The work is done by the scripts in `crates/jobs/src/md_*.py`, in Docker;
//! every option of [`jobs::md::SystemSpec`] is reachable through `options`.

use crate::add_molecule::slug;
use crate::workspace::Workspace;
use anyhow::{Context as _, Result, bail, ensure};
use futures::channel::oneshot;
use gpui::Context;
use jobs::md::{self, Component, Engine, Resolution, SystemSpec, Summary};
use molecule::AtomKind;
use project::Id;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// Frames a run writes by default: enough to see motion, small enough to load.
const DEFAULT_FRAMES: f32 = 1_000.0;

/// What `run_md` started: wait for it, or report that it runs on.
pub(crate) enum Started {
    Wait(oneshot::Receiver<Result<String>>),
    Background(String),
}

/// Overlay the caller's options on the defaults, so every field of the spec is
/// configurable and unknown or misspelled ones are named.
pub(crate) fn spec_from_options(options: &Value) -> Result<SystemSpec> {
    let mut base = serde_json::to_value(SystemSpec::default())?;
    if let Some(given) = options.as_object() {
        let known = base.as_object().cloned().unwrap_or_default();
        for (key, value) in given {
            ensure!(
                known.contains_key(key) && key != "components" && key != "name",
                "unknown option '{key}'; options are: {}",
                known.keys().filter(|k| *k != "components" && *k != "name").cloned().collect::<Vec<_>>().join(", ")
            );
            if key == "calvados" && value.is_object() {
                // Partial CALVADOS settings keep the other defaults.
                for (k, v) in value.as_object().unwrap() {
                    base["calvados"][k] = v.clone();
                }
            } else {
                base[key] = value.clone();
            }
        }
    } else if !options.is_null() {
        bail!("options must be an object, e.g. {{\"resolution\": \"martini3\"}}");
    }
    serde_json::from_value(base).map_err(|e| anyhow::anyhow!("bad option: {e}"))
}

/// Default run settings for a resolution: (time step fs, equilibration ns).
fn run_defaults(resolution: Resolution) -> (f32, f32) {
    match resolution {
        Resolution::AllAtom => (2.0, 1.0),
        Resolution::Martini3 => (20.0, 1.0),
        Resolution::Calvados => (10.0, 0.0),
    }
}

fn copy_dir(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from).with_context(|| format!("reading {}", from.display()))? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}

impl Workspace {
    /// `build_md_system`: write the chosen entities as they sit in the scene and
    /// build the system in Docker.
    pub fn start_build_md_tool(&mut self, args: &Value, cx: &mut Context<Self>) -> Result<oneshot::Receiver<Result<String>>> {
        let mut spec = spec_from_options(&args["options"])?;
        let keys: Vec<String> = match &args["entities"] {
            Value::Array(a) => a.iter().map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())).collect(),
            _ => bail!("entities is required: the names or indices of the proteins and molecules to put in the system"),
        };
        ensure!(!keys.is_empty(), "name at least one entity");
        let smiles = args["smiles"].as_object().cloned().unwrap_or_default();
        let project = self.project.as_ref().context("open or create a project first")?;

        // Each entity's file, written now so the job sees today's poses.
        let mut files: Vec<(String, Vec<u8>)> = Vec::new();
        let mut notes: Vec<String> = Vec::new();
        {
            let viewer = self.viewer.read(cx);
            for key in &keys {
                let index = viewer.find_entity(key).with_context(|| format!("no entity '{key}' in the scene (see list_entities)"))?;
                let e = &viewer.entities()[index];
                let s = &e.structure;
                let file = slug(&e.name);
                let polymer = (0..s.atoms.len()).any(|i| s.kind(i) == AtomKind::Polymer);
                let entry = e.structure_id.and_then(|id| project.structure(id).ok().flatten());
                if polymer {
                    let waters = spec.keep_crystal_water;
                    let keep = |i: usize| match s.kind(i) {
                        AtomKind::Polymer => true,
                        AtomKind::Water => waters,
                        AtomKind::Ligand => false,
                    };
                    let hets: std::collections::BTreeSet<&str> = (0..s.atoms.len())
                        .filter(|&i| s.kind(i) == AtomKind::Ligand)
                        .map(|i| s.residues[s.atoms[i].residue as usize].name.as_str())
                        .collect();
                    if !hets.is_empty() {
                        notes.push(format!(
                            "{}: left out its hetero groups ({}); to keep a ligand, split_ligand it and add it as its own entity",
                            e.name,
                            hets.into_iter().collect::<Vec<_>>().join(", ")
                        ));
                    }
                    let plddt = entry.as_ref().and_then(|x| x.source.as_deref()).is_some_and(|src| src.starts_with("alphafold:"));
                    let name = format!("{file}.pdb");
                    files.push((name.clone(), molecule::write_pdb(s, e.transform, keep).into_bytes()));
                    spec.components.push(Component::Protein { name: e.name.clone(), file: name, plddt });
                } else {
                    // A small molecule: its SDF keeps bond orders; a PDB needs a SMILES.
                    let given = smiles.get(&e.name).and_then(Value::as_str).map(str::to_string);
                    let record = entry.as_ref().and_then(|x| {
                        let path = project.structure_path(x);
                        let lower = path.to_string_lossy().to_lowercase();
                        (lower.ends_with(".sdf") || lower.ends_with(".mol")).then(|| std::fs::read_to_string(path).ok()).flatten()
                    });
                    let world: Vec<glam::Vec3> = s.atoms.iter().map(|a| e.transform.transform_point3(a.position)).collect();
                    let source_smiles = entry
                        .as_ref()
                        .and_then(|x| x.source.as_deref())
                        .and_then(|src| src.strip_prefix("smiles:"))
                        .map(str::to_string);
                    let (name, bytes, smiles) = match (record, given) {
                        (Some(record), given) => {
                            let first = molecule::sdf::records(&record).into_iter().next().context("empty SDF")?;
                            let posed = molecule::sdf::rewrite_coordinates(&first, &world)?;
                            (format!("{file}.sdf"), posed.into_bytes(), given.or(source_smiles))
                        }
                        (None, Some(smiles)) => (format!("{file}.pdb"), molecule::write_pdb(s, e.transform, |_| true).into_bytes(), Some(smiles)),
                        (None, None) => bail!(
                            "{} is a PDB molecule without bond orders: give its SMILES in `smiles` ({{\"{}\": \"…\"}}), or rebuild it with add_molecule",
                            e.name,
                            e.name
                        ),
                    };
                    files.push((name.clone(), bytes));
                    spec.components.push(Component::Ligand { name: e.name.clone(), file: name, smiles, cgenff: None, martini_itp: None });
                }
            }
        }
        spec.name = args["name"]
            .as_str()
            .map(str::to_string)
            .unwrap_or_else(|| spec.components.iter().map(|c| c.name().to_string()).collect::<Vec<_>>().join(" + "));
        let warnings = spec.check()?;

        let image = spec.image();
        let job = project.create_job(md::TOOL, &json!({ "spec": spec, "warnings": warnings, "notes": notes }))?;
        let dir = project.job_path(&job);
        for (name, bytes) in &files {
            std::fs::write(dir.join(name), bytes)?;
        }
        std::fs::write(dir.join(md::SPEC_FILE), serde_json::to_string_pretty(&spec)?)?;
        let (script_name, script) = spec.script();
        std::fs::write(dir.join(script_name), script)?;
        std::fs::write(dir.join("md_common.py"), md::SCRIPT_COMMON)?;
        let run = jobs::RunSpec {
            limits: Default::default(),
            image,
            project_root: project.root().to_path_buf(),
            job_dir: job.dir(),
            command: spec.command(),
            name: format!("openmols-job-{}-{}", job.id, std::process::id()),
        };
        let job_id = job.id;
        self.status = Some(format!("Building the MD system {}…", spec.name));
        let mut said = warnings;
        said.extend(notes);
        Ok(self.run_job(job.id, run, Box::new(move |ws, cx| ws.finish_build_md(job_id, said, cx)), cx))
    }

    fn finish_build_md(&mut self, job: Id, said: Vec<String>, cx: &mut Context<Self>) -> Result<(String, Value)> {
        let project = self.project.as_ref().context("project closed")?;
        let dir = project.job_path(&project.job(job)?.context("job record missing")?);
        if let Ok(why) = std::fs::read_to_string(dir.join(md::ERROR_FILE)) {
            bail!("{}", why.trim());
        }
        let summary: Summary = serde_json::from_slice(&std::fs::read(dir.join(md::SUMMARY_FILE)).context("the builder wrote no summary (see the job log)")?)?;
        let spec: SystemSpec = serde_json::from_slice(&std::fs::read(dir.join(md::SPEC_FILE))?)?;
        let mut text = format!(
            "Built the MD system '{}' (job {job}, {:?}, for {:?}): {}. Force fields: {}.",
            spec.name,
            spec.resolution,
            spec.engine,
            summary.describe(),
            summary.force_fields.join(", ")
        );
        for note in summary.notes.iter().chain(&said) {
            text.push_str(&format!("\n- {note}"));
        }
        text.push_str(&format!(
            "\nFiles: jobs/{job}/system/ ({}). Run it with run_md (build_job {job}).",
            summary.files.iter().map(|f| f.trim_start_matches("system/")).collect::<Vec<_>>().join(", ")
        ));
        self.status = Some(format!("Built the MD system {}", spec.name));
        cx.notify();
        Ok((text, json!({ "build_job": job, "summary": summary })))
    }

    /// `run_md`: run a built system; the trajectory loads as frames when done.
    pub(crate) fn start_run_md_tool(&mut self, args: &Value, cx: &mut Context<Self>) -> Result<Started> {
        let project = self.project.as_ref().context("open or create a project first")?;
        let build_id = args["build_job"].as_i64().context("build_job is required: the job id build_md_system reported")?;
        let build = project.job(build_id)?.with_context(|| format!("no job {build_id}"))?;
        ensure!(build.tool == md::TOOL, "job {build_id} is a {} job, not an MD build", build.tool);
        ensure!(build.status == "done", "job {build_id} is {}: only a finished build can run", build.status);
        let build_dir = project.job_path(&build);
        let spec: SystemSpec = serde_json::from_slice(&std::fs::read(build_dir.join(md::SPEC_FILE))?)?;
        let production = args["production_ns"].as_f64().context("production_ns is required (e.g. 100)")? as f32;
        let (timestep, equilibration) = run_defaults(spec.resolution);
        let temperature = args["temperature_k"].as_f64().map(|t| t as f32).unwrap_or(match spec.resolution {
            Resolution::Calvados => spec.calvados.temperature_k,
            _ => 300.0,
        });
        let frames_per_ns = args["frames_per_ns"]
            .as_u64()
            .map(|f| f as u32)
            .unwrap_or_else(|| ((DEFAULT_FRAMES / production).round() as u32).clamp(1, 1000));
        let run = md::RunSpec {
            system_dir: md::OUTPUT_DIR.into(),
            engine: if spec.resolution == Resolution::Calvados { Engine::Openmm } else { spec.engine },
            resolution: spec.resolution,
            temperature_k: temperature,
            equilibration_ns: args["equilibration_ns"].as_f64().map(|e| e as f32).unwrap_or(equilibration),
            production_ns: production,
            frames_per_ns,
            timestep_fs: args["timestep_fs"].as_f64().map(|t| t as f32).unwrap_or(timestep),
        };
        let warnings = run.check()?;
        // Default: the GPU when Docker was found able to use one (or before the check
        // ends: run_job falls back to the CPU if Docker refuses it).
        let gpu = args["gpu"].as_bool().unwrap_or_else(|| self.gpu.as_ref().is_none_or(|g| g.usable()));
        if gpu && let Some(jobs::gpu::Gpu::Unavailable(why)) = &self.gpu {
            bail!("no GPU for Docker here ({why}): run with gpu false to use the CPU");
        }
        let wait = args["wait"].as_bool().unwrap_or(false);

        let job = project.create_job(md::RUN_TOOL, &json!({ "build_job": build_id, "run": run, "gpu": gpu }))?;
        let dir = project.job_path(&job);
        copy_dir(&build_dir.join(md::OUTPUT_DIR), &dir.join(md::OUTPUT_DIR))?;
        std::fs::write(dir.join(md::RUN_SPEC_FILE), serde_json::to_string_pretty(&run)?)?;
        std::fs::write(dir.join("md_run.py"), md::SCRIPT_RUN)?;
        std::fs::write(dir.join("md_common.py"), md::SCRIPT_COMMON)?;
        let mut image = md::MD_RUN;
        image.gpu = gpu;
        let spec_run = jobs::RunSpec {
            limits: Default::default(),
            image,
            project_root: project.root().to_path_buf(),
            job_dir: job.dir(),
            command: run.command(),
            name: format!("openmols-job-{}-{}", job.id, std::process::id()),
        };
        let job_id = job.id;
        let name = spec.name.clone();
        self.status = Some(format!("Running MD on {name} ({production} ns)…"));
        let rx = self.run_job(job.id, spec_run, Box::new(move |ws, cx| ws.finish_run_md(job_id, name, cx)), cx);
        let mut text = format!(
            "Started MD job {job_id}: {:?} on {}, {} ns equilibration + {production} ns production at {temperature} K, {} fs step, {frames_per_ns} frames per ns.",
            run.resolution,
            if gpu { "the GPU (CPU if Docker has none)" } else { "the CPU" },
            run.equilibration_ns,
            run.timestep_fs
        );
        for w in &warnings {
            text.push_str(&format!("\n- {w}"));
        }
        if wait {
            return Ok(Started::Wait(rx));
        }
        text.push_str("\nIt runs on in the background; the trajectory loads into the scene as frames when it ends. md_status reports progress.");
        Ok(Started::Background(text))
    }

    /// Runs still going in a container of their own, after opening a project.
    ///
    /// Opening a project marks every job that was running as interrupted, because this app
    /// is not following them. A long MD run outlives the app that started it, though, so a
    /// container still working in a job's folder means that job really is running: say so,
    /// rather than inviting the user to start a second one beside it.
    pub(crate) fn restore_live_runs(&mut self, cx: &mut Context<Self>) {
        let Some(project) = &self.project else { return };
        let Ok(jobs) = project.jobs() else { return };
        let live: Vec<(Id, String, String)> = jobs
            .into_iter()
            // "paused" too: if the stop did not take, the run is still going and the row
            // must say so rather than offering to start a second one in the same folder.
            .filter(|j| j.tool == md::RUN_TOOL && matches!(j.status.as_str(), "interrupted" | "running" | "paused"))
            .filter_map(|job| {
                let container = jobs::job_container(project.root(), &job.dir())?;
                Some((job.id, container, self.md_run_name(&job)))
            })
            .collect();
        for (id, container, name) in live {
            self.status = Some(format!("MD job {id} is still running in container {container}: following it"));
            self.attach_job(id, container, Box::new(move |ws, cx| ws.finish_run_md(id, name, cx)), cx);
        }
    }

    /// What the built system is called, for the trajectory's title.
    fn md_run_name(&self, job: &project::Job) -> String {
        self.project
            .as_ref()
            .and_then(|project| {
                let build = job.params["build_job"].as_i64()?;
                let build = project.job(build).ok()??;
                build.params["spec"]["name"].as_str().map(str::to_string)
            })
            .unwrap_or_else(|| "system".into())
    }

    /// `Frames so far`: the trajectory as it stands, loaded into the scene, while the run goes on.
    ///
    /// A run of a microsecond takes days, and waiting for the end to see anything is no way
    /// to work. This reads the frames already written — in its own container, with its own
    /// log, writing none of the run's files — and loads them as the run's structure, replacing
    /// the one from the last time it was asked.
    pub(crate) fn snapshot_run_md(&mut self, id: Id, cx: &mut Context<Self>) {
        let prepared = (|| -> Result<(jobs::RunSpec, PathBuf)> {
            let project = self.project.as_ref().context("open a project first")?;
            let job = project.job(id)?.with_context(|| format!("no job {id}"))?;
            ensure!(job.tool == md::RUN_TOOL, "job {id} is a {} job, not an MD run", job.tool);
            let dir = project.job_path(&job);
            ensure!(dir.join(md::RUN_SPEC_FILE).exists(), "job {id} has no {}", md::RUN_SPEC_FILE);
            // This version's script: a job folder from an older version has no --snapshot.
            std::fs::write(dir.join("md_run.py"), md::SCRIPT_RUN)?;
            std::fs::write(dir.join("md_common.py"), md::SCRIPT_COMMON)?;
            let mut image = md::MD_RUN;
            image.gpu = false; // reading frames needs no GPU, and the run is using it
            Ok((
                jobs::RunSpec {
                    limits: jobs::Limits { cpus: Some(2), ..Default::default() },
                    image,
                    project_root: project.root().to_path_buf(),
                    job_dir: job.dir(),
                    command: format!("{} --snapshot", md::RunSpec::default().command()),
                    name: format!("openmols-snapshot-{}-{}", id, std::process::id()),
                },
                dir,
            ))
        })();
        let (spec, dir) = match prepared {
            Ok(both) => both,
            Err(e) => {
                self.status = Some(format!("{e:#}"));
                cx.notify();
                return;
            }
        };
        self.status = Some(format!("Reading the frames job {id} has written so far…"));
        cx.notify();
        cx.spawn(async move |this, cx| {
            let log = dir.join("snapshot.log");
            let code = crate::chat::blocking(move || jobs::run_logged(&spec, &log)).await;
            this.update(cx, |ws, cx| {
                match code {
                    Ok(0) => ws.show_md_snapshot(id, cx),
                    Ok(_) => {
                        let why = std::fs::read_to_string(dir.join("snapshot.log"))
                            .ok()
                            .and_then(|text| jobs::failure_reason(&text))
                            .unwrap_or_else(|| "see snapshot.log in the job folder".into());
                        ws.status = Some(format!("No frames from job {id}: {why}"));
                    }
                    Err(e) => ws.status = Some(format!("{e:#}")),
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// The snapshot's trajectory into the scene, as one structure per run that is replaced
    /// each time, so asking again does not fill the project with copies.
    fn show_md_snapshot(&mut self, id: Id, cx: &mut Context<Self>) {
        let outcome = (|| -> Result<(Id, String)> {
            let project = self.project.as_ref().context("project closed")?;
            let job = project.job(id)?.context("job record missing")?;
            let dir = project.job_path(&job);
            let topology = std::fs::read(dir.join(md::TRAJECTORY_TOPOLOGY)).context("the snapshot wrote no topology")?;
            let source = format!("md:job{id}-so-far");
            // The title stays as it is when the snapshot is taken again: how far the run has
            // got belongs in the job's row and the status line, not in a name that would go stale.
            let title = format!("{} MD, run so far", self.md_run_name(&job));
            let existing = project.structures()?.into_iter().find(|s| s.source.as_deref() == Some(&source));
            let entry = match existing {
                Some(entry) => {
                    // Same files, new contents: the scene entity is reloaded from them below.
                    std::fs::write(project.structure_path(&entry), &topology)?;
                    entry
                }
                None => project.add_structure_bytes(&format!("{}.pdb", slug(&title)), &topology, &title, Some(&source))?,
            };
            self.remember_md_metadata(entry.id, id, None, &format!("the frames MD job {id} has written so far"));
            let path = project.structure_path(&entry);
            std::fs::copy(dir.join(md::TRAJECTORY), path.with_extension("dcd")).context("copying the trajectory")?;
            let note = std::fs::read(dir.join("snapshot.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
                .map(|s| format!("Job {id}: {} frames to {} ns of {}", s["frames"], s["done_ns"], s["total_ns"]))
                .unwrap_or_else(|| format!("Job {id}: the frames written so far"));
            Ok((entry.id, note))
        })();
        match outcome {
            Ok((structure, note)) => {
                self.status = Some(note);
                // replace: the same structure already in the scene is swapped for the longer one.
                self.load_structure_async(structure, true, cx);
            }
            Err(e) => self.status = Some(format!("{e:#}")),
        }
    }

    /// Start an MD run again in the folder it already ran in.
    ///
    /// Every engine checkpoints and every run resumes (`md_run.py`), so a run killed by a
    /// reboot, a sleeping laptop or a Docker restart carries on from its last checkpoint
    /// instead of starting over. The run's own `run.json` is used again untouched: a
    /// resumed run is the same run, never a different length.
    pub(crate) fn resume_run_md(&mut self, id: Id, cx: &mut Context<Self>) {
        match self.prepare_resume_run_md(id) {
            Ok((spec_run, name, from)) => {
                self.status = Some(format!("Resuming MD job {id}{from}…"));
                // It is not paused any more, so the note saying where it paused must go.
                if let Some(project) = &self.project {
                    project.clear_job_result(id).ok();
                }
                // The receiver is for callers that wait; resuming from the panel does not.
                let _rx = self.run_job(id, spec_run, Box::new(move |ws, cx| ws.finish_run_md(id, name, cx)), cx);
            }
            Err(e) => self.status = Some(format!("{e:#}")),
        }
        cx.notify();
    }

    /// What `resume_run_md` needs, and the reasons it must not start: a run with no spec
    /// to run again, or one whose container is still going somewhere else.
    fn prepare_resume_run_md(&self, id: Id) -> Result<(jobs::RunSpec, String, String)> {
        let project = self.project.as_ref().context("open a project first")?;
        let job = project.job(id)?.with_context(|| format!("no job {id}"))?;
        ensure!(job.tool == md::RUN_TOOL, "job {id} is a {} job, not an MD run", job.tool);
        let dir = project.job_path(&job);
        ensure!(
            dir.join(md::RUN_SPEC_FILE).exists(),
            "job {id} never started: it has no {}, so there is nothing to carry on from",
            md::RUN_SPEC_FILE
        );
        if let Some(container) = jobs::job_container(project.root(), &job.dir()) {
            bail!("job {id} is still running, in container {container}: stop it before starting it again");
        }
        let run: md::RunSpec = serde_json::from_slice(&std::fs::read(dir.join(md::RUN_SPEC_FILE))?)?;
        // This version's scripts, so a resumed run gets any fix made since it started.
        std::fs::write(dir.join("md_run.py"), md::SCRIPT_RUN)?;
        std::fs::write(dir.join("md_common.py"), md::SCRIPT_COMMON)?;
        let mut image = md::MD_RUN;
        image.gpu = job.params["gpu"].as_bool().unwrap_or(true);
        let name = job.params["build_job"]
            .as_i64()
            .and_then(|build| project.job(build).ok().flatten())
            .and_then(|build| build.params["spec"]["name"].as_str().map(str::to_string))
            .unwrap_or_else(|| "system".into());
        let from = std::fs::read(dir.join(md::PROGRESS_FILE))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .map(|p| format!(" from {} ns of {}", p["done_ns"], p["total_ns"]))
            .unwrap_or_default();
        let spec_run = jobs::RunSpec {
            limits: Default::default(),
            image,
            project_root: project.root().to_path_buf(),
            job_dir: job.dir(),
            command: run.command(),
            name: format!("openmols-job-{}-{}", id, std::process::id()),
        };
        Ok((spec_run, name, from))
    }

    fn finish_run_md(&mut self, job: Id, name: String, cx: &mut Context<Self>) -> Result<(String, Value)> {
        let project = self.project.as_ref().context("project closed")?;
        let dir = project.job_path(&project.job(job)?.context("job record missing")?);
        if let Ok(why) = std::fs::read_to_string(dir.join(md::ERROR_FILE)) {
            bail!("{}", why.trim());
        }
        let run: Value = serde_json::from_slice(&std::fs::read(dir.join("run_summary.json")).context("the run wrote no summary (see the job log)")?)?;
        let topology = std::fs::read(dir.join(md::TRAJECTORY_TOPOLOGY)).context("the run wrote no trajectory topology")?;
        let title = format!("{name} MD");
        let entry = project.add_structure_bytes(&format!("{}.pdb", slug(&title)), &topology, &title, Some(&format!("md:job{job}")))?;
        self.remember_md_metadata(entry.id, job, Some(&run), &format!("the trajectory of MD job {job}"));
        // The trajectory sits beside its topology, where the loader looks for it.
        let path = project.structure_path(&entry);
        std::fs::copy(dir.join(md::TRAJECTORY), path.with_extension("dcd")).context("copying the trajectory into the project")?;
        let index = self.add_structure_to_scene(entry.id, cx)?;
        let frames = self.viewer.read(cx).entities()[index].structure.frame_count();
        let text = format!(
            "MD job {job} finished on {} ({} ns/day, {:.2} h): '{title}' is in the scene with {frames} frames of {} atoms \
             (water and ions left out; the full trajectory is {} in jobs/{job}). Use set_frame, fit_frames, or detect_pockets_ensemble on it.",
            run["platform"].as_str().unwrap_or("?"),
            run["ns_per_day"],
            run["hours"].as_f64().unwrap_or(0.0),
            run["atoms"],
            run["full_trajectory"].as_str().unwrap_or("?"),
        );
        self.status = Some(format!("MD of {name} finished: {frames} frames"));
        cx.notify();
        Ok((text, json!({ "structure_id": entry.id, "frames": frames })))
    }

    /// `md_status`: how far a run is.
    pub fn md_status_tool(&self, args: &Value) -> Result<String> {
        let project = self.project.as_ref().context("open a project first")?;
        let job = match args["job"].as_i64() {
            Some(id) => project.job(id)?.with_context(|| format!("no job {id}"))?,
            None => project
                .jobs()?
                .into_iter()
                .filter(|j| j.tool == md::RUN_TOOL || j.tool == md::TOOL)
                .max_by_key(|j| j.id)
                .context("no MD jobs in this project")?,
        };
        let dir = project.job_path(&job);
        let mut text = format!("Job {} ({}) is {}.", job.id, job.tool, job.status);
        if let Ok(p) = std::fs::read(dir.join(md::PROGRESS_FILE)).map_err(anyhow::Error::from).and_then(|b| Ok(serde_json::from_slice::<Value>(&b)?)) {
            text.push_str(&format!(
                " Phase {}: {} of {} ns",
                p["phase"].as_str().unwrap_or("?"),
                p["done_ns"],
                p["total_ns"]
            ));
            if let Some(rate) = p["ns_per_day"].as_f64() {
                text.push_str(&format!(", {rate:.1} ns/day"));
            }
            if let Some(eta) = p["eta_s"].as_f64().filter(|_| job.status == "running") {
                text.push_str(&format!(", about {:.1} h left", eta / 3600.0));
            }
            if let Some(platform) = p["platform"].as_str() {
                text.push_str(&format!(", on {platform}"));
            }
            text.push('.');
        }
        if let Ok(log) = std::fs::read_to_string(dir.join("log.txt")) {
            let tail: Vec<&str> = log.lines().filter(|l| !l.trim().is_empty()).rev().take(4).collect();
            if !tail.is_empty() {
                text.push_str("\nLog: ");
                text.push_str(&tail.into_iter().rev().collect::<Vec<_>>().join(" | "));
            }
        }
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_option_is_reachable_and_typos_are_named() {
        let s = spec_from_options(&json!({
            "resolution": "martini3", "engine": "gromacs", "padding_nm": 2.0, "cg_protein": "go",
            "membrane": { "lipids": [["POPC", 7.0], ["POPE", 3.0]], "placement": "peripheral" },
            "calvados": { "plddt_cutoff": 80.0 }
        }))
        .unwrap();
        assert_eq!(s.resolution, Resolution::Martini3);
        assert_eq!(s.padding_nm, 2.0);
        assert_eq!(s.membrane.as_ref().unwrap().lipids.len(), 2);
        // Partial CALVADOS settings keep the rest.
        assert_eq!(s.calvados.plddt_cutoff, 80.0);
        assert_eq!(s.calvados.temperature_k, 293.0);
        let e = spec_from_options(&json!({ "forcefield": "amber" })).unwrap_err().to_string();
        assert!(e.contains("forcefield") && e.contains("protein_ff"), "{e}");
        let e = spec_from_options(&json!({ "protein_ff": "opls" })).unwrap_err().to_string();
        assert!(e.contains("bad option"), "{e}");
        assert!(spec_from_options(&json!({ "components": [] })).is_err());
        assert_eq!(spec_from_options(&Value::Null).unwrap(), SystemSpec::default());
        let ranges = spec_from_options(&json!({ "calvados": { "domains": { "ranges": [[1, 120]] } } })).unwrap();
        assert_eq!(ranges.calvados.domains, md::DomainSource::Ranges(vec![(1, 120)]));
    }

    #[test]
    fn runs_default_to_a_thousand_frames_and_the_resolutions_step() {
        assert_eq!(run_defaults(Resolution::Martini3).0, 20.0);
        assert_eq!(run_defaults(Resolution::Calvados), (10.0, 0.0));
        assert_eq!(((DEFAULT_FRAMES / 100.0).round() as u32).clamp(1, 1000), 10);
    }
}
