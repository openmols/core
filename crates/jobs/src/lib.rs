//! Running external tools in Docker containers.
//!
//! Every tool (pyKVFinder, FRODOCK, GROMACS, …) has a [`ToolImage`] whose
//! Dockerfile is embedded in the binary and built locally on demand. A job runs
//! one shell command in that image with the project folder mounted at `/work`
//! and the job's own folder (`jobs/<id>/`) as the working directory. Output is
//! streamed to `jobs/<id>/log.txt`.
//!
//! Everything here is blocking; callers run it on a background thread.

pub mod autodock;
pub mod fragment;
pub mod molbuild;
pub mod rosetta;
pub mod frodock;
pub mod kvfinder;
pub mod md;
pub mod gpu;

use anyhow::{Context, Result, bail};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Terms of software that is free only under conditions, shown to the user and
/// accepted by them before the image is downloaded. openmols never accepts on
/// anyone's behalf and never republishes such images.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Licence {
    /// Stored in the user's settings once accepted, e.g. `rosetta`.
    pub key: &'static str,
    pub name: &'static str,
    /// What the terms mean in practice, in a sentence or two.
    pub summary: &'static str,
    pub url: &'static str,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ToolImage {
    /// Short id used in job records, e.g. `pykvfinder`.
    pub tool: &'static str,
    pub label: &'static str,
    /// Image tag; bump the version when the Dockerfile changes.
    pub tag: &'static str,
    /// Where CI publishes the same image (same version as `tag`). Pulled on
    /// first use instead of building. `needs_context` images (FRODOCK) are
    /// only published while the maintainers have permission to redistribute
    /// them; when the pull fails they are built from the user's own copy.
    pub registry: Option<&'static str>,
    pub dockerfile: &'static str,
    pub gpu: bool,
    /// The tool only runs on the GPU: there is no CPU fallback, so a job must
    /// be refused rather than started without one. GROMACS and OpenMM, by
    /// contrast, simply run slower on the CPU.
    pub gpu_only: bool,
    /// Platform to pull, e.g. `linux/amd64`; `None` takes the machine's own
    /// (the image must then publish one for it).
    pub platform: Option<&'static str>,
    /// Terms to accept before the first download.
    pub licence: Option<Licence>,
    /// Approximate download, MB, for telling the user before they commit.
    pub download_mb: Option<u32>,
    /// Built from a folder the user supplies (software we must not download
    /// or redistribute).
    pub needs_context: bool,
    pub description: &'static str,
}

impl ToolImage {
    /// Published by someone else and only ever pulled: there is no Dockerfile.
    pub fn pull_only(&self) -> bool {
        self.dockerfile.is_empty()
    }
}

pub const PYKVFINDER: ToolImage = ToolImage {
    tool: "pykvfinder",
    label: "pyKVFinder",
    tag: "openmols/pykvfinder:1",
    registry: Some("ghcr.io/openmols/pykvfinder:1"),
    dockerfile: include_str!("../../../docker/pykvfinder/Dockerfile"),
    gpu: false,
    gpu_only: false,
    platform: Some("linux/amd64"),
    licence: None,
    download_mb: None,
    needs_context: false,
    description: "Cavity detection and characterisation (GPL-3.0)",
};

pub const FRODOCK: ToolImage = ToolImage {
    tool: "frodock",
    label: "FRODOCK",
    tag: "openmols/frodock:1",
    registry: Some("ghcr.io/openmols/frodock:1"),
    dockerfile: include_str!("../../../docker/frodock/Dockerfile"),
    gpu: false,
    gpu_only: false,
    platform: Some("linux/amd64"),
    licence: None,
    download_mb: None,
    needs_context: true,
    description: "Protein-protein docking, built from your own copy (no licence published)",
};

pub const AUTODOCK: ToolImage = ToolImage {
    tool: "autodock",
    label: "AutoDock",
    tag: "openmols/autodock:1",
    registry: Some("ghcr.io/openmols/autodock:1"),
    dockerfile: include_str!("../../../docker/autodock/Dockerfile"),
    gpu: false,
    gpu_only: false,
    platform: Some("linux/amd64"),
    licence: None,
    download_mb: None,
    needs_context: false,
    description: "AutoDock Vina and AutoDock4 docking, with covalent (flexible side-chain) docking (Apache-2.0 / GPL-2.0)",
};

/// AutoDock-GPU: the same preparation as [`AUTODOCK`], with AutoDock4's scoring
/// function run on the GPU. Needs an NVIDIA GPU Docker can reach
/// ([`gpu::detect`]); without one `docker run --gpus all` refuses outright, so
/// the app must check before offering it.
pub const AUTODOCK_GPU: ToolImage = ToolImage {
    tool: "autodock-gpu",
    label: "AutoDock-GPU",
    tag: "openmols/autodock-gpu:1",
    registry: Some("ghcr.io/openmols/autodock-gpu:1"),
    dockerfile: include_str!("../../../docker/autodock-gpu/Dockerfile"),
    gpu: true,
    gpu_only: true,
    platform: Some("linux/amd64"),
    licence: None,
    download_mb: Some(2000),
    needs_context: false,
    description: "AutoDock4 scoring on the GPU, for screening many molecules against one site (Apache-2.0 / GPL-2.0)",
};

/// Rosetta, from RosettaCommons' own image. Pinned to a weekly release so a
/// result can be reproduced; `latest` would change under it.
pub const ROSETTA: ToolImage = ToolImage {
    tool: "rosetta",
    label: "Rosetta",
    tag: "openmols/rosetta:420",
    registry: Some("rosettacommons/rosetta:serial-420"),
    dockerfile: "",
    gpu: false,
    gpu_only: false,
    // Published for amd64 and arm64: Apple-silicon Macs run it natively.
    platform: None,
    licence: Some(Licence {
        key: "rosetta",
        name: "Rosetta Software Non-Commercial License",
        summary: "Free for academic and non-commercial use. Commercial use, including fee-for-service work by \
                  academic groups, needs a paid licence from the University of Washington (license@uw.edu).",
        url: "https://github.com/RosettaCommons/rosetta/blob/main/LICENSE.md",
    }),
    download_mb: Some(2200),
    needs_context: false,
    description: "Rosetta protein-protein docking and interface analysis (RosettaCommons image, non-commercial licence)",
};

/// Images openmols builds and publishes itself.
pub const TOOLS: &[ToolImage] =
    &[PYKVFINDER, FRODOCK, AUTODOCK, AUTODOCK_GPU, md::MD_BUILD, md::MD_MARTINI, md::CALVADOS, md::MD_RUN];

/// Images published by others, pulled from their registry, never ours.
pub const THIRD_PARTY: &[ToolImage] = &[ROSETTA];

pub fn tool(name: &str) -> Option<&'static ToolImage> {
    TOOLS.iter().chain(THIRD_PARTY).find(|t| t.tool == name)
}

pub(crate) fn docker() -> Command {
    let mut cmd = Command::new("docker");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Docker server version, or an error explaining that Docker isn't running.
pub fn docker_version() -> Result<String> {
    let out = docker()
        .args(["version", "--format", "{{.Server.Version}}"])
        .output()
        .context("Docker is not installed or not on PATH")?;
    if !out.status.success() {
        bail!(
            "Docker is not running — start Docker Desktop ({})",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// CPUs and memory (MB) Docker gives its containers, which is less than the
/// machine has on Docker Desktop. Sizes a run so it does not fail after hours.
pub fn docker_resources() -> Result<(u32, u32)> {
    let out = docker()
        .args(["info", "--format", "{{.NCPU}} {{.MemTotal}}"])
        .output()
        .context("asking Docker for its resources")?;
    if !out.status.success() {
        bail!("docker info failed: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    parse_resources(&String::from_utf8_lossy(&out.stdout))
}

fn parse_resources(text: &str) -> Result<(u32, u32)> {
    let mut parts = text.split_whitespace();
    let cpus: u32 = parts.next().and_then(|v| v.parse().ok()).context("no CPU count in docker info")?;
    let bytes: u64 = parts.next().and_then(|v| v.parse().ok()).context("no memory in docker info")?;
    Ok((cpus, (bytes / (1024 * 1024)) as u32))
}

pub fn image_present(image: &ToolImage) -> bool {
    docker()
        .args(["image", "inspect", "--format", "{{.Id}}", image.tag])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Make `image` available locally: already there, else pulled from the
/// project's registry, else built from its Dockerfile.
///
/// A pull that fails (offline, the package not public yet, an unsupported
/// platform) is not an error: the reason goes to `pull.log` beside `log` and
/// the image is built locally instead.
pub fn ensure_image(image: &ToolImage, context: Option<&Path>, log: &Path) -> Result<()> {
    if image_present(image) {
        return Ok(());
    }
    if let Some(registry) = image.registry {
        let pull_log = log.with_file_name("pull.log");
        let pulled = pull_image(image, registry, &pull_log);
        if pulled.is_ok() {
            return Ok(());
        }
        if image.pull_only() {
            let why = std::fs::read_to_string(&pull_log).unwrap_or_default();
            let why = why.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("no details").trim().to_string();
            bail!("could not download {registry}: {why} (check your network and Docker; details in {})", pull_log.display());
        }
    }
    build_image(image, context, log)
}

/// `docker pull` the published image and tag it with the local name.
///
/// Our own images are published for linux/amd64; asking for it explicitly lets
/// Apple-silicon Macs (which run it under emulation) pull it too. Images that
/// publish more platforms leave it to Docker.
fn pull_image(image: &ToolImage, registry: &str, log: &Path) -> Result<()> {
    let log_file = File::create(log).with_context(|| format!("creating {}", log.display()))?;
    let mut pull = docker();
    pull.arg("pull");
    if let Some(platform) = image.platform {
        pull.args(["--platform", platform]);
    }
    let status = pull
        .arg(registry)
        .stdout(log_file.try_clone()?)
        .stderr(log_file)
        .status()
        .context("starting docker pull")?;
    if !status.success() {
        bail!("docker pull {registry} failed (see {})", log.display());
    }
    let tagged = docker()
        .args(["tag", registry, image.tag])
        .status()
        .context("tagging the pulled image")?;
    if !tagged.success() {
        bail!("could not tag {registry} as {}", image.tag);
    }
    Ok(())
}

/// `docker build` the image from its embedded Dockerfile, logging to `log`.
///
/// `context` is the build context folder. Images that set `needs_context`
/// require one: that is the copy of the tool you supply, which openmols never
/// downloads. Other images build from the Dockerfile alone.
pub fn build_image(image: &ToolImage, context: Option<&Path>, log: &Path) -> Result<()> {
    if image.pull_only() {
        bail!("the {} image is published by its authors and cannot be built here", image.label);
    }
    if image.needs_context && context.is_none() {
        bail!(
            "the {} image could not be downloaded, and it can only be built from your own copy of the software — set its folder in Settings → Tools",
            image.label
        );
    }
    if let Some(dir) = context
        && !dir.is_dir()
    {
        bail!("{} is not a folder", dir.display());
    }
    let log_file = File::create(log).with_context(|| format!("creating {}", log.display()))?;
    let mut cmd = docker();
    cmd.args(["build", "--progress", "plain", "-t", image.tag, "-f", "-"]);
    match context {
        Some(dir) => cmd.arg(dir),
        None => cmd.arg("-"),
    };
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(log_file.try_clone()?)
        .stderr(log_file)
        .spawn()
        .context("starting docker build")?;
    child
        .stdin
        .take()
        .context("docker stdin")?
        .write_all(image.dockerfile.as_bytes())?;
    let status = child.wait()?;
    if !status.success() {
        bail!("docker build of {} failed (see {})", image.tag, log.display());
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct RunSpec {
    pub image: ToolImage,
    /// Project folder on the host, mounted at `/work`.
    pub project_root: PathBuf,
    /// Job folder relative to the project root, e.g. `jobs/12`.
    pub job_dir: String,
    /// Shell command run with `sh -c` inside the job folder.
    pub command: String,
    /// Container name, used to cancel the job.
    pub name: String,
    pub limits: Limits,
}

/// What a container may use, and what it can see besides the project.
#[derive(Clone, Debug, Default)]
pub struct Limits {
    /// CPU cores (`docker run --cpus`).
    pub cpus: Option<u32>,
    /// Memory ceiling in MB (`docker run --memory`).
    pub memory_mb: Option<u32>,
    /// Extra folders to mount: `(host, container)`.
    pub mounts: Vec<(PathBuf, String)>,
}

impl RunSpec {
    pub fn host_dir(&self) -> PathBuf {
        self.project_root.join(&self.job_dir)
    }

    pub fn log_path(&self) -> PathBuf {
        self.host_dir().join("log.txt")
    }
}

/// Run a job to completion, streaming output to `<job>/log.txt`.
/// Returns the container's exit code.
pub fn run(spec: &RunSpec) -> Result<i32> {
    run_logged(spec, &spec.log_path())
}

/// As [`run`], with the output written where you say.
///
/// A job's own log is `log.txt`; something run beside a job that is still going (reading
/// its trajectory, say) must write elsewhere, or it would overwrite the live log.
pub fn run_logged(spec: &RunSpec, log_path: &Path) -> Result<i32> {
    std::fs::create_dir_all(spec.host_dir())?;
    let mut log = File::create(log_path)?;
    writeln!(log, "$ {}\n", spec.command)?;
    let mut cmd = docker();
    cmd.args(["run", "--rm", "--name", &spec.name])
        .arg("--mount")
        .arg(format!(
            "type=bind,source={},target=/work",
            spec.project_root.display()
        ))
        .args(["-w", &format!("/work/{}", spec.job_dir.replace('\\', "/"))]);
    if spec.image.gpu {
        cmd.args(["--gpus", "all"]);
    }
    if let Some(cpus) = spec.limits.cpus {
        cmd.args(["--cpus", &cpus.to_string()]);
    }
    if let Some(mb) = spec.limits.memory_mb {
        cmd.args(["--memory", &format!("{mb}m")]);
    }
    for (host, container) in &spec.limits.mounts {
        cmd.arg("--mount").arg(format!("type=bind,source={},target={container}", host.display()));
    }
    cmd.args([spec.image.tag, "sh", "-c", &spec.command]);
    let status = cmd
        .stdout(log.try_clone()?)
        .stderr(log.try_clone()?)
        .status()
        .context("starting docker run")?;
    let code = status.code().unwrap_or(-1);
    writeln!(log, "\n[exit code {code}]")?;
    Ok(code)
}

/// Wait for a container to stop, and give its exit code.
///
/// For following a job this app did not start: a long run outlives the app that launched
/// it, and the next app to open the project can take it over from here. A container that
/// has already stopped answers at once.
pub fn wait(name: &str) -> Result<i32> {
    let out = docker().args(["wait", name]).stderr(Stdio::null()).output().context("docker wait")?;
    let text = String::from_utf8_lossy(&out.stdout);
    text.trim().lines().last().and_then(|l| l.trim().parse().ok()).with_context(|| {
        format!("docker wait {name} said {:?}", text.trim())
    })
}

/// Stop a running job's container (cancellation).
pub fn stop(name: &str) -> Result<()> {
    stop_within(name, 2)
}

/// Stop it, giving the tool `grace` seconds to put itself away before it is killed.
///
/// Worth waiting for when the tool answers the signal usefully: GROMACS finishes the
/// step it is on and writes a checkpoint, so the run carries on from where it stopped
/// instead of from its last periodic checkpoint.
pub fn stop_within(name: &str, grace: u32) -> Result<()> {
    let status = docker()
        .args(["stop", "-t", &grace.to_string(), name])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()?;
    if !status.success() {
        bail!("could not stop container {name}");
    }
    Ok(())
}

/// The running container working in a job's folder, if there is one.
///
/// A job started by an earlier run of the app, or by hand, keeps going after the
/// app that started it has gone: its row then says `interrupted` while the work
/// carries on. Before starting such a job again, ask this — two containers in one
/// folder would write over each other's files.
pub fn job_container(project_root: &Path, job_dir: &str) -> Option<String> {
    let listed = docker().args(["ps", "-q"]).stderr(Stdio::null()).output().ok()?;
    let ids: Vec<String> = String::from_utf8_lossy(&listed.stdout).split_whitespace().map(str::to_string).collect();
    if ids.is_empty() {
        return None;
    }
    let out = docker().arg("inspect").args(&ids).stderr(Stdio::null()).output().ok()?;
    let containers: serde_json::Value = serde_json::from_slice(&out.stdout).ok()?;
    containers
        .as_array()?
        .iter()
        .find(|c| works_in(c, project_root, job_dir))
        .and_then(|c| c["Name"].as_str())
        .map(|n| n.trim_start_matches('/').to_string())
}

/// Whether a container Docker describes is working in this job's folder: the
/// project mounted at /work, and /work/<job dir> as its working directory.
fn works_in(container: &serde_json::Value, project_root: &Path, job_dir: &str) -> bool {
    let same = |a: &str, b: &str| a.replace('\\', "/").trim_end_matches('/').eq_ignore_ascii_case(b.replace('\\', "/").trim_end_matches('/'));
    let wanted = format!("/work/{}", job_dir.replace('\\', "/"));
    if !same(container["Config"]["WorkingDir"].as_str().unwrap_or_default(), &wanted) {
        return false;
    }
    container["Mounts"].as_array().is_some_and(|mounts| {
        mounts.iter().any(|m| {
            m["Destination"].as_str() == Some("/work")
                && m["Source"].as_str().is_some_and(|s| same(s, &project_root.to_string_lossy()))
        })
    })
}

/// Why a job failed, in the words the tool itself used, from its log.
///
/// The scripts say it in a few ways: `AutoDock step failed: …`, `ERROR: …`,
/// argparse's `prog: error: …`, a Python traceback's last line. The first
/// kind found, last occurrence, wins; otherwise the last line of output.
pub fn failure_reason(log: &str) -> Option<String> {
    let lines: Vec<&str> = log
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("[exit code"))
        .collect();
    let find = |pick: &dyn Fn(&str) -> Option<String>| lines.iter().rev().find_map(|l| pick(l));
    let reason = find(&|l| l.split_once("step failed:").map(|(_, r)| r.trim().to_string()))
        .or_else(|| find(&|l| l.strip_prefix("ERROR:").map(|r| r.trim().to_string())))
        .or_else(|| find(&|l| l.split_once(": error:").map(|(_, r)| r.trim().to_string())))
        .or_else(|| {
            find(&|l| {
                let (name, _) = l.split_once(':')?;
                (name.ends_with("Error") || name.ends_with("Exception")).then(|| l.to_string())
            })
        })
        .or_else(|| lines.last().map(|l| l.to_string()))?;
    Some(reason.chars().take(300).collect())
}

/// Last `lines` lines of a job log (for the UI).
pub fn log_tail(path: &Path, lines: usize) -> String {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The app pulls `registry` and CI publishes it: the names, versions and
    /// licence labels have to agree, or users would pull something stale.
    #[test]
    fn published_images_match_the_app_and_ci() {
        let workflow = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.github/workflows/containers.yml"),
        )
        .expect("the containers workflow exists");
        let version = workflow
            .lines()
            .find_map(|l| l.trim().strip_prefix("IMAGE_VERSION:"))
            .map(|v| v.trim().trim_matches('"').to_string())
            .expect("the workflow sets IMAGE_VERSION");
        for t in TOOLS {
            match t.registry {
                Some(registry) => {
                    assert_eq!(registry, format!("ghcr.io/openmols/{}:{version}", t.tool), "{}", t.tool);
                    assert!(t.tag.ends_with(&format!(":{version}")), "{}: local tag out of step", t.tool);
                    assert!(workflow.contains(t.tool), "{} is not built by the containers workflow", t.tool);
                    assert!(t.dockerfile.contains("org.opencontainers.image.licenses"), "{}: no licence label", t.tool);
                    assert!(t.dockerfile.contains("org.opencontainers.image.source"), "{}: no source label", t.tool);
                }
                // Without a published image the only way to get one is the user's own copy.
                None => assert!(t.needs_context, "{} has no registry image and no user copy", t.tool),
            }
            // Software that needs a user copy is only published behind an explicit switch,
            // so nobody redistributes it by accident.
            if t.needs_context {
                assert!(workflow.contains("vars.PUBLISH_"), "{} must be published behind a PUBLISH_* switch", t.tool);
            }
        }
    }

    /// Third-party images are pulled from their authors and never published
    /// by us, so they must not appear in our container workflow.
    #[test]
    fn third_party_images_are_pulled_never_published() {
        let workflow = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.github/workflows/containers.yml"),
        )
        .expect("the containers workflow exists");
        for t in THIRD_PARTY {
            let registry = t.registry.expect("a third-party image has a registry");
            assert!(t.pull_only(), "{}: third-party images have no Dockerfile of ours", t.tool);
            assert!(!registry.starts_with("ghcr.io/openmols"), "{}", t.tool);
            assert!(!workflow.contains(t.tool), "{} must not be published by our workflow", t.tool);
            // The local tag names the release the registry tag pins.
            let release: String = registry.chars().rev().take_while(|c| c.is_ascii_digit()).collect::<String>().chars().rev().collect();
            assert!(t.tag.ends_with(&format!(":{release}")), "{}: local tag and registry release differ", t.tool);
            // Terms that bind the user are shown first.
            assert!(t.licence.is_some(), "{} needs its terms accepted before download", t.tool);
        }
    }

    #[test]
    fn pull_only_images_cannot_be_built() {
        let log = std::env::temp_dir().join("openmols-pull-only.log");
        let err = build_image(&ROSETTA, None, &log).unwrap_err().to_string();
        assert!(err.contains("published by its authors"), "{err}");
    }

    #[test]
    fn failures_are_explained_in_the_tools_own_words() {
        // Logs of real failed jobs.
        let autodock = "1 molecule converted\nno acrylamide group found in the ligand\nAutoDock step failed: the ligand has no acrylamide group to bond with\n\n[exit code 1]\n";
        assert_eq!(failure_reason(autodock).unwrap(), "the ligand has no acrylamide group to bond with");
        let kvfinder = "\nUsage: pyKVFinder [-h] [-v]\n                  (<.pdb> | <.xyz>)\npyKVFinder: error: argument -o/--probe_out: -1.0 is not a positive floating-point.\n\n[exit code 2]\n";
        assert_eq!(failure_reason(kvfinder).unwrap(), "argument -o/--probe_out: -1.0 is not a positive floating-point.");
        let rosetta = "prepacking\nERROR: prepacking wrote no structure (see logs/prepack_1.log)\n[exit code 1]";
        assert_eq!(failure_reason(rosetta).unwrap(), "prepacking wrote no structure (see logs/prepack_1.log)");
        let python = "Traceback (most recent call last):\n  File \"x.py\", line 3, in <module>\nValueError: could not parse the ligand\n[exit code 1]";
        assert_eq!(failure_reason(python).unwrap(), "ValueError: could not parse the ligand");
        // Nothing recognisable: the last thing it said.
        assert_eq!(failure_reason("starting\nkilled\n[exit code 137]").unwrap(), "killed");
        assert_eq!(failure_reason("\n[exit code 1]\n"), None);
    }

    #[test]
    fn reads_docker_resources() {
        // What `docker info` printed on the machine this was written on.
        assert_eq!(parse_resources("24 16300003328\n").unwrap(), (24, 15_544));
        assert!(parse_resources("nonsense").is_err());
    }

    #[test]
    fn dockerfiles_are_embedded() {
        for t in TOOLS {
            assert!(t.dockerfile.contains("FROM "), "{}", t.tool);
            assert!(t.tag.starts_with("openmols/"));
        }
        assert_eq!(tool("pykvfinder"), Some(&PYKVFINDER));
    }

    #[test]
    fn context_images_refuse_to_build_without_one() {
        let log = std::env::temp_dir().join("openmols-frodock-guard.log");
        let err = build_image(&FRODOCK, None, &log).unwrap_err().to_string();
        assert!(err.contains("your own copy"), "{err}");
        // A context that does not exist is reported too.
        let missing = std::path::Path::new("definitely-not-a-folder-12345");
        let err = build_image(&FRODOCK, Some(missing), &log).unwrap_err().to_string();
        assert!(err.contains("not a folder"), "{err}");
    }

    #[test]
    fn a_container_is_recognised_by_the_folder_it_works_in() {
        let root = Path::new("C:/Users/x/projects/p1");
        let container = |workdir: &str, source: &str| {
            serde_json::json!({
                "Name": "/openmols-job-9-123",
                "Config": {"WorkingDir": workdir},
                "Mounts": [{"Destination": "/work", "Source": source}],
            })
        };
        assert!(works_in(&container("/work/jobs/9", "C:/Users/x/projects/p1"), root, "jobs/9"));
        // Docker reports the path the way it was given: either separator, either case.
        assert!(works_in(&container("/work/jobs/9", "C:\\Users\\X\\Projects\\p1"), root, "jobs\\9"));
        // A different job of the same project, and the same job of another project.
        assert!(!works_in(&container("/work/jobs/10", "C:/Users/x/projects/p1"), root, "jobs/9"));
        assert!(!works_in(&container("/work/jobs/9", "C:/Users/x/projects/p2"), root, "jobs/9"));
        // Mounted somewhere else: not this project's folder.
        let elsewhere = serde_json::json!({
            "Name": "/other",
            "Config": {"WorkingDir": "/work/jobs/9"},
            "Mounts": [{"Destination": "/data", "Source": "C:/Users/x/projects/p1"}],
        });
        assert!(!works_in(&elsewhere, root, "jobs/9"));
    }

    /// Needs Docker and the image; run with `cargo test -p jobs -- --ignored`.
    #[test]
    #[ignore]
    fn runs_a_command_in_the_image() {
        let root = std::env::temp_dir().join("openmols-jobs-test");
        std::fs::create_dir_all(&root).unwrap();
        let spec = RunSpec {
            limits: Limits::default(),
            image: PYKVFINDER,
            project_root: root.clone(),
            job_dir: "jobs/1".into(),
            command: "echo hello > out.txt && pyKVFinder --version".into(),
            name: "openmols-test-job".into(),
        };
        assert_eq!(run(&spec).unwrap(), 0);
        assert_eq!(std::fs::read_to_string(root.join("jobs/1/out.txt")).unwrap().trim(), "hello");
    }
}
