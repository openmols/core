//! Whether Docker can run containers on an NVIDIA GPU here.
//!
//! Two things must hold: the computer has an NVIDIA GPU with its driver
//! (`nvidia-smi` lists it), and Docker can hand it to containers (the NVIDIA
//! Container Toolkit on Linux; WSL 2 GPU support in Docker Desktop on
//! Windows). The second is tested by starting a container with `--gpus all`:
//! Docker refuses before running anything when it cannot.

use std::process::{Command, Stdio};

use crate::docker;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Gpu {
    /// Docker can use this GPU (its name and memory, from `nvidia-smi`).
    Available(String),
    /// Why it cannot: no NVIDIA GPU, or Docker cannot reach it.
    Unavailable(String),
}

impl Gpu {
    pub fn usable(&self) -> bool {
        matches!(self, Gpu::Available(_))
    }

    /// One line for the settings and the job log.
    pub fn describe(&self) -> String {
        match self {
            Gpu::Available(name) => format!("NVIDIA GPU for Docker: {name} ✓"),
            Gpu::Unavailable(why) => format!("no GPU for Docker: {why}; GPU jobs run on the CPU"),
        }
    }
}

/// `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader` output, as
/// "NVIDIA GeForce RTX 4070 Laptop GPU (8 GB)"; several GPUs are joined.
pub fn parse_nvidia_smi(out: &str) -> Option<String> {
    let gpus: Vec<String> = out
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|line| {
            let mut parts = line.split(',').map(str::trim);
            let name = parts.next().unwrap_or_default().to_string();
            let memory = parts
                .next()
                .and_then(|m| m.trim_end_matches("MiB").trim().parse::<f64>().ok())
                .map(|mib| format!(" ({:.0} GB)", mib / 1024.0))
                .unwrap_or_default();
            format!("{name}{memory}")
        })
        .filter(|g| !g.trim().is_empty())
        .collect();
    (!gpus.is_empty()).then(|| gpus.join(", "))
}

/// Docker's refusal to start a container on the GPU, put plainly; `None` if
/// the text says nothing about it.
pub fn driver_error(text: &str) -> Option<String> {
    let lower = text.to_lowercase();
    let refused = [
        "could not select device driver",
        "nvidia-container-cli",
        "unknown or invalid runtime name: nvidia",
        "no known gpu vendor found",
        "failed to discover gpu vendor",
    ];
    refused.iter().any(|p| lower.contains(p)).then(|| {
        if cfg!(windows) {
            "Docker Desktop cannot reach the GPU (use the WSL 2 backend and a current NVIDIA driver)".to_string()
        } else {
            "Docker cannot reach the GPU (install the NVIDIA Container Toolkit and restart Docker)".to_string()
        }
    })
}

fn host_gpu() -> Option<String> {
    let mut cmd = Command::new("nvidia-smi");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd.args(["--query-gpu=name,memory.total", "--format=csv,noheader"]).stderr(Stdio::null()).output().ok()?;
    out.status.success().then(|| parse_nvidia_smi(&String::from_utf8_lossy(&out.stdout))).flatten()
}

/// An image already here to test with: one of ours (it has `true`), else none.
fn probe_image() -> Option<String> {
    let out = docker().args(["images", "--format", "{{.Repository}}:{{.Tag}}"]).stderr(Stdio::null()).output().ok()?;
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .find(|i| i.starts_with("openmols/") || i.starts_with("ghcr.io/openmols/") || i.starts_with("mambaorg/micromamba"))
        .map(str::to_string)
}

/// Find out, taking a second or two. Call only when Docker is running.
pub fn detect() -> Gpu {
    let Some(name) = host_gpu() else {
        return Gpu::Unavailable("no NVIDIA GPU found (nvidia-smi is missing or lists none)".into());
    };
    // With one of our images, `true` is enough; without, Docker's tiny test image.
    let mut cmd = docker();
    cmd.args(["run", "--rm", "--gpus", "all"]);
    match probe_image() {
        Some(image) => cmd.args(["--entrypoint", "true", &image]),
        None => cmd.arg("hello-world"),
    };
    match cmd.stdout(Stdio::null()).output() {
        Ok(out) if out.status.success() => Gpu::Available(name),
        Ok(out) => {
            let err = String::from_utf8_lossy(&out.stderr);
            Gpu::Unavailable(driver_error(&err).unwrap_or_else(|| {
                let last = err.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("unknown error").trim().to_string();
                format!("a test container with --gpus all failed: {last}")
            }))
        }
        Err(e) => Gpu::Unavailable(format!("could not run docker: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_nvidia_smi() {
        assert_eq!(
            parse_nvidia_smi("NVIDIA GeForce RTX 4070 Laptop GPU, 8188 MiB\n").as_deref(),
            Some("NVIDIA GeForce RTX 4070 Laptop GPU (8 GB)")
        );
        assert_eq!(parse_nvidia_smi("A100, 40960 MiB\nA100, 40960 MiB").as_deref(), Some("A100 (40 GB), A100 (40 GB)"));
        assert_eq!(parse_nvidia_smi("  \n"), None);
    }

    /// Needs Docker running: `cargo test -p jobs gpu -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn detects_this_computers_gpu() {
        println!("{}", detect().describe());
    }

    #[test]
    fn recognises_dockers_gpu_refusals() {
        for text in [
            "docker: Error response from daemon: could not select device driver \"\" with capabilities: [[gpu]].",
            "nvidia-container-cli: initialization error: WSL environment detected but no adapters were found: unknown.",
        ] {
            assert!(driver_error(text).is_some(), "{text}");
        }
        assert!(driver_error("ERROR: the minimised energy is positive").is_none());
        assert!(Gpu::Unavailable("x".into()).describe().contains("CPU"));
        assert!(Gpu::Available("RTX".into()).usable());
    }
}
