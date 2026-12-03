//! Developer hook: run a list of assistant tool calls through the real
//! dispatch and log what each returned, to test the tools without a model.
//!
//! `OPENMOLS_TOOL_SCRIPT=steps.json OPENMOLS_TOOL_LOG=out.jsonl openmols`
//!
//! `steps.json` is `[{"tool": "list_entities", "args": {}}, ...]`. Two steps
//! exist only here: `create_project` / `open_project` (`{"name": "..."}`, a
//! folder in the projects directory) and `pause` (`{"ms": 500}`). Each result is one JSON line `{step, tool, args, ok,
//! output}`. `OPENMOLS_TOOL_EXIT=1` quits when the list is done.

use crate::chat::call_tool;
use crate::workspace::Workspace;
use gpui::Context;
use project::Project;
use serde_json::{Value, json};
use std::io::Write;
use std::time::Duration;

/// Longest output kept per step in the log.
const KEEP: usize = 6000;

impl Workspace {
    pub(crate) fn run_tool_script(&mut self, script: String, log: String, quit: bool, cx: &mut Context<Self>) {
        self.unattended = true;
        let steps: Vec<Value> = match std::fs::read_to_string(&script).ok().and_then(|t| serde_json::from_str(&t).ok()) {
            Some(steps) => steps,
            None => {
                eprintln!("OPENMOLS_TOOL_SCRIPT: cannot read a JSON list from {script}");
                return;
            }
        };
        cx.spawn(async move |this, cx| {
            // Let the window and renderer come up first.
            cx.background_executor().timer(Duration::from_millis(1500)).await;
            let mut out = std::fs::File::create(&log).ok();
            for (n, step) in steps.iter().enumerate() {
                let tool = step["tool"].as_str().unwrap_or_default().to_string();
                let args = step.get("args").cloned().unwrap_or_else(|| json!({}));
                let started = std::time::Instant::now();
                let result: anyhow::Result<String> = match tool.as_str() {
                    "pause" => {
                        cx.background_executor().timer(Duration::from_millis(args["ms"].as_u64().unwrap_or(500))).await;
                        Ok("paused".into())
                    }
                    "create_project" => this
                        .update(cx, |ws, cx| {
                            let name = args["name"].as_str().unwrap_or("script");
                            let root = ws.config.projects_dir.join(name);
                            let project = Project::create(&root, name)?;
                            ws.set_project(project, cx);
                            Ok(format!("created {}", root.display()))
                        })
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("workspace closed"))),
                    "open_project" => this
                        .update(cx, |ws, cx| {
                            let name = args["name"].as_str().unwrap_or("script");
                            let root = ws.config.projects_dir.join(name);
                            ws.open_project(root.clone(), cx);
                            ws.project.as_ref().map(|_| format!("opened {}", root.display())).ok_or_else(|| anyhow::anyhow!("could not open {}", root.display()))
                        })
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("workspace closed"))),
                    _ => call_tool(&this, &tool, &args, cx).await,
                };
                let (ok, text) = match result {
                    Ok(t) => (true, t),
                    Err(e) => (false, format!("{e:#}")),
                };
                let text: String = if text.chars().count() > KEEP { text.chars().take(KEEP).collect::<String>() + "…" } else { text };
                let line = json!({
                    "step": n,
                    "tool": tool,
                    "args": args,
                    "ok": ok,
                    "seconds": (started.elapsed().as_secs_f64() * 10.0).round() / 10.0,
                    "output": text,
                });
                if let Some(f) = out.as_mut() {
                    let _ = writeln!(f, "{line}");
                    let _ = f.flush();
                }
            }
            if quit {
                cx.update(|cx| cx.quit()).ok();
            }
        })
        .detach();
    }
}
