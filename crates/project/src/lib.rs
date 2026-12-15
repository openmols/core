//! Discovery-campaign projects.
//!
//! A project is a self-contained folder:
//!
//! ```text
//! my-campaign/
//!   project.db        SQLite: structures and what each one is, views,
//!                     conversations, notes, jobs, interaction networks
//!   structures/       copies of every structure added to the project
//! ```
//!
//! The crate is UI-agnostic: view state and chat messages are stored as JSON
//! documents whose schema belongs to the application.

pub mod metadata;

pub use metadata::{Kind, Metadata, Origin};

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const DB_FILE: &str = "project.db";
const STRUCTURES_DIR: &str = "structures";
const JOBS_DIR: &str = "jobs";
const SCHEMA_VERSION: i64 = 1;

pub type Id = i64;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct StructureEntry {
    pub id: Id,
    pub name: String,
    /// Path relative to the project root.
    pub file: String,
    /// Where it came from, e.g. `rcsb:1HSG` or the original path.
    pub source: Option<String>,
    pub added_at: i64,
}

/// How one structure was made from another in the Build tab.
#[derive(Clone, Debug, PartialEq)]
pub struct EditEntry {
    pub structure_id: Id,
    /// The structure this was grown or re-shaped from. `None` once the parent
    /// has been deleted, which turns this version into a root.
    pub parent_id: Option<Id>,
    /// `attach`, `twist` or `minimise`.
    pub kind: String,
    /// What the panel shows: the fragment, the bond, the angle.
    pub detail: serde_json::Value,
    /// kcal/mol, once a scoring job has run.
    pub score: Option<f32>,
    /// How `score` was obtained: `score` for the pose as it stands,
    /// `minimise` after a local minimisation. The two are not comparable.
    pub score_run: Option<String>,
    pub score_job: Option<Id>,
    pub created_at: i64,
}

/// A structure together with the edit that produced it, if any.
#[derive(Clone, Debug, PartialEq)]
pub struct Version {
    pub structure: StructureEntry,
    /// `None` for a root: something fetched, built or imported outright.
    pub edit: Option<EditEntry>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ViewEntry {
    pub id: Id,
    pub name: String,
    pub structure_id: Option<Id>,
    /// Application-defined JSON (camera, representations, selection…).
    pub state: serde_json::Value,
    pub created_at: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Conversation {
    pub id: Id,
    pub title: String,
    pub created_at: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Job {
    pub id: Id,
    /// Tool id, e.g. `pykvfinder`.
    pub tool: String,
    /// `queued`, `running`, `done`, `failed`, `cancelled` or `interrupted`.
    pub status: String,
    /// Inputs/settings (tool-defined JSON).
    pub params: serde_json::Value,
    /// Parsed outputs (tool-defined JSON), once finished.
    pub result: Option<serde_json::Value>,
    pub created_at: i64,
    pub finished_at: Option<i64>,
}

impl Job {
    pub fn is_active(&self) -> bool {
        matches!(self.status.as_str(), "queued" | "running")
    }

    /// Folder of this job relative to the project root.
    pub fn dir(&self) -> String {
        format!("{JOBS_DIR}/{}", self.id)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Note {
    pub id: Id,
    pub title: String,
    pub body: String,
    pub created_at: i64,
}

/// A protein interaction network fetched for the project (from STRING).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NetworkEntry {
    pub id: Id,
    /// What a list shows: `AR · physical · score ≥ 0.700`.
    pub title: String,
    /// Application-defined JSON: the proteins and their links.
    pub data: serde_json::Value,
    pub created_at: i64,
}

pub struct Project {
    root: PathBuf,
    db: Connection,
}

/// Unix seconds, the stamp every row in a project carries. Public so a caller
/// building a [`Metadata`] record off the UI thread stamps it the same way.
pub fn now_seconds() -> i64 {
    now()
}

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

impl Project {
    /// Create a new project in `root` (created if missing; must not already be a project).
    pub fn create(root: impl AsRef<Path>, name: &str) -> Result<Self> {
        let root = root.as_ref();
        if root.join(DB_FILE).exists() {
            bail!("{} already contains a project", root.display());
        }
        std::fs::create_dir_all(root.join(STRUCTURES_DIR))
            .with_context(|| format!("creating {}", root.display()))?;
        let project = Self::connect(root)?;
        project.set_meta("name", name)?;
        project.set_meta("created_at", &now().to_string())?;
        Ok(project)
    }

    /// Open an existing project folder.
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref();
        if !root.join(DB_FILE).exists() {
            bail!("{} is not an openmols project (no {DB_FILE})", root.display());
        }
        Self::connect(root)
    }

    pub fn is_project(root: impl AsRef<Path>) -> bool {
        root.as_ref().join(DB_FILE).exists()
    }

    /// The name stored in a project, read without opening it for writing:
    /// for listing projects that are not open.
    pub fn read_name(root: impl AsRef<Path>) -> Option<String> {
        let db = Connection::open_with_flags(
            root.as_ref().join(DB_FILE),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .ok()?;
        db.query_row("SELECT value FROM meta WHERE key = 'name'", [], |r| r.get(0)).ok()
    }

    /// When the project last changed on disk: its database or the database's
    /// write-ahead log, whichever is newer.
    pub fn last_modified(root: impl AsRef<Path>) -> Option<SystemTime> {
        let root = root.as_ref();
        [DB_FILE.to_string(), format!("{DB_FILE}-wal")]
            .iter()
            .filter_map(|f| std::fs::metadata(root.join(f)).and_then(|m| m.modified()).ok())
            .max()
    }

    fn connect(root: &Path) -> Result<Self> {
        let db = Connection::open(root.join(DB_FILE)).context("opening project database")?;
        db.execute_batch(
            "PRAGMA foreign_keys = ON;
             PRAGMA journal_mode = WAL;
             CREATE TABLE IF NOT EXISTS meta(
                 key TEXT PRIMARY KEY,
                 value TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS structures(
                 id INTEGER PRIMARY KEY,
                 name TEXT NOT NULL,
                 file TEXT NOT NULL,
                 source TEXT,
                 added_at INTEGER NOT NULL);
             CREATE TABLE IF NOT EXISTS views(
                 id INTEGER PRIMARY KEY,
                 name TEXT NOT NULL,
                 structure_id INTEGER REFERENCES structures(id) ON DELETE CASCADE,
                 state TEXT NOT NULL,
                 created_at INTEGER NOT NULL);
             CREATE TABLE IF NOT EXISTS conversations(
                 id INTEGER PRIMARY KEY,
                 title TEXT NOT NULL,
                 created_at INTEGER NOT NULL);
             CREATE TABLE IF NOT EXISTS messages(
                 id INTEGER PRIMARY KEY,
                 conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                 body TEXT NOT NULL,
                 created_at INTEGER NOT NULL);
             CREATE TABLE IF NOT EXISTS jobs(
                 id INTEGER PRIMARY KEY,
                 tool TEXT NOT NULL,
                 status TEXT NOT NULL,
                 params TEXT NOT NULL,
                 result TEXT,
                 created_at INTEGER NOT NULL,
                 finished_at INTEGER);
             CREATE TABLE IF NOT EXISTS notes(
                 id INTEGER PRIMARY KEY,
                 title TEXT NOT NULL,
                 body TEXT NOT NULL,
                 created_at INTEGER NOT NULL);
             -- How a structure was made from another one, when the user grew
             -- or re-shaped it in the Build tab. A structure with no row here
             -- is a root: something fetched, built or imported outright.
             -- Opening an older project creates this table, so no migration
             -- is needed; deleting a structure takes its row with it, and
             -- deleting a parent leaves its children as roots.
             CREATE TABLE IF NOT EXISTS edits(
                 structure_id INTEGER PRIMARY KEY REFERENCES structures(id) ON DELETE CASCADE,
                 parent_id INTEGER REFERENCES structures(id) ON DELETE SET NULL,
                 kind TEXT NOT NULL,
                 detail TEXT NOT NULL,
                 score REAL,
                 score_run TEXT,
                 score_job INTEGER,
                 created_at INTEGER NOT NULL);
             -- Interaction networks, newest last. Like edits, created on
             -- opening an older project.
             CREATE TABLE IF NOT EXISTS networks(
                 id INTEGER PRIMARY KEY,
                 title TEXT NOT NULL,
                 data TEXT NOT NULL,
                 created_at INTEGER NOT NULL);
             -- What each structure is, where it came from and why it is in the
             -- project (`metadata::Metadata` as JSON). Created on opening an
             -- older project, so no migration is needed; a structure with no
             -- row here falls back to what its `source` string implies.
             CREATE TABLE IF NOT EXISTS structure_metadata(
                 structure_id INTEGER PRIMARY KEY REFERENCES structures(id) ON DELETE CASCADE,
                 data TEXT NOT NULL,
                 created_at INTEGER NOT NULL,
                 updated_at INTEGER NOT NULL);",
        )?;
        let project = Self {
            root: root.to_path_buf(),
            db,
        };
        project.set_meta("schema_version", &SCHEMA_VERSION.to_string())?;
        // Jobs that were running when the app last closed: this app is not following them,
        // whatever became of them. An MD run can be taken up again from its own folder
        // (Resume in Tools & jobs, which first checks no container is still working there);
        // every other tool starts from the beginning.
        project.db.execute(
            "UPDATE jobs SET status = 'interrupted', finished_at = ?1 WHERE status IN ('queued', 'running')",
            [now()],
        )?;
        Ok(project)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn name(&self) -> String {
        self.meta("name").ok().flatten().unwrap_or_else(|| {
            self.root
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        })
    }

    pub fn meta(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .db
            .query_row("SELECT value FROM meta WHERE key = ?1", [key], |r| r.get(0))
            .optional()?)
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<()> {
        self.db.execute(
            "INSERT INTO meta(key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    // ---------------------------------------------------------- structures

    /// Copy a structure file into the project and register it.
    pub fn add_structure_file(&self, path: impl AsRef<Path>, name: Option<&str>) -> Result<StructureEntry> {
        let path = path.as_ref();
        let file_name = path
            .file_name()
            .context("structure path has no file name")?
            .to_string_lossy()
            .into_owned();
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let name = name.map(str::to_string).unwrap_or_else(|| stem(&file_name));
        self.add_structure_bytes(&file_name, &bytes, &name, Some(&path.to_string_lossy()))
    }

    /// Store structure data (e.g. downloaded from the PDB) in the project.
    pub fn add_structure_bytes(
        &self,
        file_name: &str,
        bytes: &[u8],
        name: &str,
        source: Option<&str>,
    ) -> Result<StructureEntry> {
        let dir = self.root.join(STRUCTURES_DIR);
        std::fs::create_dir_all(&dir)?;
        let target = unique_path(&dir, file_name);
        std::fs::write(&target, bytes).with_context(|| format!("writing {}", target.display()))?;
        let file = format!(
            "{STRUCTURES_DIR}/{}",
            target.file_name().unwrap().to_string_lossy()
        );
        let added_at = now();
        self.db.execute(
            "INSERT INTO structures(name, file, source, added_at) VALUES (?1, ?2, ?3, ?4)",
            params![name, file, source, added_at],
        )?;
        Ok(StructureEntry {
            id: self.db.last_insert_rowid(),
            name: name.to_string(),
            file,
            source: source.map(str::to_string),
            added_at,
        })
    }

    pub fn structures(&self) -> Result<Vec<StructureEntry>> {
        let mut stmt = self
            .db
            .prepare("SELECT id, name, file, source, added_at FROM structures ORDER BY id")?;
        let rows = stmt.query_map([], |r| {
            Ok(StructureEntry {
                id: r.get(0)?,
                name: r.get(1)?,
                file: r.get(2)?,
                source: r.get(3)?,
                added_at: r.get(4)?,
            })
        })?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    pub fn structure(&self, id: Id) -> Result<Option<StructureEntry>> {
        Ok(self.structures()?.into_iter().find(|s| s.id == id))
    }

    pub fn structure_path(&self, entry: &StructureEntry) -> PathBuf {
        self.root.join(&entry.file)
    }

    /// Forget a structure and delete its file from the project folder.
    ///
    /// A saved view of a whole scene survives: it only loses this structure
    /// (it is detached here, and skipped when the view is opened). An old view
    /// of this one structure alone has nothing left to show and goes with it.
    pub fn remove_structure(&self, id: Id) -> Result<()> {
        for view in self.views()?.into_iter().filter(|v| v.structure_id == Some(id)) {
            let scene = view.state["entities"].as_array().is_some_and(|e| !e.is_empty());
            if scene {
                self.db.execute("UPDATE views SET structure_id = NULL WHERE id = ?1", [view.id])?;
            }
        }
        let entry = self.structure(id)?;
        self.db.execute("DELETE FROM structures WHERE id = ?1", [id])?;
        if let Some(entry) = entry {
            let path = self.structure_path(&entry);
            if path.exists() {
                std::fs::remove_file(&path).with_context(|| format!("deleting {}", path.display()))?;
            }
        }
        Ok(())
    }

    // ------------------------------------------------- structure metadata

    /// Keep what is known about a structure: what it is, where it came from
    /// and why it is here. Replaces any earlier record for it.
    pub fn set_structure_metadata(&self, structure: Id, data: &Metadata) -> Result<()> {
        let now = now();
        let json = serde_json::to_string(data)?;
        self.db.execute(
            "INSERT INTO structure_metadata(structure_id, data, created_at, updated_at) VALUES (?1, ?2, ?3, ?3)
             ON CONFLICT(structure_id) DO UPDATE SET data = ?2, updated_at = ?3",
            params![structure, json, now],
        )?;
        Ok(())
    }

    /// What is known about a structure, always answering something.
    ///
    /// A structure added before this existed, or by a path that records
    /// nothing, has no row: its `source` string is then read for as much as it
    /// implies ([`Metadata::from_source`]), which at least gets the kind right.
    /// `None` only means there is no such structure.
    pub fn structure_metadata(&self, structure: Id) -> Result<Option<Metadata>> {
        let Some(entry) = self.structure(structure)? else {
            return Ok(None);
        };
        let stored: Option<String> = self
            .db
            .query_row("SELECT data FROM structure_metadata WHERE structure_id = ?1", [structure], |r| r.get(0))
            .optional()?;
        // A record that will not parse (hand-edited, or written by a newer
        // version) must not hide the structure: fall back as if absent.
        let parsed = stored.and_then(|s| serde_json::from_str::<Metadata>(&s).ok());
        Ok(Some(parsed.unwrap_or_else(|| {
            let mut m = Metadata::from_source(entry.source.as_deref(), entry.added_at);
            if m.title.is_empty() {
                m.title = entry.name.clone();
            }
            m
        })))
    }

    /// Is there a kept record, as opposed to one inferred from the source?
    /// The UI uses this to offer to fetch the details that were never kept.
    pub fn has_structure_metadata(&self, structure: Id) -> Result<bool> {
        Ok(self
            .db
            .query_row("SELECT 1 FROM structure_metadata WHERE structure_id = ?1", [structure], |_| Ok(()))
            .optional()?
            .is_some())
    }

    /// Say why a structure is in the project, keeping everything else known
    /// about it. Works on a structure that has no record yet: the inferred one
    /// is kept with the purpose added.
    pub fn set_structure_purpose(&self, structure: Id, purpose: &str) -> Result<()> {
        let mut data = self
            .structure_metadata(structure)?
            .with_context(|| format!("no structure {structure} in the project"))?;
        data.purpose = purpose.trim().to_string();
        self.set_structure_metadata(structure, &data)
    }

    // ----------------------------------------------------------- the design

    /// Record that `structure` was made from `parent` by an edit.
    ///
    /// `kind` is `attach`, `twist` or `minimise`; `detail` holds what the
    /// panel shows about it (the fragment, the bond, the angle).
    pub fn record_edit(&self, structure: Id, parent: Option<Id>, kind: &str, detail: &serde_json::Value) -> Result<EditEntry> {
        let created_at = now();
        self.db.execute(
            "INSERT OR REPLACE INTO edits(structure_id, parent_id, kind, detail, created_at) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![structure, parent, kind, detail.to_string(), created_at],
        )?;
        Ok(EditEntry {
            structure_id: structure,
            parent_id: parent,
            kind: kind.to_string(),
            detail: detail.clone(),
            score: None,
            score_run: None,
            score_job: None,
            created_at,
        })
    }

    /// Attach a score to a version. `run` says how it was obtained (`score`
    /// for the pose as it stands, `minimise` after a local minimisation), so
    /// two numbers that are not comparable are never shown as if they were.
    pub fn set_edit_score(&self, structure: Id, score: Option<f32>, run: &str, job: Option<Id>) -> Result<()> {
        let changed = self.db.execute(
            "UPDATE edits SET score = ?2, score_run = ?3, score_job = ?4 WHERE structure_id = ?1",
            params![structure, score, run, job],
        )?;
        if changed == 0 {
            bail!("structure {structure} is not a version made by an edit, so it has nothing to score against");
        }
        Ok(())
    }

    fn read_edit(row: &rusqlite::Row) -> rusqlite::Result<EditEntry> {
        let detail: String = row.get(3)?;
        Ok(EditEntry {
            structure_id: row.get(0)?,
            parent_id: row.get(1)?,
            kind: row.get(2)?,
            detail: serde_json::from_str(&detail).unwrap_or(serde_json::Value::Null),
            score: row.get(4)?,
            score_run: row.get(5)?,
            score_job: row.get(6)?,
            created_at: row.get(7)?,
        })
    }

    const EDIT_COLUMNS: &'static str = "structure_id, parent_id, kind, detail, score, score_run, score_job, created_at";

    /// How this structure was made, or `None` if it is a root.
    pub fn edit(&self, structure: Id) -> Result<Option<EditEntry>> {
        let sql = format!("SELECT {} FROM edits WHERE structure_id = ?1", Self::EDIT_COLUMNS);
        Ok(self.db.query_row(&sql, [structure], Self::read_edit).optional()?)
    }

    /// One structure and how it was made.
    fn version(&self, structure: Id) -> Result<Option<Version>> {
        let Some(entry) = self.structure(structure)? else {
            return Ok(None);
        };
        Ok(Some(Version { edit: self.edit(structure)?, structure: entry }))
    }

    /// The chain this version came down, the root first and `structure` last.
    ///
    /// A row whose parent has been deleted ends the chain there, and a cycle
    /// (which the table should never hold) stops rather than looping.
    pub fn lineage(&self, structure: Id) -> Result<Vec<Version>> {
        let mut chain = Vec::new();
        let mut seen = Vec::new();
        let mut at = Some(structure);
        while let Some(id) = at {
            if seen.contains(&id) {
                break;
            }
            seen.push(id);
            let Some(version) = self.version(id)? else { break };
            at = version.edit.as_ref().and_then(|e| e.parent_id);
            chain.push(version);
        }
        chain.reverse();
        Ok(chain)
    }

    /// The versions made directly from this one, oldest first.
    pub fn children(&self, structure: Id) -> Result<Vec<Version>> {
        let sql = format!("SELECT {} FROM edits WHERE parent_id = ?1 ORDER BY created_at, structure_id", Self::EDIT_COLUMNS);
        let mut stmt = self.db.prepare(&sql)?;
        let edits: Vec<EditEntry> = stmt.query_map([structure], Self::read_edit)?.collect::<Result<_, _>>()?;
        let mut out = Vec::new();
        for edit in edits {
            if let Some(entry) = self.structure(edit.structure_id)? {
                out.push(Version { structure: entry, edit: Some(edit) });
            }
        }
        Ok(out)
    }

    // --------------------------------------------------------------- views

    /// Save a named view; an existing view with the same name is replaced.
    pub fn save_view(&self, name: &str, structure_id: Option<Id>, state: &serde_json::Value) -> Result<ViewEntry> {
        self.db.execute("DELETE FROM views WHERE name = ?1", [name])?;
        let created_at = now();
        self.db.execute(
            "INSERT INTO views(name, structure_id, state, created_at) VALUES (?1, ?2, ?3, ?4)",
            params![name, structure_id, state.to_string(), created_at],
        )?;
        Ok(ViewEntry {
            id: self.db.last_insert_rowid(),
            name: name.to_string(),
            structure_id,
            state: state.clone(),
            created_at,
        })
    }

    pub fn views(&self) -> Result<Vec<ViewEntry>> {
        let mut stmt = self
            .db
            .prepare("SELECT id, name, structure_id, state, created_at FROM views ORDER BY id")?;
        let rows = stmt.query_map([], |r| {
            let state: String = r.get(3)?;
            Ok(ViewEntry {
                id: r.get(0)?,
                name: r.get(1)?,
                structure_id: r.get(2)?,
                state: serde_json::from_str(&state).unwrap_or(serde_json::Value::Null),
                created_at: r.get(4)?,
            })
        })?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    pub fn delete_view(&self, id: Id) -> Result<()> {
        self.db.execute("DELETE FROM views WHERE id = ?1", [id])?;
        Ok(())
    }

    // ------------------------------------------------------- conversations

    pub fn create_conversation(&self, title: &str) -> Result<Conversation> {
        let created_at = now();
        self.db.execute(
            "INSERT INTO conversations(title, created_at) VALUES (?1, ?2)",
            params![title, created_at],
        )?;
        Ok(Conversation {
            id: self.db.last_insert_rowid(),
            title: title.to_string(),
            created_at,
        })
    }

    pub fn conversations(&self) -> Result<Vec<Conversation>> {
        let mut stmt = self
            .db
            .prepare("SELECT id, title, created_at FROM conversations ORDER BY id")?;
        let rows = stmt.query_map([], |r| {
            Ok(Conversation {
                id: r.get(0)?,
                title: r.get(1)?,
                created_at: r.get(2)?,
            })
        })?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    pub fn rename_conversation(&self, id: Id, title: &str) -> Result<()> {
        self.db
            .execute("UPDATE conversations SET title = ?2 WHERE id = ?1", params![id, title])?;
        Ok(())
    }

    /// Delete a conversation and its messages.
    pub fn delete_conversation(&self, id: Id) -> Result<()> {
        self.db.execute("DELETE FROM messages WHERE conversation_id = ?1", [id])?;
        self.db.execute("DELETE FROM conversations WHERE id = ?1", [id])?;
        Ok(())
    }

    /// How many messages each conversation holds, newest conversation first.
    pub fn conversation_sizes(&self) -> Result<Vec<(Conversation, usize)>> {
        let mut out: Vec<(Conversation, usize)> = Vec::new();
        for c in self.conversations()? {
            let n: i64 = self.db.query_row(
                "SELECT COUNT(*) FROM messages WHERE conversation_id = ?1",
                [c.id],
                |r| r.get(0),
            )?;
            out.push((c, n as usize));
        }
        out.reverse();
        Ok(out)
    }

    /// Append a message (any JSON document) to a conversation.
    pub fn append_message(&self, conversation: Id, message: &serde_json::Value) -> Result<()> {
        self.db.execute(
            "INSERT INTO messages(conversation_id, body, created_at) VALUES (?1, ?2, ?3)",
            params![conversation, message.to_string(), now()],
        )?;
        Ok(())
    }

    pub fn messages(&self, conversation: Id) -> Result<Vec<serde_json::Value>> {
        let mut stmt = self
            .db
            .prepare("SELECT body FROM messages WHERE conversation_id = ?1 ORDER BY id")?;
        let rows = stmt.query_map([conversation], |r| r.get::<_, String>(0))?;
        rows.map(|r| Ok(serde_json::from_str(&r?)?)).collect()
    }

    // ---------------------------------------------------------------- jobs

    /// Record a new job (status `queued`) and create its folder.
    pub fn create_job(&self, tool: &str, params: &serde_json::Value) -> Result<Job> {
        let created_at = now();
        self.db.execute(
            "INSERT INTO jobs(tool, status, params, created_at) VALUES (?1, 'queued', ?2, ?3)",
            params![tool, params.to_string(), created_at],
        )?;
        let job = Job {
            id: self.db.last_insert_rowid(),
            tool: tool.to_string(),
            status: "queued".into(),
            params: params.clone(),
            result: None,
            created_at,
            finished_at: None,
        };
        std::fs::create_dir_all(self.root.join(job.dir()))?;
        Ok(job)
    }

    pub fn set_job_status(&self, id: Id, status: &str, result: Option<&serde_json::Value>) -> Result<()> {
        let finished = (!matches!(status, "queued" | "running")).then(now);
        self.db.execute(
            "UPDATE jobs SET status = ?2, result = COALESCE(?3, result), finished_at = ?4 WHERE id = ?1",
            params![id, status, result.map(|r| r.to_string()), finished],
        )?;
        Ok(())
    }

    /// Forget a job's result, keeping its status and params.
    ///
    /// [`Self::set_job_status`] keeps the old result when it is given none, so
    /// that a status change never loses one. A paused run that is taken up
    /// again is the case where the old result is a lie: it says where the run
    /// stopped, and it has not stopped any more.
    pub fn clear_job_result(&self, id: Id) -> Result<()> {
        self.db.execute("UPDATE jobs SET result = NULL WHERE id = ?1", [id])?;
        Ok(())
    }

    /// Most recent first.
    pub fn jobs(&self) -> Result<Vec<Job>> {
        let mut stmt = self.db.prepare(
            "SELECT id, tool, status, params, result, created_at, finished_at FROM jobs ORDER BY id DESC",
        )?;
        let rows = stmt.query_map([], |r| {
            let params: String = r.get(3)?;
            let result: Option<String> = r.get(4)?;
            Ok(Job {
                id: r.get(0)?,
                tool: r.get(1)?,
                status: r.get(2)?,
                params: serde_json::from_str(&params).unwrap_or(serde_json::Value::Null),
                result: result.and_then(|r| serde_json::from_str(&r).ok()),
                created_at: r.get(5)?,
                finished_at: r.get(6)?,
            })
        })?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    pub fn job(&self, id: Id) -> Result<Option<Job>> {
        Ok(self.jobs()?.into_iter().find(|j| j.id == id))
    }

    pub fn job_path(&self, job: &Job) -> PathBuf {
        self.root.join(job.dir())
    }

    // --------------------------------------------------------------- notes

    pub fn add_note(&self, title: &str, body: &str) -> Result<Note> {
        let created_at = now();
        self.db.execute(
            "INSERT INTO notes(title, body, created_at) VALUES (?1, ?2, ?3)",
            params![title, body, created_at],
        )?;
        Ok(Note {
            id: self.db.last_insert_rowid(),
            title: title.to_string(),
            body: body.to_string(),
            created_at,
        })
    }

    pub fn notes(&self) -> Result<Vec<Note>> {
        let mut stmt = self
            .db
            .prepare("SELECT id, title, body, created_at FROM notes ORDER BY id")?;
        let rows = stmt.query_map([], |r| {
            Ok(Note {
                id: r.get(0)?,
                title: r.get(1)?,
                body: r.get(2)?,
                created_at: r.get(3)?,
            })
        })?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    // ------------------------------------------------------------ networks

    pub fn add_network(&self, title: &str, data: &serde_json::Value) -> Result<NetworkEntry> {
        let created_at = now();
        self.db.execute(
            "INSERT INTO networks(title, data, created_at) VALUES (?1, ?2, ?3)",
            params![title, data.to_string(), created_at],
        )?;
        Ok(NetworkEntry { id: self.db.last_insert_rowid(), title: title.to_string(), data: data.clone(), created_at })
    }

    fn network_row(r: &rusqlite::Row) -> rusqlite::Result<NetworkEntry> {
        let data: String = r.get(2)?;
        Ok(NetworkEntry {
            id: r.get(0)?,
            title: r.get(1)?,
            data: serde_json::from_str(&data).unwrap_or(serde_json::Value::Null),
            created_at: r.get(3)?,
        })
    }

    /// Every network, oldest first.
    pub fn networks(&self) -> Result<Vec<NetworkEntry>> {
        let mut stmt = self.db.prepare("SELECT id, title, data, created_at FROM networks ORDER BY id")?;
        let rows = stmt.query_map([], Self::network_row)?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    pub fn network(&self, id: Id) -> Result<Option<NetworkEntry>> {
        Ok(self
            .db
            .query_row("SELECT id, title, data, created_at FROM networks WHERE id = ?1", [id], Self::network_row)
            .optional()?)
    }

    pub fn latest_network(&self) -> Result<Option<NetworkEntry>> {
        Ok(self
            .db
            .query_row("SELECT id, title, data, created_at FROM networks ORDER BY id DESC LIMIT 1", [], Self::network_row)
            .optional()?)
    }

    /// Replace a network's data, keeping its title and date.
    pub fn update_network(&self, id: Id, data: &serde_json::Value) -> Result<()> {
        let n = self.db.execute("UPDATE networks SET data = ?1 WHERE id = ?2", params![data.to_string(), id])?;
        if n == 0 {
            bail!("no network {id} in the project");
        }
        Ok(())
    }

    pub fn delete_network(&self, id: Id) -> Result<()> {
        self.db.execute("DELETE FROM networks WHERE id = ?1", [id])?;
        Ok(())
    }
}

fn stem(file_name: &str) -> String {
    let lower = file_name.to_lowercase();
    let trimmed = lower.strip_suffix(".gz").map(|_| &file_name[..file_name.len() - 3]).unwrap_or(file_name);
    Path::new(trimmed)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| trimmed.to_string())
}

/// `dir/name`, or `dir/name-2.ext`, `-3`… if taken.
fn unique_path(dir: &Path, file_name: &str) -> PathBuf {
    let candidate = dir.join(file_name);
    if !candidate.exists() {
        return candidate;
    }
    let (base, ext) = match file_name.split_once('.') {
        Some((b, e)) => (b.to_string(), format!(".{e}")),
        None => (file_name.to_string(), String::new()),
    };
    (2..)
        .map(|i| dir.join(format!("{base}-{i}{ext}")))
        .find(|p| !p.exists())
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn metadata_is_kept_inferred_or_recovered() {
        let dir = tempfile::tempdir().unwrap();
        let p = Project::create(dir.path().join("c"), "c").unwrap();
        let fetched = p.add_structure_bytes("8a9l.pdb", b"ATOM", "8A9L", Some("rcsb:8A9L")).unwrap();
        let mine = p.add_structure_bytes("mine.pdb", b"ATOM", "mine", None).unwrap();

        // Nothing kept yet: the source string is read, and the name stands in
        // for the title the database would have given.
        assert!(!p.has_structure_metadata(fetched.id).unwrap());
        let inferred = p.structure_metadata(fetched.id).unwrap().unwrap();
        assert_eq!(inferred.kind, Kind::Experiment);
        assert_eq!(inferred.title, "8A9L");
        assert_eq!(p.structure_metadata(mine.id).unwrap().unwrap().kind, Kind::Imported);

        // A kept record replaces it, and survives a reopen.
        let full = Metadata::new(Kind::Experiment, "Alpha-synuclein filament")
            .with_origin(Origin::new("RCSB PDB", "8A9L", "https://www.rcsb.org/structure/8A9L", 1))
            .fact("resolution", "2.34 Å");
        p.set_structure_metadata(fetched.id, &full).unwrap();
        assert!(p.has_structure_metadata(fetched.id).unwrap());

        // A purpose can be set on a structure that has no record of its own:
        // the inferred one is kept with the sentence added.
        p.set_structure_purpose(mine.id, "  the monomer I measured  ").unwrap();
        let kept = p.structure_metadata(mine.id).unwrap().unwrap();
        assert_eq!(kept.purpose, "the monomer I measured", "trimmed");
        assert_eq!(kept.kind, Kind::Imported, "setting a purpose does not change what it is");
        assert!(p.set_structure_purpose(9999, "nothing").is_err());

        drop(p);
        let p = Project::open(dir.path().join("c")).unwrap();
        assert_eq!(p.structure_metadata(fetched.id).unwrap().unwrap(), full);
        assert_eq!(p.structure_metadata(mine.id).unwrap().unwrap().purpose, "the monomer I measured");
        assert_eq!(p.structure_metadata(4242).unwrap(), None, "no such structure");

        // Deleting the structure takes its record with it.
        p.remove_structure(fetched.id).unwrap();
        assert!(!p.has_structure_metadata(fetched.id).unwrap());
    }

    #[test]
    fn an_unreadable_record_falls_back_instead_of_hiding_the_structure() {
        let dir = tempfile::tempdir().unwrap();
        let p = Project::create(dir.path().join("c"), "c").unwrap();
        let s = p.add_structure_bytes("x.pdb", b"ATOM", "x", Some("md:job3")).unwrap();
        p.db
            .execute(
                "INSERT INTO structure_metadata(structure_id, data, created_at, updated_at) VALUES (?1, 'not json', 0, 0)",
                params![s.id],
            )
            .unwrap();
        let m = p.structure_metadata(s.id).unwrap().unwrap();
        assert_eq!(m.kind, Kind::Simulation);
    }

    #[test]
    fn round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("campaign");
        let p = Project::create(&root, "HIV protease").unwrap();
        assert_eq!(p.name(), "HIV protease");

        let s = p.add_structure_bytes("1hsg.pdb", b"ATOM", "1HSG", Some("rcsb:1HSG")).unwrap();
        let s2 = p.add_structure_bytes("1hsg.pdb", b"ATOM", "1HSG copy", None).unwrap();
        assert_eq!(s2.file, "structures/1hsg-2.pdb");
        assert!(p.structure_path(&s).exists());

        p.save_view("pocket", Some(s.id), &json!({"distance": 12.5})).unwrap();
        p.save_view("pocket", Some(s.id), &json!({"distance": 20.0})).unwrap();
        let views = p.views().unwrap();
        assert_eq!(views.len(), 1);
        assert_eq!(views[0].state["distance"], 20.0);

        let c = p.create_conversation("Binding site").unwrap();
        p.append_message(c.id, &json!({"role": "user", "content": "hi"})).unwrap();
        drop(p);

        let p = Project::open(&root).unwrap();
        assert_eq!(p.structures().unwrap().len(), 2);
        assert_eq!(p.messages(c.id).unwrap()[0]["content"], "hi");
        let (listed, n) = p.conversation_sizes().unwrap().remove(0);
        assert_eq!((listed.id, listed.title.as_str(), n), (c.id, "Binding site", 1));
        p.delete_conversation(c.id).unwrap();
        assert!(p.conversations().unwrap().is_empty());
        assert!(p.messages(c.id).unwrap().is_empty());
        // A scene view keeps the rest of its scene; a view of this structure alone goes.
        p.save_view("scene", Some(s.id), &json!({"entities": [{"structure_id": s.id}, {"structure_id": s2.id}]})).unwrap();
        let file = p.structure_path(&s);
        p.remove_structure(s.id).unwrap();
        assert!(!file.exists(), "the file is deleted");
        assert_eq!(p.structures().unwrap().len(), 1);
        let views = p.views().unwrap();
        assert_eq!(views.iter().map(|v| v.name.as_str()).collect::<Vec<_>>(), ["scene"]);
        assert_eq!(views[0].structure_id, None);
        assert!(Project::create(&root, "again").is_err());

        let job = p.create_job("pykvfinder", &json!({"entity": "1hsg"})).unwrap();
        assert!(p.job_path(&job).is_dir());
        p.set_job_status(job.id, "running", None).unwrap();
        drop(p);
        let p = Project::open(&root).unwrap();
        assert_eq!(p.job(job.id).unwrap().unwrap().status, "interrupted");
        p.set_job_status(job.id, "done", Some(&json!({"cavities": 2}))).unwrap();
        let j = p.job(job.id).unwrap().unwrap();
        assert_eq!(j.result.unwrap()["cavities"], 2);
        assert!(j.finished_at.is_some());
    }

    #[test]
    fn networks_are_kept() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("net");
        let p = Project::create(&root, "net").unwrap();
        assert!(p.latest_network().unwrap().is_none());
        let a = p.add_network("AR · functional", &json!({"query": "9606.ENSP00000363822", "nodes": []})).unwrap();
        let b = p.add_network("AR · physical", &json!({"query": "9606.ENSP00000363822"})).unwrap();
        drop(p);
        let p = Project::open(&root).unwrap();
        assert_eq!(p.networks().unwrap().iter().map(|n| n.id).collect::<Vec<_>>(), [a.id, b.id]);
        assert_eq!(p.latest_network().unwrap().unwrap().title, "AR · physical");
        assert_eq!(p.network(a.id).unwrap().unwrap().data["query"], "9606.ENSP00000363822");
        p.update_network(a.id, &json!({"query": "changed"})).unwrap();
        assert_eq!(p.network(a.id).unwrap().unwrap().data["query"], "changed");
        assert!(p.update_network(999, &json!({})).is_err());
        p.delete_network(b.id).unwrap();
        assert_eq!(p.latest_network().unwrap().unwrap().id, a.id);
        assert!(p.network(b.id).unwrap().is_none());
    }

    /// Growing a ligand records where each version came from.
    #[test]
    fn a_design_lineage() {
        let dir = tempfile::tempdir().unwrap();
        let p = Project::create(dir.path().join("design"), "design").unwrap();
        let add = |name: &str| p.add_structure_bytes(&format!("{name}.sdf"), b"x", name, None).unwrap().id;

        let root = add("ligand");
        let methyl = add("ligand + methyl");
        let phenyl = add("ligand + phenyl");
        let twisted = add("ligand + methyl (twist)");

        // A root has no edit row, and nothing to score.
        assert_eq!(p.edit(root).unwrap(), None);
        assert!(p.set_edit_score(root, Some(-7.0), "minimise", None).unwrap_err().to_string().contains("not a version"));

        p.record_edit(methyl, Some(root), "attach", &json!({"fragment": "Methyl"})).unwrap();
        p.record_edit(phenyl, Some(root), "attach", &json!({"fragment": "Phenyl"})).unwrap();
        p.record_edit(twisted, Some(methyl), "twist", &json!({"bond": [3, 4], "to": 178.9})).unwrap();
        p.set_edit_score(twisted, Some(-8.4), "minimise", Some(7)).unwrap();

        // The chain reads root first.
        let chain = p.lineage(twisted).unwrap();
        assert_eq!(chain.iter().map(|v| v.structure.id).collect::<Vec<_>>(), [root, methyl, twisted]);
        assert!(chain[0].edit.is_none(), "the root was not made by an edit");
        assert_eq!(chain[1].edit.as_ref().unwrap().detail["fragment"], "Methyl");
        let last = chain[2].edit.as_ref().unwrap();
        assert_eq!((last.kind.as_str(), last.score, last.score_run.as_deref()), ("twist", Some(-8.4), Some("minimise")));
        assert_eq!(p.lineage(root).unwrap().len(), 1);

        // Both branches off the root are listed.
        let kids = p.children(root).unwrap();
        assert_eq!(kids.iter().map(|v| v.structure.id).collect::<Vec<_>>(), [methyl, phenyl]);
        assert!(p.children(phenyl).unwrap().is_empty());

        // Deleting a parent leaves its child as a root rather than losing it.
        p.remove_structure(methyl).unwrap();
        assert_eq!(p.edit(methyl).unwrap(), None, "the deleted structure's own row went with it");
        let orphan = p.edit(twisted).unwrap().unwrap();
        assert_eq!(orphan.parent_id, None);
        assert_eq!(orphan.score, Some(-8.4), "its score survived");
        assert_eq!(p.lineage(twisted).unwrap().len(), 1);
    }

    /// A project made before this feature existed gains the table when it is
    /// opened, which is why there is no migration step.
    #[test]
    fn an_older_project_gains_the_edits_table() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("old");
        let p = Project::create(&root, "old").unwrap();
        let id = p.add_structure_bytes("a.sdf", b"x", "a", None).unwrap().id;
        // Put the database back the way an older openmols left it.
        p.db.execute_batch("DROP TABLE edits;").unwrap();
        assert!(p.edit(id).is_err(), "the table really is gone");
        drop(p);

        let p = Project::open(&root).unwrap();
        assert_eq!(p.edit(id).unwrap(), None);
        let child = p.add_structure_bytes("b.sdf", b"y", "b", None).unwrap().id;
        p.record_edit(child, Some(id), "attach", &json!({"fragment": "Methyl"})).unwrap();
        assert_eq!(p.lineage(child).unwrap().len(), 2);
    }

    /// A cycle cannot be made through the API, but it must not hang if one is
    /// ever written by hand.
    #[test]
    fn a_cycle_in_the_table_does_not_loop_for_ever() {
        let dir = tempfile::tempdir().unwrap();
        let p = Project::create(dir.path().join("loop"), "loop").unwrap();
        let a = p.add_structure_bytes("a.sdf", b"x", "a", None).unwrap().id;
        let b = p.add_structure_bytes("b.sdf", b"y", "b", None).unwrap().id;
        p.record_edit(a, Some(b), "attach", &json!({})).unwrap();
        p.record_edit(b, Some(a), "attach", &json!({})).unwrap();
        assert_eq!(p.lineage(a).unwrap().len(), 2);
    }
}
