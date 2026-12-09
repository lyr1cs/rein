//! OpsRuntime — surface-aware handle passed to every `#[op]` method.
//!
//! v0.21 A1 introduces unified ops where the same handler serves CLI, MCP,
//! and REST. Runtime carries the active surface and lazily opens per-request
//! store handles via `with_store`.

use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::Arc;

use crate::config::ReinConfig;
use crate::store::SqliteStore;
use crate::types::ReinResult;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceKind {
    Cli,
    Mcp,
    Rest,
}

pub struct OpsRuntime {
    pub config: Arc<ReinConfig>,
    pub(crate) surface: SurfaceKind,
    // Ops like `doctor` signal a non-zero exit code by calling `set_exit_code`.
    // The CLI inventory dispatcher reads it via `take_exit_code` after invoke
    // and calls `std::process::exit` so CI shell scripts still see 1 on failure.
    // MCP/REST surfaces ignore the field.
    pub(crate) exit_code: AtomicI32,
    pub(crate) dry_run: AtomicBool,
    /// When true the MCP surface renders op output via `IntoMarkdown` instead of
    /// serialized JSON. Mirrors `ReinServer::compact()` (driven by
    /// `config.server.compact`). CLI and REST surfaces always ignore this flag.
    pub(crate) compact: AtomicBool,
    /// Agent label of the MCP client that made this call, taken from its
    /// `initialize` handshake. `None` on the CLI and REST surfaces and when
    /// the client is not known.
    pub(crate) client_label: Option<String>,
    /// Whether a manual store may take its project from this process's
    /// working directory. True on the CLI and for a stdio MCP server, which
    /// the client starts inside the project. False on REST and for MCP calls
    /// that arrive over HTTP: that server serves many projects from one
    /// directory, so its own directory says nothing about the caller.
    pub(crate) project_from_cwd: bool,
    /// Stands in for the label of the process environment
    /// (`runtime_agent_label`) when set. Tests set it so they need not touch
    /// environment variables; production runtimes leave it `None`.
    pub(crate) runtime_label: Option<String>,
}

impl OpsRuntime {
    pub fn for_cli(config: Arc<ReinConfig>) -> Self {
        Self {
            config,
            surface: SurfaceKind::Cli,
            exit_code: AtomicI32::new(0),
            dry_run: AtomicBool::new(false),
            compact: AtomicBool::new(false),
            client_label: None,
            project_from_cwd: true,
            runtime_label: None,
        }
    }

    pub fn for_mcp(config: Arc<ReinConfig>) -> Self {
        Self {
            config,
            surface: SurfaceKind::Mcp,
            exit_code: AtomicI32::new(0),
            dry_run: AtomicBool::new(false),
            compact: AtomicBool::new(false),
            client_label: None,
            project_from_cwd: true,
            runtime_label: None,
        }
    }

    pub fn for_rest(config: Arc<ReinConfig>) -> Self {
        Self {
            config,
            surface: SurfaceKind::Rest,
            exit_code: AtomicI32::new(0),
            dry_run: AtomicBool::new(false),
            compact: AtomicBool::new(false),
            client_label: None,
            project_from_cwd: false,
            runtime_label: None,
        }
    }

    /// Record which MCP client this runtime serves.
    pub fn with_client_label(mut self, label: Option<String>) -> Self {
        self.client_label = label;
        self
    }

    /// Override whether manual stores take their project from the working
    /// directory of this process.
    pub fn with_project_from_cwd(mut self, value: bool) -> Self {
        self.project_from_cwd = value;
        self
    }

    /// Use `label` in place of the label of the process environment.
    #[cfg(test)]
    pub(crate) fn with_runtime_label(mut self, label: &str) -> Self {
        self.runtime_label = Some(label.to_string());
        self
    }

    /// CLI-only: ops that want the process to exit with a specific code call
    /// this before returning. `doctor` uses it to preserve the historical
    /// `rein doctor` exit-1-on-failure contract that CI scripts depend on.
    /// MCP/REST surfaces also store the value but the adapters ignore it.
    pub fn set_exit_code(&self, code: i32) {
        self.exit_code.store(code, Ordering::Relaxed);
    }

    /// Read and clear the pending exit code. Returns `None` when no op
    /// requested an exit (the common case).
    pub fn take_exit_code(&self) -> Option<i32> {
        let code = self.exit_code.swap(0, Ordering::Relaxed);
        (code != 0).then_some(code)
    }

    pub fn config(&self) -> &ReinConfig {
        &self.config
    }

    pub fn surface(&self) -> SurfaceKind {
        self.surface
    }

    pub fn remote(&self) -> bool {
        matches!(self.surface, SurfaceKind::Mcp | SurfaceKind::Rest)
    }

    pub fn dry_run(&self) -> bool {
        self.dry_run.load(Ordering::Relaxed)
    }

    pub fn set_dry_run(&self, value: bool) {
        self.dry_run.store(value, Ordering::Relaxed);
    }

    /// Returns `true` when the MCP caller expects compact (human-readable
    /// markdown) output rather than serialized JSON. Set by `ReinServer::call_tool`
    /// from `self.compact()` before dispatching. CLI/REST surfaces never set this.
    pub fn compact(&self) -> bool {
        self.compact.load(Ordering::Relaxed)
    }

    pub fn set_compact(&self, value: bool) {
        self.compact.store(value, Ordering::Relaxed);
    }

    pub fn with_store<F, R>(&self, f: F) -> ReinResult<R>
    where
        F: FnOnce(&SqliteStore) -> ReinResult<R>,
    {
        let store = self.config.open_store()?;
        f(&store)
    }
}
