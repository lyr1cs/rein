/// Auto-configuration helpers for MCP clients.
///
/// Scans well-known config paths (Claude Code, Claude Desktop, Cursor, Windsurf,
/// VS Code, Gemini, Antigravity, Codex, OpenCode) and injects a `rein` MCP
/// server entry when the config file already exists but rein is not yet
/// configured. Antigravity is the one exception to "file must exist": its
/// shared `mcp_config.json` is only created once a server is added, so it is
/// created when an Antigravity data directory is present.
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// Atomically write `content` to `path`.
///
/// Semantics:
///   - Writes to a sibling tmp file `<path>.tmp` (kept in the same parent
///     directory so the final `rename` is intra-filesystem and POSIX-atomic).
///   - `fsync`s the data to disk before the rename so a power-cut between
///     rename and the next sync cannot leave the target as a zero-length file
///     pointing at unwritten blocks.
///   - On any failure (write, sync, rename) the partial tmp file is removed.
///   - The target file is either fully old or fully new — never partial,
///     never empty — even if the process is `kill -9`'d or the system sleeps
///     mid-write. This matters for `~/.claude.json`: a partial write bricks
///     Claude Code launch (it refuses to parse partial JSON, dropping
///     pre-existing MCP servers including non-rein ones).
///
/// Note: `with_extension("tmp")` clobbers any pre-existing `.tmp` sibling
/// (e.g. from a previously-crashed run). This is acceptable — that file is
/// already orphaned and about to be overwritten-then-renamed-away.
pub fn atomic_write_string(path: &Path, content: &str) -> io::Result<()> {
    // v0.30.3 codex R2 P2: if the target is a symlink (common for
    // dotfile-managed `~/.claude.json` / Codex configs) `rename(tmp, path)`
    // replaces the symlink itself with a regular file, silently
    // disconnecting the user's managed config from its real target. Resolve
    // the link (canonicalize follows the whole chain) and write to the
    // actual target so the rename happens in the real target's directory.
    // v0.30.3 codex R20 P2 + R23 P2: resolve the symlink chain to its
    // final target WITHOUT requiring it to exist. `read_link` only
    // follows ONE hop, so chained dotfile symlinks (symlink → symlink →
    // file) would leave `real_path` still a symlink and rename would
    // replace the intermediate link instead of updating the final
    // target. Loop through hops until we hit a non-symlink, with a
    // cycle guard so a malicious symlink loop can't hang us.
    /// v0.30.4 D3 (deferred from codex R23 P2-#3 follow-up prediction):
    /// the v0.30.3 implementation used a fixed `for _ in 0..40` hop
    /// counter as a coarse cycle guard.  Two problems:
    ///
    ///   1. A symlink at hop 41 of a *legitimate* deep chain would
    ///      silently return the wrong path (the 40th-hop intermediate
    ///      symlink), and the subsequent rename would replace that
    ///      intermediate link instead of the real target.
    ///   2. A cycle of length > 40 would still detect via the counter,
    ///      but a cycle of length ≤ 40 would also exhaust the counter
    ///      without distinguishing "legitimate long chain" from
    ///      "malicious loop".
    ///
    /// Fix: visited-set cycle detection using the **raw constructed
    /// path string** of each hop as the dedup key, plus a 256-hop
    /// safety ceiling for chains that evade string-equality cycle
    /// detection (e.g. a chain that laundered through `..` segments
    /// each iteration).
    ///
    /// We intentionally do NOT use `Path::canonicalize` for the dedup
    /// key.  `canonicalize` resolves the *entire* chain at once: in a
    /// non-cyclic chain `A → B → C → target` where the terminal target
    /// exists, `canonicalize(A) == canonicalize(B) == canonicalize(C)
    /// == canonical_target`, so a string-based set would false-detect
    /// every multi-hop chain as a cycle on hop 2.  The raw constructed
    /// path is the only key that gives O(1) literal cycle detection
    /// without breaking legitimate chains.
    ///
    /// This catches the common `A → B → A` cycle form (the failure
    /// mode codex flagged); cycles that exploit equivalent-but-
    /// distinct path representations (e.g., `./A` vs the absolute
    /// `/full/A` reachable via parent-join) are caught by the 256-hop
    /// safety ceiling rather than the visited-set.
    fn resolve_symlink_chain(start: &std::path::Path) -> std::path::PathBuf {
        let mut current = start.to_path_buf();
        let mut visited: std::collections::HashSet<std::path::PathBuf> =
            std::collections::HashSet::new();
        const SAFETY_HOP_CEILING: usize = 256;
        for _ in 0..SAFETY_HOP_CEILING {
            if !visited.insert(current.clone()) {
                tracing::warn!(
                    "atomic_write: symlink cycle detected at {}, returning last hop",
                    current.display()
                );
                return current;
            }
            match std::fs::symlink_metadata(&current) {
                Ok(m) if m.file_type().is_symlink() => match std::fs::read_link(&current) {
                    Ok(target) => {
                        current = if target.is_absolute() {
                            target
                        } else {
                            current.parent().map(|p| p.join(&target)).unwrap_or(target)
                        };
                    }
                    Err(_) => return current, // can't read link — give up here
                },
                _ => return current, // non-symlink or missing — done
            }
        }
        tracing::warn!(
            "atomic_write: symlink chain exceeded {} hops at {}, returning last hop",
            SAFETY_HOP_CEILING,
            current.display()
        );
        current
    }
    let real_path: std::path::PathBuf = match std::fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_symlink() => resolve_symlink_chain(path),
        Ok(_) => path.to_path_buf(),
        Err(_) => path.to_path_buf(), // fresh write — no metadata available
    };
    // v0.30.3 codex R14 P2-#3: include PID + nanoseconds in the tmp
    // path so two concurrent processes writing the same target don't
    // share `<target>.tmp` — that race let one writer delete the
    // other's in-progress tmp file. With unique tmp paths each writer
    // operates on its own inode and the final rename is the only
    // serialization point (which is correct, atomic, last-write-wins).
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let file_name_str = real_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("rein");
    let tmp_name = format!("{file_name_str}.tmp.{pid}.{nanos}");
    let tmp_path = real_path.with_file_name(tmp_name);

    // v0.30.3 codex R1 P1 + R2 P2: capture target's existing mode and apply
    // it to the tmp file AT CREATION TIME (not post-write) so secret content
    // is never on disk world-readable even briefly. Default `0600` for
    // fresh-write — these are AI client config files that may contain API
    // tokens, OAuth secrets, MCP bearer tokens; group/other read is
    // never legitimate.
    //
    // v0.30.4 D5 (deferred from v0.30.3 audit cycle): also capture the
    // target's owning uid:gid so a sudo-installed rein binary writing a
    // user-owned config (e.g., `~/.claude.json` initially created by the
    // user) does not silently change ownership to root.  The pre-D5
    // behavior preserved mode bits via `OpenOptionsExt::mode` but the
    // `rename(tmp, target)` step replaced the inode and therefore the
    // ownership.  In a non-sudo run uid/gid match the writer's
    // identity so the post-write `chown` is a no-op; in a sudo run
    // (writer = root, target was user-owned) the explicit `chown`
    // restores the user's ownership before the rename.
    //
    // Capture order matches mode: read once via metadata, used at chown
    // time below.  `MetadataExt::uid` / `gid` return `u32`; fresh-write
    // case (no target) leaves the capture as `None` and the post-write
    // chown is skipped (writer's identity is the only meaningful default
    // and `OpenOptions` already gives us that).
    #[cfg(unix)]
    let target_mode: u32 = std::fs::metadata(&real_path)
        .ok()
        .map(|m| {
            use std::os::unix::fs::PermissionsExt;
            m.permissions().mode()
        })
        .unwrap_or(0o600);
    #[cfg(unix)]
    let target_uid_gid: Option<(u32, u32)> = std::fs::metadata(&real_path).ok().map(|m| {
        use std::os::unix::fs::MetadataExt;
        (m.uid(), m.gid())
    });

    // Inner closure so we can clean up tmp on any error via a single `match`.
    let write_and_sync = || -> io::Result<()> {
        // v0.30.3 codex R3 P2: `OpenOptions::.mode(...)` only applies to
        // NEWLY-CREATED inodes. If a `.tmp` orphan from a previous crash
        // (or a user-created file) already exists, `create(true) +
        // truncate(true)` reuses that inode WITH ITS EXISTING PERMS —
        // which may be world-readable. Result: secret config content sits
        // on disk world-readable, then the rename inherits those perms
        // onto the production config. Remove any stale tmp first (ignore
        // NotFound), then `create_new` so we get a fresh inode with the
        // intended restrictive mode.
        match std::fs::remove_file(&tmp_path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        #[cfg(unix)]
        let mut file = {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(target_mode)
                .open(&tmp_path)?
        };
        #[cfg(not(unix))]
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(content.as_bytes())?;
        file.sync_all()?;
        // Explicit drop before rename — close the fd so the rename sees
        // a fully-flushed file on platforms where this matters.
        drop(file);
        // On Unix the mode is set at open-time above. On non-Unix
        // platforms we have no mode bits to set.
        Ok(())
    };

    if let Err(e) = write_and_sync() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }

    // v0.30.4 D5: preserve original ownership via post-write chown.
    // Only invoked when we captured a `target_uid_gid` above (i.e., the
    // target file existed before our write).  In a fresh-write case the
    // tmp file inherits the writer's identity, which is the only
    // sensible default.  In a sudo install (root writing a user-owned
    // config) this restores the user's uid:gid before the atomic
    // rename so the production file remains user-owned.
    //
    // Failure is non-fatal: cross-user `chown` without CAP_CHOWN
    // returns EPERM, which is the expected outcome when a non-root
    // process is asked to write a config it doesn't own.  In that
    // case we log a WARN and proceed with the writer's identity —
    // the alternative (bailing on the write) would be worse for the
    // common in-place edit case where the writer IS the target's
    // owner and the chown is a no-op anyway.
    #[cfg(unix)]
    if let Some((uid, gid)) = target_uid_gid {
        use std::os::unix::fs::chown;
        if let Err(e) = chown(&tmp_path, Some(uid), Some(gid)) {
            tracing::warn!(
                "atomic_write: chown {} -> {}:{} failed: {} (cross-user install? \
                 proceeding without ownership preservation)",
                tmp_path.display(),
                uid,
                gid,
                e
            );
        }
    }

    // v0.30.3 codex R15 P2: on Windows `std::fs::rename` can fail when
    // the target already exists or is held open by another process
    // (e.g. Claude Code reading the config). Best-effort remove first
    // before rename — non-atomic on Windows but the only std-only
    // workaround. Unix rename already overwrites in place atomically.
    #[cfg(windows)]
    {
        let _ = std::fs::remove_file(&real_path);
    }
    if let Err(e) = std::fs::rename(&tmp_path, &real_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }

    Ok(())
}

/// The config layout a client reads, which decides how the `rein` entry is
/// written and how `rein doctor` finds it again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientShape {
    /// `mcpServers.rein = { command, args }` (Claude, Cursor, Windsurf, Gemini, Antigravity)
    McpServersJson,
    /// VS Code user `mcp.json`: `servers.rein = { type: "stdio", command, args }`
    VsCodeJson,
    /// `opencode.json`: `mcp.rein = { type: "local", command: [..] }`
    OpenCodeJson,
    /// Codex `config.toml`: `[mcp_servers.rein]` plus hooks
    CodexToml,
    /// Grok Build terminal UI `config.toml`: `[mcp_servers.rein]` only
    GrokToml,
}

/// One MCP client `rein init` knows how to configure.
#[derive(Debug, Clone)]
pub struct McpClient {
    /// Stable id for `--only` / `--skip` and `--json` output.
    pub id: &'static str,
    pub name: &'static str,
    pub path: PathBuf,
    pub shape: ClientShape,
    /// Desktop app usually launched from the Dock / Start menu, which often
    /// does not inherit the shell `PATH`; its entry gets an absolute command.
    pub gui_app: bool,
    /// The config file holds only MCP servers, so `rein init` may create it
    /// when the app is installed but has never saved one. Files that also
    /// hold the app's own state are never created by rein.
    pub creatable: bool,
    /// Directories whose presence means the app is installed.
    pub install_dirs: Vec<PathBuf>,
    /// Executables on `PATH` that mean the app is installed.
    pub binaries: &'static [&'static str],
    /// macOS app bundle names (in `/Applications` or `~/Applications`).
    pub mac_apps: &'static [&'static str],
}

#[cfg(test)]
impl McpClient {
    /// A client with no install signals, for tests.
    pub(crate) fn for_test(
        name: &'static str,
        path: PathBuf,
        shape: ClientShape,
        gui_app: bool,
    ) -> Self {
        McpClient {
            id: name,
            name,
            path,
            shape,
            gui_app,
            creatable: false,
            install_dirs: Vec::new(),
            binaries: &[],
            mac_apps: &[],
        }
    }
}

/// The per-user application config directory: `~/Library/Application Support`
/// on macOS, `%APPDATA%` on Windows, `$XDG_CONFIG_HOME` or `~/.config`
/// elsewhere.
fn app_config_dir(home: &Path) -> PathBuf {
    if cfg!(target_os = "macos") {
        home.join("Library").join("Application Support")
    } else if cfg!(windows) {
        std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join("AppData").join("Roaming"))
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .unwrap_or_else(|| home.join(".config"))
    }
}

/// The user's home directory: `HOME`, or `USERPROFILE` on Windows.
/// Shared by `rein init` and `rein doctor` so both inspect the same files.
pub fn user_home() -> Option<PathBuf> {
    let non_empty = |var: &str| std::env::var_os(var).filter(|v| !v.is_empty());
    non_empty("HOME")
        .or_else(|| {
            if cfg!(windows) {
                non_empty("USERPROFILE")
            } else {
                None
            }
        })
        .map(PathBuf::from)
}

fn env_dir(var: &str, default: PathBuf) -> PathBuf {
    std::env::var_os(var)
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .unwrap_or(default)
}

/// Codex's config directory: `$CODEX_HOME` when set (absolute), else `~/.codex`.
pub fn codex_home(home: &Path) -> PathBuf {
    env_dir("CODEX_HOME", home.join(".codex"))
}

/// Every MCP client config location `rein init` and `rein doctor` look at.
/// `CODEX_HOME` and `GROK_HOME` move those clients' config directories.
pub fn known_mcp_clients(home: &Path) -> Vec<McpClient> {
    let app = app_config_dir(home);
    let codex_home = codex_home(home);
    let grok_home = env_dir("GROK_HOME", home.join(".grok"));
    let gemini = home.join(".gemini");
    vec![
        McpClient {
            id: "claude-code",
            name: "Claude Code",
            path: home.join(".claude.json"),
            shape: ClientShape::McpServersJson,
            gui_app: false,
            creatable: false,
            install_dirs: vec![home.join(".claude")],
            binaries: &["claude"],
            mac_apps: &[],
        },
        McpClient {
            id: "claude-desktop",
            name: "Claude Desktop",
            path: app.join("Claude").join("claude_desktop_config.json"),
            shape: ClientShape::McpServersJson,
            gui_app: true,
            creatable: true,
            install_dirs: vec![app.join("Claude")],
            binaries: &[],
            mac_apps: &["Claude.app"],
        },
        McpClient {
            id: "cursor",
            name: "Cursor / Grok Build",
            path: home.join(".cursor").join("mcp.json"),
            shape: ClientShape::McpServersJson,
            gui_app: true,
            creatable: true,
            install_dirs: vec![home.join(".cursor")],
            binaries: &["cursor"],
            mac_apps: &["Cursor.app"],
        },
        McpClient {
            id: "windsurf",
            name: "Windsurf",
            path: home
                .join(".codeium")
                .join("windsurf")
                .join("mcp_config.json"),
            shape: ClientShape::McpServersJson,
            gui_app: true,
            creatable: true,
            install_dirs: vec![home.join(".codeium").join("windsurf")],
            binaries: &["windsurf"],
            mac_apps: &["Windsurf.app"],
        },
        McpClient {
            id: "vscode",
            name: "VS Code",
            path: app.join("Code").join("User").join("mcp.json"),
            shape: ClientShape::VsCodeJson,
            gui_app: true,
            creatable: true,
            install_dirs: vec![app.join("Code").join("User")],
            binaries: &["code"],
            mac_apps: &["Visual Studio Code.app"],
        },
        McpClient {
            id: "gemini",
            name: "Gemini CLI",
            path: gemini.join("settings.json"),
            shape: ClientShape::McpServersJson,
            gui_app: false,
            creatable: false,
            // `~/.gemini` is shared with Antigravity, so only the binary counts.
            install_dirs: vec![],
            binaries: &["gemini"],
            mac_apps: &[],
        },
        McpClient {
            id: "antigravity",
            name: "Antigravity",
            path: gemini.join("config").join("mcp_config.json"),
            shape: ClientShape::McpServersJson,
            gui_app: true,
            creatable: true,
            install_dirs: vec![
                gemini.join("antigravity"),
                gemini.join("antigravity-cli"),
                gemini.join("antigravity-ide"),
            ],
            binaries: &["agy"],
            mac_apps: &["Antigravity.app"],
        },
        McpClient {
            id: "grok",
            name: "Grok Build CLI",
            path: grok_home.join("config.toml"),
            shape: ClientShape::GrokToml,
            gui_app: false,
            creatable: false,
            install_dirs: vec![grok_home],
            binaries: &["grok"],
            mac_apps: &[],
        },
        McpClient {
            id: "codex",
            name: "Codex",
            path: codex_home.join("config.toml"),
            shape: ClientShape::CodexToml,
            gui_app: false,
            creatable: false,
            install_dirs: vec![codex_home],
            binaries: &["codex"],
            mac_apps: &[],
        },
        McpClient {
            id: "opencode",
            name: "OpenCode",
            path: home.join(".config").join("opencode").join("opencode.json"),
            shape: ClientShape::OpenCodeJson,
            gui_app: false,
            creatable: false,
            install_dirs: vec![home.join(".config").join("opencode")],
            binaries: &["opencode"],
            mac_apps: &[],
        },
    ]
}

/// What `rein init` found for one client.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ClientState {
    /// No config file and no sign the app is installed.
    NotInstalled,
    /// The config already has a `rein` entry.
    Configured,
    /// The config exists without a `rein` entry.
    Ready,
    /// Installed, MCP-only config file missing or empty: rein creates it.
    WillCreate,
    /// Installed, but its config file also holds app state and does not
    /// exist yet: start the app once, then run `rein init` again.
    NeedsFirstRun,
    /// The config exists but cannot be read or parsed.
    Unreadable,
    /// Grok Build CLI with a Cursor `mcp.json` present: Grok imports it.
    CoveredByCursor,
}

impl ClientState {
    fn label(self) -> &'static str {
        match self {
            ClientState::NotInstalled => "not installed",
            ClientState::Configured => "configured",
            ClientState::Ready => "ready",
            ClientState::WillCreate => "ready (config will be created)",
            ClientState::NeedsFirstRun => "installed, start it once first",
            ClientState::Unreadable => "config unreadable",
            ClientState::CoveredByCursor => "uses Cursor's mcp.json",
        }
    }

    /// Selected when the user does not choose explicitly.
    fn default_selected(self) -> bool {
        matches!(self, ClientState::Ready | ClientState::WillCreate)
    }

    /// `rein init` can write this client (re-running on `Configured` is a
    /// no-op for the MCP entry and re-checks Codex hooks).
    fn configurable(self) -> bool {
        matches!(
            self,
            ClientState::Ready | ClientState::WillCreate | ClientState::Configured
        )
    }
}

/// Detection result for one client, also the `--list --json` row.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ClientStatus {
    pub id: &'static str,
    pub name: &'static str,
    pub state: ClientState,
    pub config_path: PathBuf,
    /// Command `rein init` would write.
    pub command: String,
    /// The command already in the config's `rein` entry.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub configured_command: Option<String>,
    /// Whether configuring also installs hooks (Codex).
    pub hooks: bool,
    /// Why the app counts as installed.
    pub detected_by: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Filled for `--dry-run --json`: part of the plan.
    pub selected: bool,
    /// Grok Build: it will load rein through Cursor's `mcp.json` once
    /// Cursor is configured in the same run.
    #[serde(skip)]
    pub covered_after_cursor: bool,
}

/// Inputs to detection that tests need to replace.
pub struct DetectEnv<'a> {
    pub on_path: &'a dyn Fn(&str) -> bool,
    pub mac_app_dirs: Vec<PathBuf>,
    pub gui_command: String,
    pub no_hooks: bool,
}

impl DetectEnv<'_> {
    fn real(home: &Path, no_hooks: bool) -> DetectEnv<'static> {
        DetectEnv {
            on_path: &|bin: &str| find_on_path(bin).is_some(),
            mac_app_dirs: if cfg!(target_os = "macos") {
                vec![PathBuf::from("/Applications"), home.join("Applications")]
            } else {
                vec![]
            },
            gui_command: resolve_rein_command(),
            no_hooks,
        }
    }
}

pub fn detect_clients(clients: &[McpClient], env: &DetectEnv<'_>) -> Vec<ClientStatus> {
    // Grok Build imports Cursor's mcp.json unless `[compat.cursor] mcps = false`.
    let cursor_has_rein = clients
        .iter()
        .find(|c| c.id == "cursor")
        .is_some_and(|c| c.path.exists() && matches!(rein_entry_command(c), Ok(Some(_))));
    let mut statuses = clients
        .iter()
        .map(|client| {
            let mut detected_by = Vec::new();
            if client.path.exists() {
                detected_by.push(format!("config {}", client.path.display()));
            }
            for dir in &client.install_dirs {
                if dir.is_dir() {
                    detected_by.push(format!("dir {}", dir.display()));
                }
            }
            for bin in client.binaries {
                if (env.on_path)(bin) {
                    detected_by.push(format!("`{bin}` on PATH"));
                }
            }
            for app in client.mac_apps {
                if let Some(dir) = env.mac_app_dirs.iter().find(|d| d.join(app).is_dir()) {
                    detected_by.push(format!("{}", dir.join(app).display()));
                }
            }

            let mut configured_command = None;
            let mut note = None;
            let mut state = if client.path.exists() {
                match rein_entry_command(client) {
                    Ok(Some(cmd)) => {
                        configured_command = Some(cmd);
                        ClientState::Configured
                    }
                    Ok(None) => {
                        let empty = std::fs::read_to_string(&client.path)
                            .is_ok_and(|c| c.trim().is_empty());
                        let toml =
                            matches!(client.shape, ClientShape::CodexToml | ClientShape::GrokToml);
                        let symlink = std::fs::symlink_metadata(&client.path)
                            .is_ok_and(|m| m.file_type().is_symlink());
                        if empty && symlink && !toml {
                            note = Some(
                                "config is a symlink to an empty file; put `{}` in it first"
                                    .to_string(),
                            );
                            ClientState::Unreadable
                        } else if empty && client.creatable {
                            ClientState::WillCreate
                        } else if empty && !toml {
                            note = Some("config file is empty".to_string());
                            ClientState::Unreadable
                        } else {
                            ClientState::Ready
                        }
                    }
                    Err(e) => {
                        note = Some(e);
                        ClientState::Unreadable
                    }
                }
            } else if std::fs::symlink_metadata(&client.path)
                .is_ok_and(|m| m.file_type().is_symlink())
            {
                // `exists()` follows links: this one points nowhere.
                note = Some("config is a symlink to a missing file".to_string());
                ClientState::Unreadable
            } else if detected_by.is_empty() {
                ClientState::NotInstalled
            } else if client.creatable {
                ClientState::WillCreate
            } else {
                ClientState::NeedsFirstRun
            };
            if client.shape == ClientShape::GrokToml
                && matches!(state, ClientState::Ready | ClientState::NeedsFirstRun)
                && cursor_has_rein
                && grok_imports_cursor(&client.path)
            {
                state = ClientState::CoveredByCursor;
            }
            if client.id == "antigravity" && state != ClientState::NotInstalled {
                if let Some(home) = client
                    .path
                    .parent()
                    .and_then(Path::parent)
                    .and_then(Path::parent)
                    .and_then(Path::to_str)
                {
                    if state != ClientState::Unreadable {
                        if let Some(legacy) = antigravity_legacy_note(home) {
                            note = Some(legacy);
                        }
                    }
                }
            }
            if client.shape == ClientShape::CodexToml
                && state == ClientState::Configured
                && !env.no_hooks
                && codex_hooks_incomplete(&client.path)
            {
                note = Some(
                    "Codex hooks are not fully installed; `rein init --only codex` adds them"
                        .to_string(),
                );
            }
            let legacy = (client.shape == ClientShape::CodexToml && state == ClientState::Ready)
                .then(|| codex_legacy_entry_summary(&client.path))
                .flatten();
            ClientStatus {
                id: client.id,
                name: client.name,
                state,
                config_path: client.path.clone(),
                command: if let Some(legacy) = legacy {
                    legacy
                } else if client.gui_app {
                    env.gui_command.clone()
                } else {
                    "rein".to_string()
                },
                configured_command,
                hooks: client.shape == ClientShape::CodexToml && !env.no_hooks,
                detected_by,
                note,
                selected: false,
                covered_after_cursor: false,
            }
        })
        .collect::<Vec<_>>();
    let cursor_pending = statuses
        .iter()
        .any(|s| s.id == "cursor" && s.state.default_selected());
    for (st, client) in statuses.iter_mut().zip(clients) {
        if client.shape == ClientShape::GrokToml
            && matches!(st.state, ClientState::Ready | ClientState::NeedsFirstRun)
            && cursor_pending
            && grok_imports_cursor(&client.path)
        {
            st.covered_after_cursor = true;
            st.note =
                Some("will load rein from Cursor's mcp.json once Cursor is configured".into());
        }
    }
    statuses
}

/// What `configure_toml_client` will copy from an old `[mcp.rein]` entry,
/// for the plan: its command, or `remote url` (the url itself is not shown).
fn codex_legacy_entry_summary(path: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(path).ok()?;
    let root: toml::Value = toml::from_str(&raw).ok()?;
    let entry = root.get("mcp")?.get("rein")?;
    let what = match entry.get("command").and_then(|c| c.as_str()) {
        Some(c) => c.to_string(),
        None if entry.get("url").is_some() => "remote url".to_string(),
        None => return None,
    };
    Some(format!("{what} (copied from [mcp.rein])"))
}

/// Whether Grok Build imports Cursor's `mcp.json`: on unless its config
/// sets `[compat.cursor] mcps = false`. A missing or unparsable config keeps
/// the default.
pub fn grok_imports_cursor(grok_config: &Path) -> bool {
    std::fs::read_to_string(grok_config)
        .ok()
        .and_then(|raw| toml::from_str::<toml::Value>(&raw).ok())
        .and_then(|root| root.get("compat")?.get("cursor")?.get("mcps")?.as_bool())
        .unwrap_or(true)
}

/// The command written into desktop-app entries: the `rein` the shell would
/// run (kept as found, so a Homebrew or cargo symlink keeps tracking
/// upgrades), else this executable unless it is a cargo build artifact,
/// else plain `rein`.
fn resolve_rein_command() -> String {
    if let Some(found) = find_on_path("rein") {
        return found.display().to_string();
    }
    if let Ok(exe) = std::env::current_exe() {
        let in_target = exe.components().any(|c| c.as_os_str() == "target");
        if exe.is_absolute() && !in_target {
            return exe.display().to_string();
        }
    }
    "rein".to_string()
}

fn find_on_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    // Windows: keep an explicit extension (`rein.exe`), else try the usual
    // executable ones (`code.cmd` launchers included).
    let files: Vec<String> = if cfg!(windows) && Path::new(name).extension().is_none() {
        [".exe", ".cmd", ".bat", ".com"]
            .iter()
            .map(|ext| format!("{name}{ext}"))
            .collect()
    } else {
        vec![name.to_string()]
    };
    std::env::split_paths(&path)
        .filter(|dir| dir.is_absolute())
        .flat_map(|dir| files.iter().map(move |f| dir.join(f)))
        .find(|candidate| is_executable_file(candidate))
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// The `rein` entry's command in a client config, for `rein init` and
/// `rein doctor`. `Ok(None)`: the file has no `rein` entry. `Ok(Some(""))`:
/// a remote (url) entry, nothing local to start. `Err`: unreadable,
/// unparsable, or a `rein` entry with neither a command nor a url. Error
/// text never quotes the file's contents (it may hold credentials).
pub fn rein_entry_command(client: &McpClient) -> Result<Option<String>, String> {
    const NO_COMMAND: &str = "the `rein` entry has neither a command nor a url";
    let raw = std::fs::read_to_string(&client.path).map_err(|e| e.to_string())?;
    match client.shape {
        ClientShape::CodexToml | ClientShape::GrokToml => {
            let root: toml::Value =
                toml::from_str(&raw).map_err(|e| toml_syntax_error(&raw, &e))?;
            let servers = match root.get("mcp_servers") {
                None => return Ok(None),
                Some(t) if !t.is_table() => return Err("`mcp_servers` is not a table".to_string()),
                Some(t) => t,
            };
            let Some(entry) = servers.get("rein") else {
                return Ok(None);
            };
            match entry.get("command").and_then(|c| c.as_str()) {
                Some(c) if !c.trim().is_empty() => Ok(Some(c.to_string())),
                _ if entry.get("url").and_then(|u| u.as_str()).is_some() => Ok(Some(String::new())),
                _ => Err(NO_COMMAND.to_string()),
            }
        }
        shape => {
            // Empty (e.g. Antigravity's post-migration placeholder): no servers.
            if raw.trim().is_empty() {
                return Ok(None);
            }
            let root: serde_json::Value =
                serde_json::from_str(&strip_jsonc(&raw)).map_err(|e| json_syntax_error(&e))?;
            let key = match shape {
                ClientShape::VsCodeJson => "servers",
                ClientShape::OpenCodeJson => "mcp",
                _ => "mcpServers",
            };
            if !root.is_object() {
                return Err("config is not a JSON object".to_string());
            }
            let servers = match root.get(key) {
                None => return Ok(None),
                Some(m) if !m.is_object() => return Err(format!("`{key}` is not a JSON object")),
                Some(m) => m,
            };
            let Some(entry) = servers.get("rein") else {
                return Ok(None);
            };
            // OpenCode wants the command as one array; the others a string.
            let command = match (shape, entry.get("command")) {
                (ClientShape::OpenCodeJson, Some(serde_json::Value::Array(parts))) => {
                    parts.first().and_then(|c| c.as_str())
                }
                (ClientShape::OpenCodeJson, Some(serde_json::Value::String(_))) => {
                    return Err(
                        "OpenCode needs `command` as an array, e.g. [\"rein\", \"serve\"]"
                            .to_string(),
                    )
                }
                (_, Some(serde_json::Value::String(c))) => Some(c.as_str()),
                (_, Some(serde_json::Value::Array(_))) => {
                    return Err(
                        "`command` must be a string here; put arguments in `args`".to_string()
                    )
                }
                _ => None,
            };
            match command {
                Some(c) if !c.trim().is_empty() => Ok(Some(c.to_string())),
                _ if ["url", "serverUrl", "httpUrl"]
                    .iter()
                    .any(|k| entry.get(*k).and_then(|u| u.as_str()).is_some()) =>
                {
                    Ok(Some(String::new()))
                }
                _ => Err(NO_COMMAND.to_string()),
            }
        }
    }
}

/// Whether the `rein` entry's command can only be resolved by the client:
/// it uses a `${...}` substitution (VS Code), is a relative path (looked up
/// from the client's working directory), or is a bare name and the entry
/// sets its own `PATH` in `env`. Doctor reports such commands as
/// unverified. An absolute path is never client-resolved.
pub fn rein_entry_command_is_client_resolved(client: &McpClient, command: &str) -> bool {
    if command.contains("${") {
        return true;
    }
    let as_path = Path::new(command);
    if as_path.is_absolute() {
        return false;
    }
    if as_path.components().count() > 1 {
        return true;
    }
    let Ok(raw) = std::fs::read_to_string(&client.path) else {
        return false;
    };
    let env_has_path = |env: Option<&serde_json::Value>| {
        env.and_then(|e| e.as_object())
            .is_some_and(|e| e.contains_key("PATH"))
    };
    match client.shape {
        ClientShape::CodexToml | ClientShape::GrokToml => toml::from_str::<toml::Value>(&raw)
            .ok()
            .and_then(|r| {
                r.get("mcp_servers")?
                    .get("rein")?
                    .get("env")?
                    .get("PATH")
                    .map(|_| ())
            })
            .is_some(),
        shape => {
            let key = match shape {
                ClientShape::VsCodeJson => "servers",
                ClientShape::OpenCodeJson => "mcp",
                _ => "mcpServers",
            };
            serde_json::from_str::<serde_json::Value>(&strip_jsonc(&raw))
                .ok()
                .is_some_and(|root| {
                    let entry = &root[key]["rein"];
                    env_has_path(entry.get("env")) || env_has_path(entry.get("environment"))
                })
        }
    }
}

/// Position of a TOML syntax error without the source excerpt that
/// `toml::de::Error`'s `Display` includes.
fn toml_syntax_error(raw: &str, e: &toml::de::Error) -> String {
    let Some(before) = e.span().and_then(|span| raw.get(..span.start)) else {
        return "TOML syntax error".to_string();
    };
    let line = before.matches('\n').count() + 1;
    let column = before.rsplit('\n').next().map_or(0, |l| l.chars().count()) + 1;
    format!("TOML syntax error at line {line}, column {column}")
}

/// Position of a JSON syntax error, never the offending text.
fn json_syntax_error(e: &serde_json::Error) -> String {
    format!(
        "JSON syntax error at line {}, column {}",
        e.line(),
        e.column()
    )
}

/// Whether a configured command can be started: an absolute or relative
/// path must be an executable file; a bare name must be found on `PATH`.
pub fn command_resolves(command: &str) -> bool {
    if command.is_empty() {
        return true; // remote entry, nothing local to resolve
    }
    let path = Path::new(command);
    if path.components().count() > 1 || path.is_absolute() {
        is_executable_file(path)
    } else {
        find_on_path(command).is_some()
    }
}

/// Options for `rein init`.
#[derive(Debug, Default, Clone)]
pub struct InitOptions {
    pub dry_run: bool,
    pub list: bool,
    pub json: bool,
    /// Comma-separated client ids to configure (no prompt).
    pub only: Option<String>,
    /// Comma-separated client ids to leave out.
    pub skip: Option<String>,
    /// Configure every detected client without asking.
    pub yes: bool,
    /// Codex: add the MCP server only, no hooks.
    pub no_hooks: bool,
}

fn parse_ids(raw: &str, statuses: &[ClientStatus]) -> anyhow::Result<Vec<&'static str>> {
    let mut out = Vec::new();
    for id in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let Some(st) = statuses.iter().find(|s| s.id == id) else {
            let valid: Vec<_> = statuses.iter().map(|s| s.id).collect();
            anyhow::bail!("unknown client `{id}`; valid ids: {}", valid.join(", "));
        };
        if !out.contains(&st.id) {
            out.push(st.id);
        }
    }
    Ok(out)
}

/// Mark `selected` on each status: `--only` if given, else the defaults,
/// minus `--skip`. Errors when `--only` names a client that cannot be
/// configured right now.
pub fn plan_selection(statuses: &mut [ClientStatus], opts: &InitOptions) -> anyhow::Result<()> {
    let skip = match &opts.skip {
        Some(raw) => parse_ids(raw, statuses)?,
        None => Vec::new(),
    };
    match &opts.only {
        Some(raw) => {
            let only = parse_ids(raw, statuses)?;
            for st in statuses.iter_mut() {
                st.selected = only.contains(&st.id) && !skip.contains(&st.id);
                if st.selected
                    && !st.state.configurable()
                    && st.state != ClientState::CoveredByCursor
                {
                    anyhow::bail!(
                        "cannot configure {} ({}): {}",
                        st.id,
                        st.state.label(),
                        st.note.as_deref().unwrap_or(match st.state {
                            ClientState::NeedsFirstRun =>
                                "start the app once so it creates its config, then run rein init again",
                            ClientState::CoveredByCursor =>
                                "Grok Build already loads rein from Cursor's mcp.json",
                            _ => "no config file and the app does not look installed",
                        })
                    );
                }
            }
        }
        None => {
            for st in statuses.iter_mut() {
                st.selected = st.state.default_selected() && !skip.contains(&st.id);
            }
            let cursor_selected = statuses.iter().any(|s| s.id == "cursor" && s.selected);
            for st in statuses.iter_mut() {
                if st.covered_after_cursor && cursor_selected {
                    st.selected = false;
                }
            }
        }
    }
    Ok(())
}

/// Parse the interactive answer: empty = keep the defaults, `all`, `none`,
/// or numbers (1-based, comma or space separated) into `choices`.
fn parse_selection_answer(
    answer: &str,
    choices: usize,
    defaults: &[usize],
) -> Result<Vec<usize>, String> {
    let answer = answer.trim().to_ascii_lowercase();
    match answer.as_str() {
        "" => return Ok(defaults.to_vec()),
        "all" | "a" => return Ok((0..choices).collect()),
        "none" | "n" | "q" => return Ok(Vec::new()),
        _ => {}
    }
    let mut picked = Vec::new();
    for part in answer.split(|c: char| c == ',' || c.is_whitespace()) {
        if part.is_empty() {
            continue;
        }
        let n: usize = part
            .parse()
            .map_err(|_| format!("`{part}` is not a number"))?;
        if n == 0 || n > choices {
            return Err(format!("{n} is not between 1 and {choices}"));
        }
        if !picked.contains(&(n - 1)) {
            picked.push(n - 1);
        }
    }
    Ok(picked)
}

fn print_status_table(statuses: &[ClientStatus], show_selected: bool) {
    for st in statuses {
        let mark = if !show_selected {
            ""
        } else if st.selected {
            "[x] "
        } else {
            "[ ] "
        };
        println!("{mark}{:<20} {:<12} {}", st.name, st.id, st.state.label());
        if st.state != ClientState::NotInstalled {
            println!("      file: {}", st.config_path.display());
            if st.state.configurable() && st.state != ClientState::Configured {
                let hooks = if st.hooks { " + Codex hooks" } else { "" };
                println!("      writes: command `{}`{hooks}", st.command);
            } else if st.state == ClientState::Configured
                && st.hooks
                && codex_hooks_incomplete(&st.config_path)
            {
                println!("      writes: Codex hooks (the handlers still missing)");
            }
            match st.configured_command.as_deref() {
                Some("") => println!("      current entry: remote (url)"),
                Some(cmd) => println!("      current command: `{cmd}`"),
                None => {}
            }
        }
        if let Some(note) = &st.note {
            println!("      note: {note}");
        }
    }
}

/// Indexes of the clients offered in the interactive prompt: configurable
/// ones, minus `--skip` (so `all` cannot bring a skipped client back).
fn interactive_choices(
    statuses: &[ClientStatus],
    opts: &InitOptions,
) -> anyhow::Result<Vec<usize>> {
    let skip = match &opts.skip {
        Some(raw) => parse_ids(raw, statuses)?,
        None => Vec::new(),
    };
    Ok(statuses
        .iter()
        .enumerate()
        .filter(|(_, st)| st.state.configurable() && !skip.contains(&st.id))
        .map(|(i, _)| i)
        .collect())
}

/// Whether `--proxy` may clean up Codex's config: yes unless the user left
/// Codex out with `--skip codex` or an `--only` list without it.
pub fn proxy_may_touch_codex(opts: &InitOptions) -> bool {
    let names_codex = |raw: &Option<String>| {
        raw.as_deref()
            .is_some_and(|r| r.split(',').any(|id| id.trim() == "codex"))
    };
    !names_codex(&opts.skip) && (opts.only.is_none() || names_codex(&opts.only))
}

/// What `run_init` was allowed to do, so `--proxy` follows the same gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitOutcome {
    /// `--list` or `--dry-run`: nothing written by design.
    ReadOnly,
    /// No terminal and neither `--yes` nor `--only`: only the plan was printed.
    PlanOnly,
    /// The prompt was closed without an answer (end of input).
    Aborted,
    /// The user's selection was applied (possibly an empty one).
    Applied,
}

/// `rein init`: detect installed coding agents, let the user choose, and
/// write rein into the chosen ones. Errors if any selected client failed.
pub fn run_init(opts: &InitOptions) -> anyhow::Result<InitOutcome> {
    let home_path =
        user_home().ok_or_else(|| anyhow::anyhow!("HOME environment variable is not set"))?;
    let home = home_path.to_string_lossy().into_owned();
    let clients = known_mcp_clients(&home_path);
    let env = DetectEnv::real(&home_path, opts.no_hooks);
    let mut statuses = detect_clients(&clients, &env);

    if opts.list {
        if opts.json {
            println!("{}", serde_json::to_string_pretty(&statuses)?);
        } else {
            print_status_table(&statuses, false);
        }
        return Ok(InitOutcome::ReadOnly);
    }

    plan_selection(&mut statuses, opts)?;

    if opts.dry_run {
        if opts.json {
            println!("{}", serde_json::to_string_pretty(&statuses)?);
        } else {
            println!("[dry-run] nothing is written. Plan ([x] = would be configured):");
            print_status_table(&statuses, true);
        }
        return Ok(InitOutcome::ReadOnly);
    }

    let explicit = opts.only.is_some() || opts.yes;
    if !explicit {
        use std::io::IsTerminal;
        let interactive = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
        if !interactive {
            println!("Detected clients ([x] = would be configured):");
            print_status_table(&statuses, true);
            println!(
                "Nothing written: not running in a terminal. Re-run with --yes to \
                 configure the [x] clients, or --only <ids> to choose."
            );
            return Ok(InitOutcome::PlanOnly);
        }
        let choices = interactive_choices(&statuses, opts)?;
        if choices.is_empty() {
            print_status_table(&statuses, false);
            println!("No coding agent found that rein can configure.");
            return Ok(InitOutcome::Applied);
        }
        println!("Coding agents rein can configure:");
        let defaults: Vec<usize> = choices
            .iter()
            .enumerate()
            .filter(|(_, &i)| statuses[i].selected)
            .map(|(n, _)| n)
            .collect();
        for (n, &i) in choices.iter().enumerate() {
            let st = &statuses[i];
            let mark = if st.selected { "x" } else { " " };
            let hooks = if st.hooks { " + Codex hooks" } else { "" };
            println!(
                "  {}. [{mark}] {:<20} {}  ({}){hooks}",
                n + 1,
                st.name,
                st.config_path.display(),
                st.state.label()
            );
            if let Some(note) = &st.note {
                println!("         note: {note}");
            }
        }
        let picked = loop {
            print!("Configure which? Enter = the [x] ones, numbers like 1,3, `all` or `none`: ");
            io::stdout().flush()?;
            let mut line = String::new();
            if io::stdin().read_line(&mut line)? == 0 {
                println!("\nNo answer; nothing written.");
                return Ok(InitOutcome::Aborted);
            }
            match parse_selection_answer(&line, choices.len(), &defaults) {
                Ok(p) => break p,
                Err(e) => println!("  {e}"),
            }
        };
        for st in statuses.iter_mut() {
            st.selected = false;
        }
        for n in picked {
            statuses[choices[n]].selected = true;
        }
    }

    // Without `--only`, say which detected clients were left out and why.
    for st in statuses
        .iter()
        .filter(|s| opts.only.is_none() && s.state == ClientState::Unreadable)
    {
        println!(
            "Skipped {} ({}): {}",
            st.name,
            st.config_path.display(),
            st.note.as_deref().unwrap_or("config unreadable")
        );
    }
    let selected: Vec<&ClientStatus> = statuses.iter().filter(|s| s.selected).collect();
    if selected.is_empty() {
        println!("Nothing selected; no files changed.");
        return Ok(InitOutcome::Applied);
    }
    let mut configured = Vec::new();
    let mut configured_ids: Vec<&str> = Vec::new();
    let mut failed = Vec::new();
    for st in selected {
        let client = clients
            .iter()
            .find(|c| c.id == st.id)
            .expect("status comes from the client list");
        if st.state == ClientState::CoveredByCursor {
            println!(
                "{} already loads rein from Cursor's mcp.json; nothing to do",
                st.name
            );
            continue;
        }
        if st.covered_after_cursor && configured_ids.contains(&"cursor") {
            println!(
                "Skipped {}: it loads rein from Cursor's mcp.json, configured above",
                st.name
            );
            continue;
        }
        match configure_one(client, st, &home, opts.no_hooks) {
            Ok(changed) => {
                if changed {
                    println!("Configured {} ({})", st.name, st.config_path.display());
                    configured.push(st.name);
                } else {
                    println!("{} already has rein; nothing changed", st.name);
                }
                configured_ids.push(st.id);
            }
            Err(e) => {
                println!("Failed to configure {}: {e}", st.name);
                failed.push(st.id);
            }
        }
        if let Some(note) = &st.note {
            println!("  note: {note}");
        }
    }
    if !configured.is_empty() {
        println!(
            "Restart {} so it loads rein; then `rein doctor` checks the entries (mcp_clients).",
            configured.join(", ")
        );
    }
    if !failed.is_empty() {
        anyhow::bail!("could not configure: {}", failed.join(", "));
    }
    Ok(InitOutcome::Applied)
}

fn configure_one(
    client: &McpClient,
    status: &ClientStatus,
    home: &str,
    no_hooks: bool,
) -> anyhow::Result<bool> {
    let path = client.path.as_path();
    let command = status.command.as_str();
    match client.shape {
        ClientShape::CodexToml if no_hooks => configure_toml_client(path, true),
        ClientShape::CodexToml => configure_codex_client(path),
        ClientShape::GrokToml => configure_grok_client(path),
        ClientShape::OpenCodeJson => configure_opencode_client(path),
        ClientShape::VsCodeJson if client.creatable => {
            create_or_merge_json(path, "servers", vscode_entry(command))
        }
        ClientShape::VsCodeJson => configure_vscode_client_with(path, command),
        ClientShape::McpServersJson if client.id == "antigravity" => {
            configure_antigravity_client_with(path, home, command)
        }
        ClientShape::McpServersJson if client.creatable => {
            create_or_merge_json(path, "mcpServers", mcp_servers_entry(command))
        }
        ClientShape::McpServersJson => configure_json_client_with(path, command),
    }
}

/// For MCP-only JSON configs rein may create: when the file is missing or
/// empty, publish the complete config (with the `rein` entry) in one
/// no-replace step; otherwise merge into the existing file.
fn create_or_merge_json(
    path: &Path,
    servers_key: &str,
    entry: serde_json::Value,
) -> anyhow::Result<bool> {
    let mut root = serde_json::Map::new();
    root.insert(
        servers_key.to_string(),
        serde_json::json!({ "rein": entry.clone() }),
    );
    let full = serde_json::to_string_pretty(&root)?;
    if ensure_json_file(path, &full)? {
        return Ok(true);
    }
    configure_json_server_entry(path, servers_key, entry)
}

/// Publish `content` at `path` if the file is missing or whitespace-only,
/// without ever overwriting what the client writes at the same moment: a
/// missing file is published with a no-replace link, an empty one is moved
/// aside first. `Ok(true)`: `content` is now the file. `Ok(false)`: the
/// file has (or gained) content of its own; merge into it.
fn ensure_json_file(path: &Path, content: &str) -> anyhow::Result<bool> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(publish_new_file(path, content)?),
        Err(e) => Err(e.into()),
        Ok(meta) if meta.is_file() => {
            if std::fs::read_to_string(path).is_ok_and(|c| c.trim().is_empty()) {
                replace_empty_file(path, content)
            } else {
                Ok(false)
            }
        }
        Ok(meta) if meta.file_type().is_symlink() && !path.exists() => anyhow::bail!(
            "{} is a symlink to a missing file; create its target first",
            path.display()
        ),
        Ok(_) => Ok(false),
    }
}

/// Strip JSONC extensions (// comments, /* */ block comments, trailing commas) to valid JSON.
///
/// String-aware: comments and trailing commas inside a quoted string are
/// preserved verbatim. The previous implementation ran a string-blind regex
/// for trailing-comma stripping AFTER the comment-stripping loop, which would
/// silently mangle any JSON value containing `,]` or `,}` inside a string
/// (low-probability but silent corruption of user config). Trailing-comma
/// stripping is now folded into the same string-aware char loop.
fn strip_jsonc(s: &str) -> String {
    // Two-pass: pass 1 strips comments (string-aware); pass 2 strips trailing
    // commas (string-aware) on the comment-free intermediate. Doing it in two
    // passes (instead of one) keeps each pass simple: a trailing comma may be
    // separated from its closer by a now-stripped comment, and a single-pass
    // implementation would need a lookahead through arbitrary comment runs.
    let mut intermediate = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    let mut in_string = false;
    while let Some(c) = chars.next() {
        if in_string {
            intermediate.push(c);
            if c == '\\' {
                if let Some(&next) = chars.peek() {
                    intermediate.push(next);
                    chars.next();
                }
            } else if c == '"' {
                in_string = false;
            }
        } else if c == '"' {
            in_string = true;
            intermediate.push(c);
        } else if c == '/' {
            match chars.peek() {
                Some('/') => {
                    chars.next();
                    for ch in chars.by_ref() {
                        if ch == '\n' {
                            intermediate.push('\n');
                            break;
                        }
                    }
                }
                Some('*') => {
                    chars.next();
                    while let Some(ch) = chars.next() {
                        if ch == '*' && chars.peek() == Some(&'/') {
                            chars.next();
                            break;
                        }
                    }
                }
                _ => intermediate.push(c),
            }
        } else {
            intermediate.push(c);
        }
    }

    // Pass 2: strip trailing commas before `}` or `]`, but only when NOT
    // inside a quoted string. Replaces the previous regex-based pass which
    // was string-blind. UTF-8 safe — iterates char-by-char, not byte-by-byte,
    // so non-ASCII content inside JSON strings round-trips unchanged.
    let mut out = String::with_capacity(intermediate.len());
    let chars: Vec<char> = intermediate.chars().collect();
    let mut in_string = false;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if in_string {
            out.push(c);
            if c == '\\' && i + 1 < chars.len() {
                // Preserve the escaped char verbatim (incl. `\"` so we don't
                // exit the string state on it).
                out.push(chars[i + 1]);
                i += 2;
                continue;
            }
            if c == '"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if c == '"' {
            in_string = true;
            out.push(c);
            i += 1;
            continue;
        }
        if c == ',' {
            // Peek forward through whitespace for the next non-ws char.
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if j < chars.len() && (chars[j] == '}' || chars[j] == ']') {
                // Trailing comma: drop the comma, keep the whitespace
                // (so line/column numbers in any downstream parse error
                // still match the original).
                i += 1;
                while i < j {
                    out.push(chars[i]);
                    i += 1;
                }
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Claude Desktop / Claude Code / Cursor / Windsurf / Gemini: the
/// `mcpServers.<name>` map with `command` + `args`.
#[cfg(test)]
fn configure_json_client(path: &Path) -> anyhow::Result<bool> {
    configure_json_client_with(path, "rein")
}

fn configure_json_client_with(path: &Path, command: &str) -> anyhow::Result<bool> {
    configure_json_server_entry(path, "mcpServers", mcp_servers_entry(command))
}

/// VS Code's user `mcp.json` (audit U19-02): servers live under `servers`,
/// each with an explicit transport `type`. A `mcpServers` entry there is
/// ignored by VS Code.
#[cfg(test)]
fn configure_vscode_client(path: &Path) -> anyhow::Result<bool> {
    configure_vscode_client_with(path, "rein")
}

fn configure_vscode_client_with(path: &Path, command: &str) -> anyhow::Result<bool> {
    configure_json_server_entry(path, "servers", vscode_entry(command))
}

fn vscode_entry(command: &str) -> serde_json::Value {
    serde_json::json!({
        "type": "stdio",
        "command": command,
        "args": ["serve"]
    })
}

/// OpenCode's `opencode.json` (audit U19-02): servers live under `mcp`, a
/// local server has `type = "local"` and its command as one array.
fn configure_opencode_client(path: &Path) -> anyhow::Result<bool> {
    configure_json_server_entry(
        path,
        "mcp",
        serde_json::json!({
            "type": "local",
            "command": ["rein", "serve"],
            "enabled": true
        }),
    )
}

/// Antigravity (IDE, CLI `agy` and App) shares one global MCP file,
/// `~/.gemini/config/mcp_config.json`, with the usual `mcpServers` map.
/// Antigravity creates it lazily, and its settings migration leaves it as a
/// 0-byte file, so unlike every other client a missing or empty file is
/// filled here. Neither path can overwrite a save the client makes at the
/// same moment: a missing file is published with a no-replace link, and an
/// empty one is first moved aside atomically (see `replace_empty_file`).
///
/// Releases before the shared file read `~/.gemini/antigravity/mcp_config.json`.
/// That file is never written (copying entries between the two files could
/// widen the permissions of credentials in `env`); when it looks active, the
/// user is told to update Antigravity or add rein there by hand.
#[cfg(test)]
fn configure_antigravity_client(path: &Path, home: &str) -> anyhow::Result<bool> {
    configure_antigravity_client_with(path, home, "rein")
}

fn configure_antigravity_client_with(
    path: &Path,
    home: &str,
    command: &str,
) -> anyhow::Result<bool> {
    let changed = create_or_merge_json(path, "mcpServers", mcp_servers_entry(command))?;
    if let Some(note) = antigravity_legacy_note(home) {
        println!("  note: {note}");
    }
    Ok(changed)
}

fn mcp_servers_entry(command: &str) -> serde_json::Value {
    serde_json::json!({
        "command": command,
        "args": ["serve"]
    })
}

/// Grok Build terminal UI (`~/.grok/config.toml`): add `[mcp_servers.rein]`
/// with `toml_edit`, so the user's comments and layout survive.
fn configure_grok_client(path: &Path) -> anyhow::Result<bool> {
    let content = std::fs::read_to_string(path)?;
    let mut doc = parse_toml_doc(&content)?;
    if doc
        .get("mcp_servers")
        .and_then(|t| t.as_table_like())
        .is_some_and(|t| t.contains_key("rein"))
    {
        return Ok(false);
    }
    toml_doc_table(&mut doc, "mcp_servers")
        .ok_or_else(|| anyhow::anyhow!("mcp_servers is not a table"))?
        .insert("rein", rein_toml_table());

    backup_file(path, "toml.bak")?;
    atomic_write_string(path, &doc.to_string())?;
    Ok(true)
}

/// Parse TOML for editing. The error carries the position only, never the
/// source excerpt `toml_edit`'s own message includes.
fn parse_toml_doc(content: &str) -> anyhow::Result<toml_edit::DocumentMut> {
    content.parse().map_err(|e: toml_edit::TomlError| {
        let at = e
            .span()
            .and_then(|span| content.get(..span.start))
            .map(|before| {
                let line = before.matches('\n').count() + 1;
                let column = before.rsplit('\n').next().map_or(0, |l| l.chars().count()) + 1;
                format!(" at line {line}, column {column}")
            })
            .unwrap_or_default();
        anyhow::anyhow!("TOML syntax error{at}")
    })
}

/// The top-level table `key`, created when absent. `key = {}` (inline) is
/// promoted to a regular table, keeping its entries. `None`: not a table.
fn toml_doc_table<'a>(
    doc: &'a mut toml_edit::DocumentMut,
    key: &str,
) -> Option<&'a mut toml_edit::Table> {
    let item = doc.entry(key).or_insert_with(|| {
        let mut t = toml_edit::Table::new();
        t.set_implicit(true);
        toml_edit::Item::Table(t)
    });
    if let Some(inline) = item.as_inline_table() {
        *item = toml_edit::Item::Table(inline.clone().into_table());
    }
    item.as_table_mut()
}

/// `command = "rein"`, `args = ["serve"]` as a `[... .rein]` table.
fn rein_toml_table() -> toml_edit::Item {
    let mut rein = toml_edit::Table::new();
    rein.insert("command", toml_edit::value("rein"));
    let mut args = toml_edit::Array::new();
    args.push("serve");
    rein.insert("args", toml_edit::value(args));
    toml_edit::Item::Table(rein)
}

/// Copy `path` to its `.bak` sibling (`ext` replaces the extension) before
/// a rewrite. `copy` keeps the permissions; the file may hold credentials.
/// A failed backup stops the rewrite.
fn backup_file(path: &Path, ext: &str) -> anyhow::Result<()> {
    let backup = path.with_extension(ext);
    std::fs::copy(path, &backup)
        .map(|_| ())
        .map_err(|e| anyhow::anyhow!("could not back up to {}: {e}", backup.display()))
}

/// Write an edited TOML document when it parses to exactly `expected`;
/// otherwise fall back to re-serialising `expected` (comments are lost,
/// the data is right).
fn write_toml_preserving(
    path: &Path,
    edited: Option<String>,
    expected: &toml::Value,
) -> anyhow::Result<()> {
    let text =
        match edited.filter(|t| toml::from_str::<toml::Value>(t).ok().as_ref() == Some(expected)) {
            Some(t) => t,
            None => toml::to_string_pretty(expected)?,
        };
    atomic_write_string(path, &text)?;
    Ok(())
}

/// A note when the legacy per-IDE config may still be read by an old
/// Antigravity IDE but has no `rein` entry, or cannot be inspected.
/// Missing or empty (current releases can leave an empty placeholder): `None`.
fn antigravity_legacy_note(home: &str) -> Option<String> {
    let legacy = Path::new(home).join(".gemini/antigravity/mcp_config.json");
    let content = match std::fs::read_to_string(&legacy) {
        Ok(c) if c.trim().is_empty() => return None,
        Ok(c) => c,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return None,
        Err(e) => {
            return Some(format!(
                "cannot read legacy Antigravity config {}: {e}",
                legacy.display()
            ))
        }
    };
    let has_rein = serde_json::from_str::<serde_json::Value>(&strip_jsonc(&content))
        .ok()
        .and_then(|root| root.get("mcpServers").and_then(|m| m.get("rein")).cloned())
        .is_some();
    if has_rein {
        None
    } else {
        Some(format!(
            "{} is in use but has no rein entry; older Antigravity IDE releases read it. \
             Update Antigravity, or add the same rein entry there by hand.",
            legacy.display()
        ))
    }
}

/// Skip whitespace and JSONC comments starting at `i`.
fn jsonc_skip_trivia(b: &[u8], mut i: usize) -> usize {
    loop {
        match b.get(i) {
            Some(c) if c.is_ascii_whitespace() => i += 1,
            Some(b'/') if b.get(i + 1) == Some(&b'/') => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            Some(b'/') if b.get(i + 1) == Some(&b'*') => {
                i += 2;
                while i < b.len() && !(b[i] == b'*' && b.get(i + 1) == Some(&b'/')) {
                    i += 1;
                }
                i = (i + 2).min(b.len());
            }
            _ => return i,
        }
    }
}

/// `i` is at an opening quote; returns the index after the closing quote.
fn jsonc_skip_string(b: &[u8], mut i: usize) -> Option<usize> {
    i += 1;
    loop {
        match b.get(i)? {
            b'\\' => i += 2,
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
}

/// `i` is at the first byte of a JSON value; returns the index after it.
fn jsonc_skip_value(b: &[u8], mut i: usize) -> Option<usize> {
    match b.get(i)? {
        b'"' => jsonc_skip_string(b, i),
        b'{' | b'[' => {
            let mut depth = 0usize;
            loop {
                i = jsonc_skip_trivia(b, i);
                match b.get(i)? {
                    b'"' => i = jsonc_skip_string(b, i)?,
                    b'{' | b'[' => {
                        depth += 1;
                        i += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        i += 1;
                        if depth == 0 {
                            return Some(i);
                        }
                    }
                    _ => i += 1,
                }
            }
        }
        _ => {
            while let Some(c) = b.get(i) {
                if matches!(c, b',' | b'}' | b']' | b'/') || c.is_ascii_whitespace() {
                    break;
                }
                i += 1;
            }
            Some(i)
        }
    }
}

/// Leading whitespace of the line holding byte `pos`, when `pos` is the
/// first non-blank byte on that line.
fn line_indent(content: &str, pos: usize) -> Option<&str> {
    let start = content[..pos].rfind('\n').map_or(0, |n| n + 1);
    let lead = &content[start..pos];
    lead.chars().all(|c| c == ' ' || c == '\t').then_some(lead)
}

/// Add `"rein": entry` to the object at root key `servers_key` by editing
/// the text, so the user's comments, key order and layout survive (a full
/// re-serialisation drops all three). `None` when the text has a shape
/// this does not handle; the caller then re-serialises.
fn splice_json_entry(
    content: &str,
    servers_key: &str,
    entry: &serde_json::Value,
) -> Option<String> {
    let b = content.as_bytes();
    let root_open = jsonc_skip_trivia(b, 0);
    if b.get(root_open) != Some(&b'{') {
        return None;
    }
    // Walk the root object's keys looking for `servers_key`.
    let mut i = jsonc_skip_trivia(b, root_open + 1);
    let first_key = (b.get(i) == Some(&b'"')).then_some(i);
    let mut map: Option<(usize, usize)> = None; // (key start, index after the map's `{`)
    loop {
        i = jsonc_skip_trivia(b, i);
        match b.get(i)? {
            b'}' => break,
            b',' => i += 1,
            b'"' => {
                let key_start = i;
                let key_end = jsonc_skip_string(b, i)?;
                i = jsonc_skip_trivia(b, key_end);
                if b.get(i) != Some(&b':') {
                    return None;
                }
                i = jsonc_skip_trivia(b, i + 1);
                if content.get(key_start + 1..key_end - 1) == Some(servers_key) {
                    if b.get(i) != Some(&b'{') {
                        return None;
                    }
                    map = Some((key_start, i + 1));
                    break;
                }
                i = jsonc_skip_value(b, i)?;
            }
            _ => return None,
        }
    }

    let nl = if content.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let unit = first_key
        .and_then(|k| line_indent(content, k))
        .filter(|s| !s.is_empty())
        .unwrap_or("  ");
    let render = |indent: &str| -> Option<String> {
        let mut buf = Vec::new();
        let fmt = serde_json::ser::PrettyFormatter::with_indent(unit.as_bytes());
        let mut ser = serde_json::Serializer::with_formatter(&mut buf, fmt);
        serde::Serialize::serialize(entry, &mut ser).ok()?;
        Some(
            String::from_utf8(buf)
                .ok()?
                .replace('\n', &format!("{nl}{indent}")),
        )
    };

    let mut out = String::with_capacity(content.len() + 128);
    match map {
        Some((key_start, at)) => {
            let outer = line_indent(content, key_start).unwrap_or(unit);
            let inner = format!("{outer}{unit}");
            let next = jsonc_skip_trivia(b, at);
            let empty = b.get(next) == Some(&b'}');
            out.push_str(&content[..at]);
            out.push_str(&format!("{nl}{inner}\"rein\": {}", render(&inner)?));
            let same_line = !content[at..next].contains('\n');
            if !empty && same_line {
                // `{"a": …}` on one line: move the first entry to its own.
                // Only blanks are dropped; a comment before it is kept.
                out.push_str(&format!(",{nl}{inner}"));
                out.push_str(content[at..].trim_start_matches([' ', '\t']));
                return Some(out);
            }
            if !empty {
                out.push(',');
            } else if same_line {
                out.push_str(&format!("{nl}{outer}"));
            }
            out.push_str(&content[at..]);
        }
        None => {
            let at = root_open + 1;
            let inner = format!("{unit}{unit}");
            let next = jsonc_skip_trivia(b, at);
            let empty = b.get(next) == Some(&b'}');
            out.push_str(&content[..at]);
            out.push_str(&format!(
                "{nl}{unit}\"{servers_key}\": {{{nl}{inner}\"rein\": {}{nl}{unit}}}",
                render(&inner)?
            ));
            if !empty {
                out.push(',');
            } else if !content[at..next].contains('\n') {
                out.push_str(nl);
            }
            out.push_str(&content[at..]);
        }
    }
    Some(out)
}

/// Insert `rein` into the client's server map at `servers_key`, creating
/// the map when absent and leaving every other entry untouched.
///
/// The file is read again right before the atomic rename; if the client
/// saved it in between, the merge starts over from the new content instead
/// of replacing the client's save with a stale copy.
fn configure_json_server_entry(
    path: &Path,
    servers_key: &str,
    entry: serde_json::Value,
) -> anyhow::Result<bool> {
    const ATTEMPTS: usize = 3;
    for _ in 0..ATTEMPTS {
        let content = std::fs::read_to_string(path)?;
        // Support JSONC (comments + trailing commas) used by VS Code / Cursor
        let cleaned = strip_jsonc(&content);
        let mut root: serde_json::Value =
            serde_json::from_str(&cleaned).map_err(|e| anyhow::anyhow!(json_syntax_error(&e)))?;

        let servers = root
            .as_object_mut()
            .ok_or_else(|| anyhow::anyhow!("config is not a JSON object"))?
            .entry(servers_key)
            .or_insert_with(|| serde_json::json!({}));

        let servers_obj = servers
            .as_object_mut()
            .ok_or_else(|| anyhow::anyhow!("{servers_key} is not a JSON object"))?;

        if servers_obj.contains_key("rein") {
            return Ok(false);
        }

        servers_obj.insert("rein".to_string(), entry.clone());

        // Edit the text in place so comments, key order and layout survive;
        // re-serialise only when the edited text does not parse to `root`.
        let formatted = match splice_json_entry(&content, servers_key, &entry).filter(|t| {
            serde_json::from_str::<serde_json::Value>(&strip_jsonc(t))
                .ok()
                .as_ref()
                == Some(&root)
        }) {
            Some(t) => t,
            None => serde_json::to_string_pretty(&root)?,
        };
        if std::fs::read_to_string(path)? != content {
            continue; // the client saved meanwhile: merge into its version
        }
        backup_file(path, "json.bak")?;
        // Atomic write: ~/.claude.json corruption breaks Claude Code launch entirely
        // (it refuses to parse partial JSON and drops every pre-existing MCP server,
        // not just rein). See `atomic_write_string` docs for failure-mode rationale.
        atomic_write_string(path, &formatted)?;
        return Ok(true);
    }
    anyhow::bail!(
        "{} kept changing while rein init was updating it; close the app and run rein init again",
        path.display()
    )
}

/// Replace a whitespace-only `path` with `content` without ever discarding
/// data another process writes concurrently.
///
/// The file is renamed aside (atomic), then checked again: if it gained
/// content in the meantime it is linked back (no-replace) and left for the
/// normal merge; otherwise `content` is published with the same no-replace
/// link, so a file the client created after the rename wins and is merged
/// into instead.
fn replace_empty_file(path: &Path, content: &str) -> anyhow::Result<bool> {
    let file_name = path
        .file_name()
        .ok_or_else(|| anyhow::anyhow!("path has no file name"))?
        .to_string_lossy()
        .into_owned();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let aside = path.with_file_name(format!(
        ".{file_name}.rein-empty-{}-{nanos}",
        std::process::id()
    ));
    match std::fs::rename(path, &aside) {
        Ok(()) => {}
        // Someone replaced or removed it first; let the caller re-read.
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.into()),
    }
    let still_empty = std::fs::read_to_string(&aside).is_ok_and(|c| c.trim().is_empty());
    if still_empty {
        let published = match publish_new_file(path, content) {
            Ok(p) => p,
            Err(e) => {
                // Put the original back (no-replace: a file the client
                // created meanwhile wins and the empty one stays aside).
                return match std::fs::hard_link(&aside, path) {
                    Ok(()) => {
                        let _ = std::fs::remove_file(&aside);
                        Err(anyhow::anyhow!("could not write {}: {e}", path.display()))
                    }
                    Err(_) => Err(anyhow::anyhow!(
                        "could not write {}: {e}; the original (empty) file is at {}",
                        path.display(),
                        aside.display()
                    )),
                };
            }
        };
        // Kept, not deleted: a client that had the file open writes into
        // this inode, so its save survives as the `.bak`.
        // An earlier `.bak` holding real content is not replaced by it.
        let backup = path.with_extension("json.bak");
        let backup_has_content =
            std::fs::read_to_string(&backup).is_ok_and(|c| !c.trim().is_empty());
        if !backup_has_content {
            let _ = std::fs::rename(&aside, &backup);
        } else if std::fs::read_to_string(&aside).is_ok_and(|c| c.trim().is_empty()) {
            let _ = std::fs::remove_file(&aside);
        }
        return Ok(published);
    }
    match std::fs::hard_link(&aside, path) {
        Ok(()) => {
            let _ = std::fs::remove_file(&aside);
            Ok(false)
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => anyhow::bail!(
            "{} changed while rein init was updating it; the other copy is kept at {}",
            path.display(),
            aside.display()
        ),
        Err(e) => Err(e.into()),
    }
}

/// Create `path` with `content` only if it still does not exist.
///
/// The content is written and synced to a sibling temp file first, then
/// hard-linked into place: `link` fails with `AlreadyExists` instead of
/// replacing a file another process created meanwhile, and readers never
/// see a partial file. Returns `Ok(false)` when the target appeared.
fn publish_new_file(path: &Path, content: &str) -> io::Result<bool> {
    let file_name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "path has no file name"))?
        .to_string_lossy()
        .into_owned();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let tmp = path.with_file_name(format!(
        ".{file_name}.rein-new-{}-{nanos}",
        std::process::id()
    ));
    let mut opts = std::fs::OpenOptions::new();
    // `create_new`: never reuse or truncate a file someone else put there.
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(&tmp)?;
    let result = (|| {
        f.write_all(content.as_bytes())?;
        f.sync_all()?;
        match std::fs::hard_link(&tmp, path) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(false),
            Err(e) => Err(e),
        }
    })();
    drop(f);
    let _ = std::fs::remove_file(&tmp);
    result
}

// ---------------------------------------------------------------------------
// Proxy alias configuration
// ---------------------------------------------------------------------------

fn proxy_url_host(bind: &str) -> String {
    match bind {
        "0.0.0.0" | "::" => "127.0.0.1".to_string(),
        "::1" => "[::1]".to_string(),
        other if other.contains(':') && !other.starts_with('[') => format!("[{other}]"),
        other => other.to_string(),
    }
}

fn codexsub_provider_override(
    provider_key: &str,
    provider_name: &str,
    proxy_url: &str,
    supports_websockets: bool,
) -> String {
    // codex R7 P2: do NOT bake the proxy token into the generated
    // alias. The template uses Codex CLI's `env_http_headers = { ... =
    // "REIN_PROXY_TOKEN" }` form, which expands the env var at
    // invocation time. This means:
    //   - rotating REIN_PROXY_TOKEN immediately takes effect
    //   - secrets never land in the user's shell rc file
    //   - running `rein init --proxy` before setting the token still
    //     produces a working alias (just authenticate later by
    //     setting the env var).
    include_str!("../../../scripts/codexsubp_provider.toml.tmpl")
        .trim()
        .replace("__PROVIDER_KEY__", provider_key)
        .replace("__PROVIDER_NAME__", provider_name)
        .replace("__PROXY_URL__", proxy_url)
        .replace(
            "__SUPPORTS_WEBSOCKETS__",
            if supports_websockets { "true" } else { "false" },
        )
}

fn codexsubp_provider_override(proxy_url: &str) -> String {
    codexsub_provider_override(
        "rein_sub_proxy",
        "Rein Subscription Proxy",
        proxy_url,
        false,
    )
}

fn codexsubpws_provider_override(proxy_url: &str) -> String {
    codexsub_provider_override(
        "rein_sub_proxy_ws",
        "Rein Subscription Proxy WS",
        proxy_url,
        true,
    )
}

fn proxy_aliases(bind: &str, port: u16) -> Vec<(String, String)> {
    let host = proxy_url_host(bind);
    let proxy_url = format!("http://{host}:{port}");
    vec![
        (
            "rein-proxy".to_string(),
            r#"alias rein-proxy="rein serve --proxy &""#.to_string(),
        ),
        (
            "claudep".to_string(),
            // Use a shell function (not alias) so $REIN_PROXY_TOKEN is expanded
            // at invocation time instead of at rc-sourcing time. Otherwise a
            // token set or rotated after the shell starts would be captured as
            // empty/stale in the alias definition, and the proxy would 401.
            format!(
                r#"claudep() {{ REIN_PROXY_ACTIVE=1 ANTHROPIC_BASE_URL=http://{host}:{port} ANTHROPIC_CUSTOM_HEADERS="x-rein-token: ${{REIN_PROXY_TOKEN:-}}" claude "$@"; }}"#
            ),
        ),
        (
            "codexp".to_string(),
            format!(
                r#"codexp() {{ REIN_PROXY_ACTIVE=1 codex -c 'model_providers.rein_proxy={{ name = "Rein Proxy", base_url = "http://{host}:{port}/v1", env_key = "OPENAI_API_KEY", wire_api = "responses", supports_websockets = false, env_http_headers = {{ "x-rein-token" = "REIN_PROXY_TOKEN" }} }}' -c 'model_provider="rein_proxy"' "$@"; }}"#
            ),
        ),
        // v0.20.1 fix: chatgpt_base_url must be `/backend-api` (NOT
        // `/backend-api/codex`). Codex hard-codes a `/codex/` prefix in front
        // of analytics-events (codex-rs/analytics/src/client.rs) and uses a
        // string-contains switch for `wham/apps` vs `api/codex/apps` in the
        // `codex_apps` MCP endpoint (codex-rs/codex-mcp/src/mcp/mod.rs). With
        // `/backend-api/codex` set as base we would double-prefix to
        // `/backend-api/codex/codex/analytics-events/events` → upstream 404,
        // and `/backend-api/codex/wham/apps` → `codex_apps` MCP initialize
        // failure (HTML error body breaks rmcp streamable-http decode).
        //
        // `PathStyle::from_base_url` detects `/backend-api` via a
        // `contains("/backend-api")` check, so dropping the `/codex` suffix
        // still keeps PathStyle::ChatGptApi, which is what cloud-tasks
        // expects. See investigation in docs/backlog/architecture.md #C3.
        (
            "codexsubp".to_string(),
            // codex R9 P2: ensure REIN_PROXY_TOKEN is set before
            // invoking codex. The provider template's
            // `env_http_headers` reads REIN_PROXY_TOKEN exclusively,
            // but the proxy itself ALSO accepts REIN_HTTP_TOKEN as a
            // fallback (`run_proxy`, `check_proxy_auth`, dashboard
            // metrics). Without this fallback, an operator who set
            // only REIN_HTTP_TOKEN gets 401 from the alias even though
            // every other proxy surface works. The `:=` shell
            // assignment exports the resolved token to the codex
            // child process at invocation time, so token rotation
            // takes effect on the next call (no rc re-source needed).
            format!(
                r#"codexsubp() {{ REIN_PROXY_ACTIVE=1 REIN_PROXY_TOKEN="${{REIN_PROXY_TOKEN:-${{REIN_HTTP_TOKEN:-}}}}" codex -c '{}' -c 'model_provider="rein_sub_proxy"' -c 'chatgpt_base_url="{}/backend-api"' "$@"; }}"#,
                codexsubp_provider_override(&proxy_url),
                proxy_url,
            ),
        ),
        (
            "codexsubpws".to_string(),
            format!(
                r#"codexsubpws() {{ REIN_PROXY_ACTIVE=1 REIN_PROXY_TOKEN="${{REIN_PROXY_TOKEN:-${{REIN_HTTP_TOKEN:-}}}}" codex -c '{}' -c 'model_provider="rein_sub_proxy_ws"' -c 'chatgpt_base_url="{}/backend-api"' "$@"; }}"#,
                codexsubpws_provider_override(&proxy_url),
                proxy_url,
            ),
        ),
    ]
}

/// Configure shell aliases for rein proxy and clean up Codex config.
/// `touch_codex = false` leaves Codex's config alone (Codex was excluded
/// with `--skip` / `--only`).
pub fn proxy_configure(dry_run: bool, touch_codex: bool) -> anyhow::Result<()> {
    let proxy = crate::config::ReinConfig::load()
        .map(|config| config.proxy)
        .unwrap_or_default();
    let port = proxy.port;
    let bind = proxy.bind;
    let home = user_home()
        .ok_or_else(|| anyhow::anyhow!("HOME environment variable is not set"))?
        .to_string_lossy()
        .into_owned();

    println!("\n--- Proxy Configuration ---");

    // Step 1: Configure shell aliases in ~/.zshrc (or ~/.bashrc)
    let shell_rc = if Path::new(&format!("{home}/.zshrc")).exists() {
        format!("{home}/.zshrc")
    } else {
        format!("{home}/.bashrc")
    };
    let rc_path = Path::new(&shell_rc);

    if rc_path.exists() {
        configure_shell_aliases(rc_path, &bind, port, dry_run)?;
    } else {
        println!("  Shell rc not found ({shell_rc}), skipping aliases");
    }

    // Step 2: Clean up Codex config.toml — remove openai_base_url if pointing to rein proxy
    let codex_config = codex_home(Path::new(&home)).join("config.toml");
    let codex_path = codex_config.as_path();
    if touch_codex && codex_path.exists() {
        clean_codex_proxy_config(codex_path, &bind, port, dry_run)?;
    } else if codex_path.exists() {
        println!(
            "  Codex left out with --skip/--only: {} left unchanged",
            codex_path.display()
        );
    }

    println!("\nProxy setup complete. Usage:");
    println!("  1. rein-proxy        # start proxy in background");
    println!("  2. claudep           # Claude Code via proxy");
    println!("  3. codexp            # Codex CLI via proxy");
    println!("  4. codexsubp         # Codex ChatGPT-login via proxy (loopback)");
    println!("  5. codexsubpws       # Codex ChatGPT-login via proxy (experimental WS-first)");
    println!("  (source your shell rc to apply: source {shell_rc})");

    Ok(())
}

/// Add/update/skip proxy aliases in a shell rc file.
fn configure_shell_aliases(
    rc_path: &Path,
    bind: &str,
    port: u16,
    dry_run: bool,
) -> anyhow::Result<()> {
    let content = std::fs::read_to_string(rc_path)?;
    let mut lines: Vec<String> = content.lines().map(|l| l.to_string()).collect();
    let mut modified = false;
    let aliases = proxy_aliases(bind, port);

    for (name, expected_line) in &aliases {
        let alias_prefix = format!("alias {name}=");
        let fn_prefix = format!("{name}()");

        // Find existing alias or function definition line (handles old alias format too).
        // Note: all rein proxy definitions are single-line (alias or function body on one line).
        // Multi-line function bodies are not supported by this updater; users with multi-line
        // definitions should edit their shell rc manually.
        let existing_idx = lines.iter().position(|l| {
            let trimmed = l.trim();
            !trimmed.starts_with('#')
                && (trimmed.starts_with(&alias_prefix) || trimmed.starts_with(&fn_prefix))
        });

        match existing_idx {
            Some(idx) => {
                if lines[idx].trim() == expected_line {
                    println!("  {name}: already configured");
                } else {
                    if dry_run {
                        println!("  [dry-run] Would update {name} alias");
                    } else {
                        lines[idx] = expected_line.to_string();
                        println!("  {name}: updated");
                    }
                    modified = true;
                }
            }
            None => {
                if dry_run {
                    println!("  [dry-run] Would add {name} alias");
                } else {
                    // Add comment header if this is the first alias we're adding
                    let has_header = lines.iter().any(|l| l.contains("rein proxy aliases"));
                    if !has_header {
                        lines.push(String::new());
                        lines.push("# rein proxy aliases".to_string());
                    }
                    lines.push(expected_line.to_string());
                    println!("  {name}: added");
                }
                modified = true;
            }
        }
    }

    if modified && !dry_run {
        // Backup before writing
        let backup = rc_path.with_extension("bak");
        std::fs::copy(rc_path, &backup).ok();
        // Ensure trailing newline
        let mut output = lines.join("\n");
        if !output.ends_with('\n') {
            output.push('\n');
        }
        std::fs::write(rc_path, output)?;
    }

    Ok(())
}

/// Remove openai_base_url from Codex config.toml if it points to rein proxy.
fn clean_codex_proxy_config(
    path: &Path,
    bind: &str,
    port: u16,
    dry_run: bool,
) -> anyhow::Result<()> {
    let content = std::fs::read_to_string(path)?;
    let host_port = format!("{}:{port}", proxy_url_host(bind));
    let loopback_port = format!("127.0.0.1:{port}");
    let localhost_port = format!("localhost:{port}");

    // Check if openai_base_url exists and points to rein proxy
    let has_proxy_url = content.lines().any(|line| {
        let trimmed = line.trim();
        trimmed.starts_with("openai_base_url")
            && (trimmed.contains(&host_port)
                || trimmed.contains(&loopback_port)
                || trimmed.contains(&localhost_port))
    });

    if !has_proxy_url {
        println!("  Codex config: clean (no proxy base_url)");
        return Ok(());
    }

    if dry_run {
        println!("  [dry-run] Would remove openai_base_url from Codex config");
        return Ok(());
    }

    // Remove the line
    let new_content: String = content
        .lines()
        .filter(|line| {
            let trimmed = line.trim();
            !(trimmed.starts_with("openai_base_url")
                && (trimmed.contains(&host_port)
                    || trimmed.contains(&loopback_port)
                    || trimmed.contains(&localhost_port)))
        })
        .collect::<Vec<_>>()
        .join("\n");

    // Backup and write
    let backup = path.with_extension("toml.proxy-bak");
    std::fs::copy(path, &backup).ok();
    let mut output = new_content;
    if !output.ends_with('\n') {
        output.push('\n');
    }
    std::fs::write(path, output)?;
    println!("  Codex config: removed openai_base_url (use codexp alias instead)");

    Ok(())
}

/// Add rein's MCP entry to Codex's `config.toml`. `Ok(true)`: the file was
/// rewritten. `backup`: copy the file to `config.toml.bak` first (off when
/// an earlier step of the same run already saved the original there).
fn configure_toml_client(path: &Path, backup: bool) -> anyhow::Result<bool> {
    let content = std::fs::read_to_string(path)?;
    let mut root: toml::Value = if content.is_empty() {
        toml::Value::Table(toml::map::Map::new())
    } else {
        toml::from_str(&content).map_err(|e| anyhow::anyhow!(toml_syntax_error(&content, &e)))?
    };

    let root_tbl = root
        .as_table_mut()
        .ok_or_else(|| anyhow::anyhow!("config is not a TOML table"))?;

    // Codex 0.129+ uses `[mcp_servers.<name>]` for stdio MCP servers; older
    // Codex used `[mcp.<name>]`. (Same `legacy-clean` pass that renamed
    // `[features].codex_hooks` → `[features].hooks`.) Strategy mirrors
    // `enable_codex_hooks_feature`:
    //
    //   - If `[mcp_servers.rein]` is already present, no-op (Codex 0.129+
    //     setup already done — leave the user's customisations alone).
    //   - Otherwise always write `[mcp_servers.rein]` so Codex 0.129+ picks
    //     up rein as an MCP server.
    //   - On fresh inits where `[mcp.rein]` was not previously present, also
    //     write `[mcp.rein]` for Codex <0.129 compat — `rein init` cannot
    //     detect the operator's Codex version, so a fresh install must work
    //     on both.
    //   - Don't touch an existing `[mcp.rein]` entry: if the user customised
    //     it (e.g. different command path or args), respect their choice.
    let has_new = root_tbl
        .get("mcp_servers")
        .and_then(|t| t.as_table())
        .map(|t| t.contains_key("rein"))
        .unwrap_or(false);
    if has_new {
        return Ok(false);
    }

    // Snapshot any pre-existing `[mcp.rein]` entry so we can clone the
    // user's customisations (custom command path, env, args, cwd, …) into
    // the new `[mcp_servers.rein]` table. Codex 0.129+ ignores `[mcp]`,
    // so without this clone an operator who had customised the legacy
    // entry would silently fall back to rein's defaults after upgrading.
    let legacy_entry = root_tbl
        .get("mcp")
        .and_then(|t| t.as_table())
        .and_then(|t| t.get("rein"))
        .cloned();

    fn rein_entry() -> toml::Value {
        let mut t = toml::map::Map::new();
        t.insert(
            "command".to_string(),
            toml::Value::String("rein".to_string()),
        );
        t.insert(
            "args".to_string(),
            toml::Value::Array(vec![toml::Value::String("serve".to_string())]),
        );
        toml::Value::Table(t)
    }

    let new_entry = legacy_entry.clone().unwrap_or_else(rein_entry);
    let mcp_servers = root_tbl
        .entry("mcp_servers")
        .or_insert_with(|| toml::Value::Table(toml::map::Map::new()));
    let mcp_servers_tbl = mcp_servers
        .as_table_mut()
        .ok_or_else(|| anyhow::anyhow!("[mcp_servers] is not a table"))?;
    mcp_servers_tbl.insert("rein".to_string(), new_entry);

    if legacy_entry.is_none() {
        // Fresh init — also write `[mcp.rein]` (rein defaults) for Codex
        // <0.129 compat. `rein init` cannot detect the operator's Codex
        // version, so a fresh install must work on both.
        let mcp = root_tbl
            .entry("mcp")
            .or_insert_with(|| toml::Value::Table(toml::map::Map::new()));
        let mcp_tbl = mcp
            .as_table_mut()
            .ok_or_else(|| anyhow::anyhow!("[mcp] is not a table"))?;
        mcp_tbl.insert("rein".to_string(), rein_entry());
    }

    // The same change made on the text with `toml_edit`, so the user's
    // comments and key order survive; `root` is the reference result.
    let edited = (|| {
        let mut doc = parse_toml_doc(&content).ok()?;
        let legacy = doc
            .get("mcp")
            .and_then(|m| m.as_table_like())
            .and_then(|t| t.get("rein"))
            .cloned();
        let fresh = legacy.is_none();
        toml_doc_table(&mut doc, "mcp_servers")?
            .insert("rein", legacy.unwrap_or_else(rein_toml_table));
        if fresh {
            toml_doc_table(&mut doc, "mcp")?.insert("rein", rein_toml_table());
        }
        Some(doc.to_string())
    })();
    if backup {
        backup_file(path, "toml.bak")?;
    }
    // Atomic write: a partial write here leaves Codex with a parse-failing
    // config.toml until manual recovery from the `.toml.bak` sibling.
    write_toml_preserving(path, edited, &root)?;
    Ok(true)
}

fn configure_codex_client(path: &Path) -> anyhow::Result<bool> {
    // One backup per run: the second step must not replace the original
    // saved by the first with the already-edited file.
    let entry = configure_toml_client(path, true)?;
    let feature = enable_codex_hooks_feature(path, !entry)?;
    let hooks = configure_codex_hooks_file(path)?;
    Ok(entry || feature || hooks)
}

fn enable_codex_hooks_feature(path: &Path, backup: bool) -> anyhow::Result<bool> {
    let content = std::fs::read_to_string(path)?;
    let mut root: toml::Value = if content.is_empty() {
        toml::Value::Table(toml::map::Map::new())
    } else {
        toml::from_str(&content).map_err(|e| anyhow::anyhow!(toml_syntax_error(&content, &e)))?
    };

    let root_tbl = root
        .as_table_mut()
        .ok_or_else(|| anyhow::anyhow!("config is not a TOML table"))?;
    let features = root_tbl
        .entry("features")
        .or_insert_with(|| toml::Value::Table(toml::map::Map::new()));
    let features_tbl = features
        .as_table_mut()
        .ok_or_else(|| anyhow::anyhow!("[features] is not a table"))?;
    // Codex 0.129+ uses `[features].hooks`. Pre-0.129 used `codex_hooks`.
    // Strategy across the rename window:
    //
    //   - If `hooks = true` is already set, no-op (user is on Codex 0.129+
    //     and already configured).
    //   - Otherwise always set `hooks = true` so Codex 0.129+ picks up hooks.
    //   - On fresh inits where `codex_hooks` was not previously present, also
    //     set `codex_hooks = true` so users still on Codex <0.129 get hooks
    //     enabled — `rein doctor` (which accepts either key) cannot
    //     distinguish the two cases, so a fresh install must work on both.
    //   - Don't touch an existing `codex_hooks` entry: if the user explicitly
    //     set it (true or false), respect their choice.
    if features_tbl.get("hooks").and_then(|v| v.as_bool()) == Some(true) {
        return Ok(false);
    }

    features_tbl.insert("hooks".to_string(), toml::Value::Boolean(true));
    let add_legacy = !features_tbl.contains_key("codex_hooks");
    if add_legacy {
        features_tbl.insert("codex_hooks".to_string(), toml::Value::Boolean(true));
    }
    let edited = (|| {
        let mut doc = parse_toml_doc(&content).ok()?;
        let features = toml_doc_table(&mut doc, "features")?;
        features.insert("hooks", toml_edit::value(true));
        if add_legacy {
            features.insert("codex_hooks", toml_edit::value(true));
        }
        Some(doc.to_string())
    })();
    if backup {
        backup_file(path, "toml.bak")?;
    }
    // Atomic write: this is the second mutation of ~/.codex/config.toml during
    // `configure_codex_client`. A partial write here brick's Codex's parser
    // even though `configure_toml_client` succeeded moments earlier.
    write_toml_preserving(path, edited, &root)?;
    Ok(true)
}

/// Add each of rein's six Codex hook handlers that is missing.
/// Returns whether anything was added.
fn merge_codex_hooks(hooks_obj: &mut serde_json::Map<String, serde_json::Value>) -> bool {
    let mut modified = false;
    modified |= ensure_codex_hook(
        hooks_obj,
        "SessionStart",
        Some("*"),
        "REIN_AGENT_LABEL=codex rein hook session-start",
        5,
        Some("Loading Rein project context"),
    );
    modified |= ensure_codex_hook(
        hooks_obj,
        "PreToolUse",
        Some("*"),
        "REIN_AGENT_LABEL=codex rein hook pre",
        5,
        None,
    );
    modified |= ensure_codex_hook(
        hooks_obj,
        "PermissionRequest",
        Some("*"),
        "REIN_AGENT_LABEL=codex rein hook permission",
        5,
        None,
    );
    modified |= ensure_codex_hook(
        hooks_obj,
        "PostToolUse",
        Some("*"),
        "REIN_AGENT_LABEL=codex rein hook post",
        10,
        Some("Recording tool output in Rein"),
    );
    modified |= ensure_codex_hook(
        hooks_obj,
        "UserPromptSubmit",
        None,
        "REIN_AGENT_LABEL=codex rein hook prompt",
        5,
        None,
    );
    modified |= ensure_codex_hook(
        hooks_obj,
        "Stop",
        None,
        "REIN_AGENT_LABEL=codex rein hook stop",
        30,
        Some("Summarizing Codex session in Rein"),
    );
    modified
}

/// Whether Codex still lacks part of rein's hook setup: the feature flag
/// in `config.toml` or any of the six handlers in `hooks.json`.
fn codex_hooks_incomplete(config_path: &Path) -> bool {
    let feature_on = std::fs::read_to_string(config_path)
        .ok()
        .and_then(|raw| toml::from_str::<toml::Value>(&raw).ok())
        .and_then(|root| root.get("features")?.get("hooks")?.as_bool())
        .unwrap_or(false);
    if !feature_on {
        return true;
    }
    let Some(dir) = config_path.parent() else {
        return true;
    };
    let Some(mut root) = std::fs::read_to_string(dir.join("hooks.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
    else {
        return true;
    };
    match root.get_mut("hooks").and_then(|h| h.as_object_mut()) {
        Some(hooks) => merge_codex_hooks(hooks),
        None => true,
    }
}

fn configure_codex_hooks_file(config_path: &Path) -> anyhow::Result<bool> {
    let Some(config_dir) = config_path.parent() else {
        anyhow::bail!("Codex config path has no parent directory");
    };
    let hooks_path = config_dir.join("hooks.json");
    let existing = match std::fs::read_to_string(&hooks_path) {
        Ok(c) => Some(c),
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    // A missing or empty hooks file starts from `{}`.
    let mut root = match existing.as_deref().filter(|c| !c.trim().is_empty()) {
        Some(content) => serde_json::from_str::<serde_json::Value>(content)
            .map_err(|e| anyhow::anyhow!("{}: {}", hooks_path.display(), json_syntax_error(&e)))?,
        None => serde_json::json!({}),
    };

    let root_obj = root
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("Codex hooks file is not a JSON object"))?;
    let hooks = root_obj
        .entry("hooks")
        .or_insert_with(|| serde_json::json!({}));
    let hooks_obj = hooks
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("Codex hooks section is not a JSON object"))?;

    let modified = merge_codex_hooks(hooks_obj);

    if modified {
        if existing.is_some() {
            backup_file(&hooks_path, "json.bak")?;
        }
        let formatted = serde_json::to_string_pretty(&root)?;
        // Atomic write: a partial hooks.json silently disables every Codex
        // hook (Codex 0.129+ refuses to parse the file rather than running
        // a subset), not just the one being added.
        atomic_write_string(&hooks_path, &format!("{formatted}\n"))?;
    }
    Ok(modified)
}

fn ensure_codex_hook(
    hooks_obj: &mut serde_json::Map<String, serde_json::Value>,
    event: &str,
    matcher: Option<&str>,
    command: &str,
    timeout: u64,
    status_message: Option<&str>,
) -> bool {
    if event_has_command(hooks_obj.get(event), command) {
        return false;
    }

    let mut handler = serde_json::json!({
        "type": "command",
        "command": command,
        "timeout": timeout
    });
    if let Some(message) = status_message {
        handler["statusMessage"] = serde_json::Value::String(message.to_string());
    }

    let mut group = serde_json::json!({
        "hooks": [handler]
    });
    if let Some(matcher) = matcher {
        group["matcher"] = serde_json::Value::String(matcher.to_string());
    }

    let entry = hooks_obj
        .entry(event.to_string())
        .or_insert_with(|| serde_json::json!([]));
    if let Some(groups) = entry.as_array_mut() {
        groups.push(group);
    } else {
        *entry = serde_json::json!([group]);
    }
    true
}

fn event_has_command(event_hooks: Option<&serde_json::Value>, command: &str) -> bool {
    event_hooks
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
        .filter_map(|group| group.get("hooks").and_then(|v| v.as_array()))
        .flatten()
        .any(|handler| handler.get("command").and_then(|v| v.as_str()) == Some(command))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proxy_aliases_include_subscription_login_path() {
        let aliases = proxy_aliases("127.0.0.1", 8690);
        let codexsubp = aliases
            .iter()
            .find(|(name, _)| name == "codexsubp")
            .map(|(_, line)| line)
            .expect("codexsubp alias should exist");

        assert!(codexsubp.contains(r#"model_provider="rein_sub_proxy""#));
        assert!(codexsubp.contains(r#"requires_openai_auth = true"#));
        assert!(codexsubp.contains(r#"supports_websockets = false"#));
        // v0.20.1: MUST be /backend-api (not /backend-api/codex) — see
        // template comment in proxy_aliases for the Codex source-level
        // analysis. Asserting the absence of `/backend-api/codex` here so
        // any regression (re-introducing the suffix) fails loudly.
        assert!(codexsubp.contains(r#"chatgpt_base_url="http://127.0.0.1:8690/backend-api""#));
        assert!(
            !codexsubp.contains("/backend-api/codex"),
            "chatgpt_base_url must NOT include /codex suffix (causes double-prefix 404 on \
             analytics and codex_apps MCP init failure)"
        );

        let codexsubpws = aliases
            .iter()
            .find(|(name, _)| name == "codexsubpws")
            .map(|(_, line)| line)
            .expect("codexsubpws alias should exist");
        assert!(codexsubpws.contains(r#"model_provider="rein_sub_proxy_ws""#));
        assert!(codexsubpws.contains(r#"requires_openai_auth = true"#));
        assert!(codexsubpws.contains(r#"supports_websockets = true"#));
        assert!(codexsubpws.contains(r#"chatgpt_base_url="http://127.0.0.1:8690/backend-api""#));
        assert!(
            !codexsubpws.contains("/backend-api/codex"),
            "chatgpt_base_url must NOT include /codex suffix (causes double-prefix 404 on \
             analytics and codex_apps MCP init failure)"
        );
    }

    #[test]
    fn codexsubp_provider_override_replaces_proxy_url() {
        let override_str = codexsubp_provider_override("http://127.0.0.1:8788");
        assert!(override_str.contains(r#"name = "Rein Subscription Proxy""#));
        assert!(override_str.contains(r#"rein_sub_proxy"#));
        assert!(override_str.contains(r#"base_url = "http://127.0.0.1:8788""#));
        assert!(override_str.contains(r#"requires_openai_auth = true"#));
        assert!(override_str.contains(r#"supports_websockets = false"#));
    }

    #[test]
    fn codexsubpws_provider_override_enables_websockets() {
        let override_str = codexsubpws_provider_override("http://127.0.0.1:8788");
        assert!(override_str.contains(r#"name = "Rein Subscription Proxy WS""#));
        assert!(override_str.contains(r#"rein_sub_proxy_ws"#));
        assert!(override_str.contains(r#"base_url = "http://127.0.0.1:8788""#));
        assert!(override_str.contains(r#"requires_openai_auth = true"#));
        assert!(override_str.contains(r#"supports_websockets = true"#));
    }

    #[test]
    fn smoke_script_uses_shared_codexsubp_template() {
        let script = include_str!("../../../scripts/smoke_codexsubp.sh");
        assert!(script.contains("codexsubp_provider.toml.tmpl"));
        assert!(script.contains("PROVIDER_OVERRIDE"));
    }

    #[test]
    fn websocket_smoke_script_uses_shared_codexsubp_template() {
        let script = include_str!("../../../scripts/smoke_codexsubp_ws.sh");
        assert!(script.contains("codexsubp_provider.toml.tmpl"));
        assert!(script.contains("PROVIDER_OVERRIDE"));
        assert!(script.contains("REIN_SUB_PROXY_WS"));
    }

    #[test]
    fn integrations_doc_documents_codexsubp_contract() {
        let readme = include_str!("../../../docs/manual/integrations.md");
        assert!(readme.contains("scripts/codexsubp_provider.toml.tmpl"));
        assert!(readme.contains("requires_openai_auth = true"));
        assert!(readme.contains("supports_websockets = false"));
        assert!(readme.contains("codexsubpws"));
        assert!(readme.contains("artifact-mirror-only"));
    }

    #[test]
    fn support_matrix_doc_mentions_current_proxy_contract() {
        let doc =
            include_str!("../../../docs/reference/codex-subscription-proxy-support-matrix.md");
        assert!(doc.contains("ArtifactMirrorOnly"));
        assert!(doc.contains("responses_scope_support_matrix"));
        assert!(doc.contains("route_resolution_support_matrix"));
        assert!(doc.contains("proxy_returns_426_when_codex_websocket_upstream_is_unavailable"));
        assert!(doc.contains("codexsubp"));
    }

    #[test]
    fn generic_toml_configuration_only_installs_mcp() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        std::fs::write(&config_path, "").unwrap();

        configure_toml_client(&config_path, true).unwrap();

        let config = std::fs::read_to_string(&config_path).unwrap();
        // Fresh init writes BOTH `[mcp_servers.rein]` (Codex 0.129+) and
        // `[mcp.rein]` (Codex <0.129) since `configure_toml_client` cannot
        // detect the operator's Codex version.
        assert!(
            config.contains("[mcp_servers.rein]"),
            "missing new mcp_servers entry: {config}"
        );
        assert!(
            config.contains("[mcp.rein]"),
            "missing legacy mcp entry: {config}"
        );
        // No hooks feature flag for the generic (non-Codex) path.
        assert!(!config.contains("codex_hooks"));
        assert!(!config.contains("hooks = true"));
        assert!(!dir.path().join("hooks.json").exists());
    }

    #[test]
    fn codex_init_writes_new_mcp_servers_and_preserves_legacy_mcp() {
        // Regression for the codex 0.129 [mcp.<name>] → [mcp_servers.<name>]
        // rename. When a user already has `[mcp.rein]` from an older codex
        // setup, `rein init` should add `[mcp_servers.rein]` (so codex 0.129+
        // actually discovers rein) without removing the legacy entry.
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        std::fs::write(
            &config_path,
            "[mcp.rein]\ncommand = \"rein\"\nargs = [\"serve\"]\n",
        )
        .unwrap();

        configure_codex_client(&config_path).unwrap();

        let config = std::fs::read_to_string(&config_path).unwrap();
        assert!(
            config.contains("[mcp_servers.rein]"),
            "new mcp_servers entry missing: {config}"
        );
        assert!(
            config.contains("[mcp.rein]"),
            "legacy mcp entry was removed: {config}"
        );
    }

    #[test]
    fn codex_init_skips_when_mcp_servers_rein_already_present() {
        // If `[mcp_servers.rein]` is already there (Codex 0.129+ user is
        // already configured), init must not duplicate the entry and must
        // not retroactively add `[mcp.rein]`.
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        std::fs::write(
            &config_path,
            "[mcp_servers.rein]\ncommand = \"rein\"\nargs = [\"serve\"]\n",
        )
        .unwrap();

        configure_codex_client(&config_path).unwrap();

        let config = std::fs::read_to_string(&config_path).unwrap();
        assert_eq!(
            config.matches("[mcp_servers.rein]").count(),
            1,
            "mcp_servers.rein duplicated: {config}"
        );
        assert!(
            !config.contains("[mcp.rein]"),
            "legacy mcp.rein retroactively added: {config}"
        );
    }

    #[test]
    fn codex_init_clones_user_customised_legacy_mcp_into_mcp_servers() {
        // If a user has customised the legacy `[mcp.rein]` entry (e.g. with
        // a non-default command path or extra args/env), `rein init` must
        // CLONE those customisations into the new `[mcp_servers.rein]`
        // entry, not silently fall back to rein's defaults. Codex 0.129+
        // ignores `[mcp]`, so a default `[mcp_servers.rein]` would replace
        // the user's working setup.
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        std::fs::write(
            &config_path,
            "[mcp.rein]\ncommand = \"/opt/custom/rein\"\nargs = [\"serve\", \"--quiet\"]\ncwd = \"/opt/custom\"\n\n[mcp.rein.env]\nREIN_DB = \"/opt/custom/memories.db\"\nREIN_AGENT_LABEL = \"codex\"\n",
        )
        .unwrap();

        configure_codex_client(&config_path).unwrap();

        let config = std::fs::read_to_string(&config_path).unwrap();
        let parsed: toml::Value = toml::from_str(&config).unwrap();

        // Legacy `[mcp.rein]` preserved verbatim.
        assert_eq!(
            parsed["mcp"]["rein"]["command"].as_str(),
            Some("/opt/custom/rein"),
            "legacy command was overwritten: {config}"
        );

        // New `[mcp_servers.rein]` cloned the user's customisations.
        assert_eq!(
            parsed["mcp_servers"]["rein"]["command"].as_str(),
            Some("/opt/custom/rein"),
            "new entry did not clone user's command: {config}"
        );
        let new_args: Vec<&str> = parsed["mcp_servers"]["rein"]["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(
            new_args,
            vec!["serve", "--quiet"],
            "new entry did not clone user's args: {config}"
        );
        assert_eq!(
            parsed["mcp_servers"]["rein"]["cwd"].as_str(),
            Some("/opt/custom"),
            "new entry did not clone user's cwd: {config}"
        );
        assert_eq!(
            parsed["mcp_servers"]["rein"]["env"]["REIN_DB"].as_str(),
            Some("/opt/custom/memories.db"),
            "new entry did not clone user's REIN_DB env: {config}"
        );
        assert_eq!(
            parsed["mcp_servers"]["rein"]["env"]["REIN_AGENT_LABEL"].as_str(),
            Some("codex"),
            "new entry did not clone user's env table: {config}"
        );
    }

    #[test]
    fn codex_configuration_installs_rein_hooks() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        std::fs::write(&config_path, "").unwrap();

        configure_codex_client(&config_path).unwrap();

        let config = std::fs::read_to_string(&config_path).unwrap();
        // Fresh init must enable hooks on BOTH Codex 0.129+ (`hooks`) and
        // pre-0.129 (`codex_hooks`) since `rein doctor` accepts either key
        // and would otherwise falsely report healthy on old Codex.
        assert!(config.contains("hooks = true"), "config: {config}");
        assert!(config.contains("codex_hooks = true"), "config: {config}");

        let hooks_path = dir.path().join("hooks.json");
        let hooks = std::fs::read_to_string(&hooks_path).unwrap();
        let root: serde_json::Value = serde_json::from_str(&hooks).unwrap();

        let expected = [
            (
                "SessionStart",
                "REIN_AGENT_LABEL=codex rein hook session-start",
            ),
            ("PreToolUse", "REIN_AGENT_LABEL=codex rein hook pre"),
            (
                "PermissionRequest",
                "REIN_AGENT_LABEL=codex rein hook permission",
            ),
            ("PostToolUse", "REIN_AGENT_LABEL=codex rein hook post"),
            (
                "UserPromptSubmit",
                "REIN_AGENT_LABEL=codex rein hook prompt",
            ),
            ("Stop", "REIN_AGENT_LABEL=codex rein hook stop"),
        ];
        for (event, command) in expected {
            assert_eq!(root["hooks"][event][0]["hooks"][0]["command"], command);
        }
    }

    #[test]
    fn codex_init_writes_new_hooks_key_and_preserves_legacy_codex_hooks() {
        // Regression for the codex 0.129 [features].codex_hooks → hooks rename.
        // When a user already has `codex_hooks = true` from an older codex
        // setup, `rein init` should add the new `hooks = true` (so codex 0.129+
        // actually picks up hooks) without removing the legacy key (in case
        // they downgrade or share the config across machines).
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        std::fs::write(&config_path, "[features]\ncodex_hooks = true\n").unwrap();

        configure_codex_client(&config_path).unwrap();

        let config = std::fs::read_to_string(&config_path).unwrap();
        assert!(
            config.contains("hooks = true"),
            "new hooks key missing: {config}"
        );
        assert!(
            config.contains("codex_hooks = true"),
            "legacy codex_hooks key was removed: {config}"
        );
    }

    #[test]
    fn codex_init_is_idempotent_under_new_hooks_key() {
        // If `hooks = true` is already present, init should be a no-op for the
        // feature flag — including not adding the legacy `codex_hooks` key.
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        std::fs::write(&config_path, "[features]\nhooks = true\n").unwrap();

        configure_codex_client(&config_path).unwrap();

        let config = std::fs::read_to_string(&config_path).unwrap();
        // Exactly one occurrence — we did not duplicate the line.
        assert_eq!(
            config.matches("hooks = true").count(),
            1,
            "hooks flag was duplicated: {config}"
        );
        assert!(!config.contains("codex_hooks"));
    }

    #[test]
    fn codex_init_respects_explicitly_disabled_legacy_key() {
        // If the user has explicitly set `codex_hooks = false`, init must
        // still write `hooks = true` (Codex 0.129+) without flipping the
        // explicit opt-out to true.
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        std::fs::write(&config_path, "[features]\ncodex_hooks = false\n").unwrap();

        configure_codex_client(&config_path).unwrap();

        let config = std::fs::read_to_string(&config_path).unwrap();
        assert!(config.contains("hooks = true"), "config: {config}");
        // Explicit user opt-out preserved.
        assert!(
            config.contains("codex_hooks = false"),
            "explicit codex_hooks=false was overwritten: {config}"
        );
        assert!(
            !config.contains("codex_hooks = true"),
            "explicit codex_hooks=false was overwritten: {config}"
        );
    }

    // -------------------------------------------------------------------
    // Atomic-write helper tests (F5 fix — non-atomic ~/.claude.json write)
    // -------------------------------------------------------------------

    #[test]
    fn atomic_write_string_replaces_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("config.json");
        std::fs::write(&target, "original\n").unwrap();

        atomic_write_string(&target, "replaced\n").unwrap();

        let final_content = std::fs::read_to_string(&target).unwrap();
        assert_eq!(final_content, "replaced\n");

        // No orphan tmp file should remain after a successful run.
        assert!(
            !target.with_extension("tmp").exists(),
            "tmp sibling leaked after successful atomic_write_string"
        );
    }

    #[test]
    fn atomic_write_string_creates_new_file() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("fresh.json");
        assert!(!target.exists());

        atomic_write_string(&target, "hello\n").unwrap();

        let final_content = std::fs::read_to_string(&target).unwrap();
        assert_eq!(final_content, "hello\n");
        assert!(!target.with_extension("tmp").exists());
    }

    #[test]
    fn atomic_write_string_pre_rename_state_does_not_clobber_original() {
        // Property under test: between write_to_tmp and rename, the target
        // file is untouched. If a `kill -9` / power-cut / disk-full interrupts
        // the run AFTER the tmp file is written but BEFORE the rename, the
        // user's original file must still be intact.
        //
        // We don't need a `#[cfg(test)]` rename-injection hook to check this
        // — the property is observable without one: writing a tmp file
        // manually (without calling atomic_write_string at all) simulates
        // exactly the post-write-pre-rename state.
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("config.json");
        std::fs::write(&target, "ORIGINAL_USER_DATA\n").unwrap();

        // Simulate the "process died after writing tmp, before rename" state.
        let tmp = target.with_extension("tmp");
        std::fs::write(&tmp, "INCOMPLETE_NEW_DATA").unwrap();

        // The target file should be entirely unchanged.
        let content = std::fs::read_to_string(&target).unwrap();
        assert_eq!(
            content, "ORIGINAL_USER_DATA\n",
            "target file was clobbered by the tmp-write stage"
        );

        // The legacy `target.tmp` orphan exists at this point. After
        // v0.30.3 codex R14 P2-#3, atomic_write_string uses a per-PID
        // unique tmp name (`<file>.tmp.<pid>.<nanos>`), so the next
        // write goes to a DIFFERENT path and leaves this legacy orphan
        // alone — that's the correct trade-off (concurrent-process
        // safety over orphan cleanup). What we DO assert: the target
        // ends up with the new content, AND no `target.tmp.*` sibling
        // leaks from the current write (the rename was successful).
        atomic_write_string(&target, "NEW_FULL_DATA\n").unwrap();
        let recovered = std::fs::read_to_string(&target).unwrap();
        assert_eq!(recovered, "NEW_FULL_DATA\n");
        // The legacy `target.tmp` may remain on disk (orphan from this
        // simulated crash); cleanup is doctor's responsibility.
        // What must NOT leak: a `<target>.tmp.<pid>.<nanos>` from THIS
        // call — that would mean the rename failed.
        if let Some(parent) = target.parent() {
            let base = target.file_name().unwrap().to_string_lossy().into_owned();
            let unique_prefix = format!("{base}.tmp.");
            for entry in std::fs::read_dir(parent).unwrap().filter_map(|e| e.ok()) {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if name_str.starts_with(&unique_prefix) {
                    panic!(
                        "unique tmp sibling leaked on successful write: {}",
                        entry.path().display()
                    );
                }
            }
        }
    }

    /// Audit U19-02: VS Code reads `servers.<name>` with a transport
    /// `type`; a `mcpServers` entry in its user `mcp.json` registers nothing.
    #[test]
    fn vscode_init_writes_servers_entry_with_stdio_type() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("mcp.json");
        std::fs::write(
            &target,
            r#"{"servers": {"other": {"type": "stdio", "command": "other"}}, "inputs": []}"#,
        )
        .unwrap();

        configure_vscode_client(&target).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&target).unwrap()).unwrap();
        assert_eq!(
            parsed["servers"]["rein"],
            serde_json::json!({"type": "stdio", "command": "rein", "args": ["serve"]})
        );
        assert_eq!(parsed["servers"]["other"]["command"], "other");
        assert_eq!(parsed["inputs"], serde_json::json!([]));
        assert!(parsed.get("mcpServers").is_none());

        configure_vscode_client(&target).unwrap();
        let again: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&target).unwrap()).unwrap();
        assert_eq!(again, parsed, "second run is a no-op");
    }

    #[test]
    fn antigravity_init_creates_missing_shared_mcp_config() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join(".gemini/config/mcp_config.json");

        configure_antigravity_client(&target, dir.path().to_str().unwrap()).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&target).unwrap()).unwrap();
        assert_eq!(
            parsed["mcpServers"]["rein"],
            serde_json::json!({"command": "rein", "args": ["serve"]})
        );

        configure_antigravity_client(&target, dir.path().to_str().unwrap()).unwrap();
        let again: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&target).unwrap()).unwrap();
        assert_eq!(again, parsed, "second run is a no-op");
    }

    #[test]
    fn publish_new_file_never_replaces_a_file_created_meanwhile() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("mcp_config.json");
        assert!(publish_new_file(&target, "{\"a\":1}").unwrap());
        assert!(!publish_new_file(&target, "{\"b\":2}").unwrap());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "{\"a\":1}");
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains("rein-new"))
            .collect();
        assert!(leftovers.is_empty(), "temp file cleaned up");
    }

    #[test]
    fn json_entry_merges_into_file_created_after_absent_read() {
        // Simulates the race: the first pass saw no file, then the client
        // created one before our publish. The retry must merge, not clobber.
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("mcp_config.json");
        std::fs::write(&target, r#"{"mcpServers": {"other": {"command": "x"}}}"#).unwrap();
        let entry = serde_json::json!({"command": "rein", "args": ["serve"]});
        assert!(!publish_new_file(&target, "{}").unwrap());
        configure_json_server_entry(&target, "mcpServers", entry).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&target).unwrap()).unwrap();
        assert_eq!(parsed["mcpServers"]["other"]["command"], "x");
        assert_eq!(parsed["mcpServers"]["rein"]["command"], "rein");
    }

    #[cfg(unix)]
    #[test]
    fn antigravity_new_shared_file_is_private() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let shared = dir.path().join(".gemini/config/mcp_config.json");
        configure_antigravity_client(&shared, dir.path().to_str().unwrap()).unwrap();
        let mode = std::fs::metadata(&shared).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[test]
    fn other_json_clients_still_refuse_empty_config() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("mcp.json");
        std::fs::write(&target, "").unwrap();
        assert!(configure_json_client(&target).is_err());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "");
    }

    #[test]
    fn antigravity_init_keeps_other_servers_and_fills_empty_file() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().to_str().unwrap();
        let target = dir.path().join("mcp_config.json");
        std::fs::write(
            &target,
            r#"{"mcpServers": {"fs": {"command": "npx", "disabled": false}}}"#,
        )
        .unwrap();
        configure_antigravity_client(&target, home).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&target).unwrap()).unwrap();
        assert_eq!(parsed["mcpServers"]["fs"]["command"], "npx");
        assert_eq!(
            parsed["mcpServers"]["rein"]["args"],
            serde_json::json!(["serve"])
        );

        // The 0-byte file Antigravity's settings migration leaves behind.
        std::fs::write(&target, "  \n").unwrap();
        configure_antigravity_client(&target, home).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&target).unwrap()).unwrap();
        assert_eq!(parsed["mcpServers"]["rein"]["command"], "rein");
        let leftovers = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".rein-"))
            .count();
        assert_eq!(leftovers, 0, "no aside or temp files left");
    }

    #[test]
    fn antigravity_legacy_config_is_reported_never_written() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().to_str().unwrap();
        let legacy_dir = dir.path().join(".gemini/antigravity");
        std::fs::create_dir_all(&legacy_dir).unwrap();
        let legacy = legacy_dir.join("mcp_config.json");

        std::fs::write(&legacy, "").unwrap();
        assert!(antigravity_legacy_note(home).is_none(), "empty placeholder");

        let body = r#"{"mcpServers": {"fs": {"command": "npx"}}}"#;
        std::fs::write(&legacy, body).unwrap();
        assert!(antigravity_legacy_note(home)
            .unwrap()
            .contains("no rein entry"));
        let shared = dir.path().join(".gemini/config/mcp_config.json");
        configure_antigravity_client(&shared, home).unwrap();
        assert_eq!(std::fs::read_to_string(&legacy).unwrap(), body);

        std::fs::write(&legacy, r#"{"mcpServers": {"rein": {"command": "rein"}}}"#).unwrap();
        assert!(antigravity_legacy_note(home).is_none());
    }

    fn fake_client(dir: &Path, id: &'static str, creatable: bool) -> McpClient {
        McpClient {
            id,
            name: id,
            path: dir.join(id).join("mcp.json"),
            shape: ClientShape::McpServersJson,
            gui_app: true,
            creatable,
            install_dirs: vec![dir.join(id)],
            binaries: &[],
            mac_apps: &[],
        }
    }

    fn test_env(on_path: &dyn Fn(&str) -> bool) -> DetectEnv<'_> {
        DetectEnv {
            on_path,
            mac_app_dirs: vec![],
            gui_command: "/opt/bin/rein".to_string(),
            no_hooks: false,
        }
    }

    #[test]
    fn detect_clients_classifies_every_state() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        let absent = fake_client(d, "absent", true);
        let fresh = fake_client(d, "fresh", true); // installed, MCP-only file missing
        std::fs::create_dir_all(d.join("fresh")).unwrap();
        let mut stateful = fake_client(d, "stateful", false); // installed, app-state file missing
        stateful.binaries = &["stateful-bin"];
        let ready = fake_client(d, "ready", false);
        std::fs::create_dir_all(d.join("ready")).unwrap();
        std::fs::write(&ready.path, r#"{"mcpServers":{"fs":{"command":"npx"}}}"#).unwrap();
        let done = fake_client(d, "done", false);
        std::fs::create_dir_all(d.join("done")).unwrap();
        std::fs::write(&done.path, r#"{"mcpServers":{"rein":{"command":"rein"}}}"#).unwrap();
        let bad = fake_client(d, "bad", false);
        std::fs::create_dir_all(d.join("bad")).unwrap();
        std::fs::write(&bad.path, "{oops").unwrap();

        let on_path = |b: &str| b == "stateful-bin";
        let st = detect_clients(
            &[absent, fresh, stateful, ready, done, bad],
            &test_env(&on_path),
        );
        let states: Vec<_> = st.iter().map(|s| (s.id, s.state)).collect();
        assert_eq!(
            states,
            vec![
                ("absent", ClientState::NotInstalled),
                ("fresh", ClientState::WillCreate),
                ("stateful", ClientState::NeedsFirstRun),
                ("ready", ClientState::Ready),
                ("done", ClientState::Configured),
                ("bad", ClientState::Unreadable),
            ]
        );
        assert!(st[2].detected_by.iter().any(|s| s.contains("stateful-bin")));
        assert_eq!(
            st[1].command, "/opt/bin/rein",
            "desktop app gets absolute command"
        );
        assert_eq!(st[4].configured_command.as_deref(), Some("rein"));
    }

    fn grok_state(cursor_json: &str, grok_toml: &str) -> ClientState {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        let mut cursor = fake_client(d, "cursor", true);
        std::fs::create_dir_all(d.join("cursor")).unwrap();
        std::fs::write(&cursor.path, cursor_json).unwrap();
        cursor.id = "cursor";
        let grok = McpClient {
            id: "grok",
            name: "Grok",
            path: d.join("grok/config.toml"),
            shape: ClientShape::GrokToml,
            gui_app: false,
            creatable: false,
            install_dirs: vec![d.join("grok")],
            binaries: &[],
            mac_apps: &[],
        };
        std::fs::create_dir_all(d.join("grok")).unwrap();
        std::fs::write(&grok.path, grok_toml).unwrap();
        detect_clients(&[cursor, grok], &test_env(&|_| false))[1].state
    }

    #[test]
    fn grok_is_covered_only_when_cursor_supplies_rein() {
        let with_rein = r#"{"mcpServers":{"rein":{"command":"rein","args":["serve"]}}}"#;
        assert_eq!(
            grok_state(with_rein, "model = \"x\"\n"),
            ClientState::CoveredByCursor
        );
        // Cursor config without rein: Grok still needs its own entry.
        assert_eq!(
            grok_state(r#"{"mcpServers":{}}"#, "model = \"x\"\n"),
            ClientState::Ready
        );
        // Cursor import turned off in Grok.
        assert_eq!(
            grok_state(with_rein, "[compat.cursor]\nmcps = false\n"),
            ClientState::Ready
        );
    }

    #[test]
    fn grok_is_deselected_when_cursor_will_supply_rein() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        let mut cursor = fake_client(d, "cursor", true);
        std::fs::create_dir_all(d.join("cursor")).unwrap();
        cursor.id = "cursor";
        let grok = McpClient {
            id: "grok",
            name: "Grok",
            path: d.join("grok/config.toml"),
            shape: ClientShape::GrokToml,
            gui_app: false,
            creatable: false,
            install_dirs: vec![d.join("grok")],
            binaries: &[],
            mac_apps: &[],
        };
        std::fs::create_dir_all(d.join("grok")).unwrap();
        std::fs::write(&grok.path, "").unwrap();
        let mut st = detect_clients(&[cursor, grok], &test_env(&|_| false));
        assert_eq!(st[0].state, ClientState::WillCreate);
        assert!(st[1].covered_after_cursor);
        plan_selection(&mut st, &InitOptions::default()).unwrap();
        assert!(st[0].selected && !st[1].selected);
        // Cursor skipped: Grok needs its own entry again.
        plan_selection(
            &mut st,
            &InitOptions {
                skip: Some("cursor".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!st[0].selected && st[1].selected);
    }

    #[test]
    fn grok_inline_mcp_servers_table_is_extended() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "mcp_servers = { other = { command = \"x\" } }\n").unwrap();
        configure_grok_client(&path).unwrap();
        let root: toml::Value = toml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(root["mcp_servers"]["other"]["command"].as_str(), Some("x"));
        assert_eq!(
            root["mcp_servers"]["rein"]["command"].as_str(),
            Some("rein")
        );
    }

    #[test]
    fn entry_command_shape_is_checked_per_client() {
        let dir = tempfile::tempdir().unwrap();
        let mut oc = fake_client(dir.path(), "opencode", false);
        oc.shape = ClientShape::OpenCodeJson;
        std::fs::create_dir_all(oc.path.parent().unwrap()).unwrap();
        std::fs::write(
            &oc.path,
            r#"{"mcp":{"rein":{"type":"local","command":"rein"}}}"#,
        )
        .unwrap();
        assert!(rein_entry_command(&oc).is_err());
        std::fs::write(&oc.path, r#"{"mcp":{"rein":{"command":["rein","serve"]}}}"#).unwrap();
        assert_eq!(rein_entry_command(&oc), Ok(Some("rein".into())));
        let vs = fake_client(dir.path(), "vscode", true);
        std::fs::create_dir_all(vs.path.parent().unwrap()).unwrap();
        std::fs::write(
            &vs.path,
            r#"{"mcpServers":{"rein":{"command":["rein","serve"]}}}"#,
        )
        .unwrap();
        assert!(rein_entry_command(&vs).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn symlink_to_empty_config_is_not_planned_for_creation() {
        let dir = tempfile::tempdir().unwrap();
        let c = fake_client(dir.path(), "cursor", true);
        std::fs::create_dir_all(c.path.parent().unwrap()).unwrap();
        let target = dir.path().join("real.json");
        std::fs::write(&target, "").unwrap();
        std::os::unix::fs::symlink(&target, &c.path).unwrap();
        let st = detect_clients(&[c], &test_env(&|_| false));
        assert_eq!(st[0].state, ClientState::Unreadable);
    }

    #[test]
    fn legacy_codex_entry_is_shown_in_the_plan() {
        let dir = tempfile::tempdir().unwrap();
        let mut codex = fake_client(dir.path(), "codex", false);
        codex.shape = ClientShape::CodexToml;
        codex.gui_app = false;
        codex.path = dir.path().join("config.toml");
        std::fs::write(&codex.path, "[mcp.rein]\ncommand = \"/opt/rein\"\n").unwrap();
        let st = detect_clients(&[codex], &test_env(&|_| false));
        assert_eq!(st[0].state, ClientState::Ready);
        assert_eq!(st[0].command, "/opt/rein (copied from [mcp.rein])");
    }

    #[test]
    fn empty_file_replacement_keeps_the_old_inode_as_backup() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mcp_config.json");
        std::fs::write(&path, "").unwrap();
        assert!(replace_empty_file(&path, "{}").unwrap());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{}");
        assert!(path.with_extension("json.bak").exists());
    }

    #[test]
    fn only_accepts_grok_already_covered_by_cursor() {
        let mut st = vec![
            status("cursor", ClientState::Configured),
            status("grok", ClientState::CoveredByCursor),
        ];
        plan_selection(
            &mut st,
            &InitOptions {
                only: Some("cursor,grok".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(st[0].selected && st[1].selected);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_to_empty_toml_is_ready() {
        let dir = tempfile::tempdir().unwrap();
        let mut codex = fake_client(dir.path(), "codex", false);
        codex.shape = ClientShape::CodexToml;
        codex.path = dir.path().join("config.toml");
        let target = dir.path().join("real.toml");
        std::fs::write(&target, "").unwrap();
        std::os::unix::fs::symlink(&target, &codex.path).unwrap();
        let st = detect_clients(&[codex], &test_env(&|_| false));
        assert_eq!(st[0].state, ClientState::Ready);
    }

    #[test]
    fn client_resolved_commands_are_recognized() {
        let dir = tempfile::tempdir().unwrap();
        let mut vs = fake_client(dir.path(), "vscode", true);
        vs.shape = ClientShape::VsCodeJson;
        std::fs::create_dir_all(vs.path.parent().unwrap()).unwrap();
        std::fs::write(
            &vs.path,
            r#"{"servers":{"rein":{"command":"rein","env":{"PATH":"/x"}}}}"#,
        )
        .unwrap();
        assert!(rein_entry_command_is_client_resolved(&vs, "rein"));
        assert!(rein_entry_command_is_client_resolved(
            &vs,
            "${userHome}/.cargo/bin/rein"
        ));
        std::fs::write(&vs.path, r#"{"servers":{"rein":{"command":"rein"}}}"#).unwrap();
        assert!(!rein_entry_command_is_client_resolved(&vs, "rein"));
    }

    #[test]
    fn skipped_clients_are_not_offered_interactively() {
        let statuses = vec![
            status("cursor", ClientState::Ready),
            status("codex", ClientState::Ready),
            status("gemini", ClientState::NotInstalled),
        ];
        let opts = InitOptions {
            skip: Some("codex".into()),
            ..Default::default()
        };
        assert_eq!(interactive_choices(&statuses, &opts).unwrap(), vec![0]);
    }

    #[test]
    fn empty_toml_config_is_ready_not_unreadable() {
        let dir = tempfile::tempdir().unwrap();
        let mut codex = fake_client(dir.path(), "codex", false);
        codex.shape = ClientShape::CodexToml;
        codex.path = dir.path().join("codex/config.toml");
        std::fs::create_dir_all(dir.path().join("codex")).unwrap();
        std::fs::write(&codex.path, "").unwrap();
        let st = detect_clients(&[codex], &test_env(&|_| false));
        assert_eq!(st[0].state, ClientState::Ready);
    }

    #[test]
    fn url_entries_are_configured_and_commandless_entries_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let mut codex = fake_client(dir.path(), "codex", false);
        codex.shape = ClientShape::CodexToml;
        codex.path = dir.path().join("config.toml");
        std::fs::write(
            &codex.path,
            "[mcp_servers.rein]\nurl = \"http://127.0.0.1:8080/mcp\"\n",
        )
        .unwrap();
        assert_eq!(rein_entry_command(&codex), Ok(Some(String::new())));
        let st = detect_clients(std::slice::from_ref(&codex), &test_env(&|_| false));
        assert_eq!(st[0].state, ClientState::Configured);
        assert!(!st[0].state.default_selected());

        let json = fake_client(dir.path(), "cursor", true);
        std::fs::create_dir_all(json.path.parent().unwrap()).unwrap();
        std::fs::write(
            &json.path,
            r#"{"mcpServers":{"rein":{"type":"stdio","args":["serve"]}}}"#,
        )
        .unwrap();
        assert!(rein_entry_command(&json).is_err());
        std::fs::write(
            &json.path,
            r#"{"mcpServers":{"rein":{"serverUrl":"http://h/mcp"}}}"#,
        )
        .unwrap();
        assert_eq!(rein_entry_command(&json), Ok(Some(String::new())));
        std::fs::write(&json.path, r#"{"mcpServers":[]}"#).unwrap();
        assert!(rein_entry_command(&json).is_err());
    }

    #[test]
    fn toml_syntax_errors_do_not_quote_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let mut grok = fake_client(dir.path(), "grok", false);
        grok.shape = ClientShape::GrokToml;
        grok.path = dir.path().join("config.toml");
        std::fs::write(&grok.path, "a = 1\napi_key = \"sk-fake-SECRET123\n").unwrap();
        let err = rein_entry_command(&grok).unwrap_err();
        assert!(!err.contains("SECRET123"), "{err}");
        assert!(err.contains("line 2"), "{err}");
    }

    #[test]
    fn json_merge_restarts_when_the_file_changes_underneath() {
        // Not a race test: checks the merge result is based on the latest
        // content, and the backup holds what was replaced.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mcp.json");
        std::fs::write(&path, r#"{"mcpServers":{"other":{"command":"x"}}}"#).unwrap();
        configure_json_client_with(&path, "rein").unwrap();
        let root: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(root["mcpServers"]["other"]["command"], "x");
        assert_eq!(root["mcpServers"]["rein"]["command"], "rein");
        let bak = std::fs::read_to_string(path.with_extension("json.bak")).unwrap();
        assert!(!bak.contains("\"rein\""));
    }

    fn status(id: &'static str, state: ClientState) -> ClientStatus {
        ClientStatus {
            id,
            name: id,
            state,
            config_path: PathBuf::from("/x"),
            command: "rein".into(),
            configured_command: None,
            hooks: false,
            detected_by: vec![],
            note: None,
            selected: false,
            covered_after_cursor: false,
        }
    }

    #[test]
    fn plan_selection_defaults_only_and_skip() {
        let base = vec![
            status("a", ClientState::Ready),
            status("b", ClientState::WillCreate),
            status("c", ClientState::Configured),
            status("d", ClientState::NeedsFirstRun),
            status("e", ClientState::NotInstalled),
        ];
        let picked = |opts: InitOptions| {
            let mut st = base.clone();
            plan_selection(&mut st, &opts).map(|()| {
                st.iter()
                    .filter(|s| s.selected)
                    .map(|s| s.id)
                    .collect::<Vec<_>>()
            })
        };
        assert_eq!(picked(InitOptions::default()).unwrap(), vec!["a", "b"]);
        assert_eq!(
            picked(InitOptions {
                skip: Some("a".into()),
                ..Default::default()
            })
            .unwrap(),
            vec!["b"]
        );
        assert_eq!(
            picked(InitOptions {
                only: Some("c, a".into()),
                ..Default::default()
            })
            .unwrap(),
            vec!["a", "c"],
            "--only may re-run a configured client"
        );
        let err = picked(InitOptions {
            only: Some("d".into()),
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("start the app once"));
        let err = picked(InitOptions {
            only: Some("zzz".into()),
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("valid ids: a, b, c, d, e"));
    }

    #[test]
    fn parse_selection_answer_accepts_defaults_numbers_all_none() {
        assert_eq!(
            parse_selection_answer("\n", 3, &[0, 2]).unwrap(),
            vec![0, 2]
        );
        assert_eq!(
            parse_selection_answer("all", 3, &[]).unwrap(),
            vec![0, 1, 2]
        );
        assert_eq!(
            parse_selection_answer("none", 3, &[0]).unwrap(),
            Vec::<usize>::new()
        );
        assert_eq!(
            parse_selection_answer("3, 1 1", 3, &[]).unwrap(),
            vec![2, 0]
        );
        assert!(parse_selection_answer("4", 3, &[]).is_err());
        assert!(parse_selection_answer("x", 3, &[]).is_err());
    }

    #[test]
    fn configure_one_creates_missing_mcp_only_file() {
        let dir = tempfile::tempdir().unwrap();
        let client = fake_client(dir.path(), "cursor", true);
        let st = ClientStatus {
            command: "/opt/bin/rein".into(),
            ..status("cursor", ClientState::WillCreate)
        };
        configure_one(&client, &st, dir.path().to_str().unwrap(), false).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&client.path).unwrap()).unwrap();
        assert_eq!(parsed["mcpServers"]["rein"]["command"], "/opt/bin/rein");
    }

    #[test]
    fn configure_one_codex_no_hooks_writes_mcp_only() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "").unwrap();
        let client = McpClient::for_test("codex", path.clone(), ClientShape::CodexToml, false);
        configure_one(&client, &status("codex", ClientState::Ready), "/h", true).unwrap();
        let written = std::fs::read_to_string(&path).unwrap();
        assert!(written.contains("[mcp_servers.rein]"));
        assert!(!written.contains("hooks"), "no hooks feature flag");
        assert!(!dir.path().join("hooks.json").exists());
    }

    #[test]
    fn grok_init_adds_mcp_server_and_keeps_comments() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("config.toml");
        std::fs::write(
            &target,
            "# my grok settings\nmodel = \"grok-4\"\n\n[mcp_servers.fs]\ncommand = \"npx\"\n",
        )
        .unwrap();
        configure_grok_client(&target).unwrap();
        let written = std::fs::read_to_string(&target).unwrap();
        assert!(written.contains("# my grok settings"));
        let parsed: toml::Value = toml::from_str(&written).unwrap();
        assert_eq!(
            parsed["mcp_servers"]["rein"]["command"].as_str(),
            Some("rein")
        );
        assert_eq!(parsed["mcp_servers"]["fs"]["command"].as_str(), Some("npx"));
        assert!(parsed.get("mcp").is_none(), "no Codex legacy table");

        configure_grok_client(&target).unwrap();
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            written,
            "idempotent"
        );
    }

    #[test]
    fn gui_entries_use_the_given_command() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("mcp.json");
        std::fs::write(&target, "{}").unwrap();
        configure_json_client_with(&target, "/opt/bin/rein").unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&target).unwrap()).unwrap();
        assert_eq!(parsed["mcpServers"]["rein"]["command"], "/opt/bin/rein");

        let vscode = dir.path().join("vscode.json");
        std::fs::write(&vscode, "{}").unwrap();
        configure_vscode_client_with(&vscode, "/opt/bin/rein").unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&vscode).unwrap()).unwrap();
        assert_eq!(parsed["servers"]["rein"]["command"], "/opt/bin/rein");
    }

    #[test]
    fn known_clients_cover_every_shape_and_mark_desktop_apps() {
        let home = Path::new("/home/u");
        let clients = known_mcp_clients(home);
        let get = |n: &str| clients.iter().find(|c| c.name == n).unwrap();
        assert!(get("Claude Desktop").gui_app);
        assert!(get("Antigravity").gui_app);
        assert!(!get("Claude Code").gui_app);
        assert_eq!(get("Grok Build CLI").shape, ClientShape::GrokToml);
        assert_eq!(
            get("Antigravity").path,
            home.join(".gemini/config/mcp_config.json")
        );
        if cfg!(target_os = "macos") {
            assert_eq!(
                get("VS Code").path,
                home.join("Library/Application Support/Code/User/mcp.json")
            );
        }
    }

    #[test]
    fn rein_entry_command_reads_every_shape() {
        let dir = tempfile::tempdir().unwrap();
        let mk = |file: &str, body: &str, shape| {
            let path = dir.path().join(file);
            std::fs::write(&path, body).unwrap();
            McpClient::for_test("x", path, shape, false)
        };
        let cases = [
            mk(
                "a.json",
                r#"{"mcpServers":{"rein":{"command":"/a/rein"}}}"#,
                ClientShape::McpServersJson,
            ),
            mk(
                "b.json",
                r#"{"servers":{"rein":{"type":"stdio","command":"/b/rein"}}}"#,
                ClientShape::VsCodeJson,
            ),
            mk(
                "c.json",
                r#"{"mcp":{"rein":{"type":"local","command":["/c/rein","serve"]}}}"#,
                ClientShape::OpenCodeJson,
            ),
            mk(
                "d.toml",
                "[mcp_servers.rein]\ncommand = \"/d/rein\"\n",
                ClientShape::GrokToml,
            ),
        ];
        let got: Vec<_> = cases
            .iter()
            .map(|c| rein_entry_command(c).unwrap())
            .collect();
        assert_eq!(
            got,
            vec![
                Some("/a/rein".to_string()),
                Some("/b/rein".to_string()),
                Some("/c/rein".to_string()),
                Some("/d/rein".to_string())
            ]
        );
        let none = mk(
            "e.json",
            r#"{"mcpServers":{}}"#,
            ClientShape::McpServersJson,
        );
        assert_eq!(rein_entry_command(&none).unwrap(), None);
        let empty = mk("f.json", "", ClientShape::McpServersJson);
        assert_eq!(rein_entry_command(&empty).unwrap(), None);
        let bad = mk("g.json", "{not json", ClientShape::McpServersJson);
        assert!(rein_entry_command(&bad).is_err());
    }

    #[test]
    fn command_resolves_checks_paths_and_remote_entries() {
        let exe = std::env::current_exe().unwrap();
        assert!(command_resolves(exe.to_str().unwrap()));
        assert!(!command_resolves("/nonexistent/bin/rein"));
        assert!(command_resolves(""), "remote entry has nothing to resolve");
    }

    /// Audit U19-02: OpenCode reads `mcp.<name>` with `type = "local"` and
    /// the command as one array; `mcpServers` is not a key it knows.
    #[test]
    fn opencode_init_writes_mcp_entry_with_local_type() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("opencode.json");
        std::fs::write(
            &target,
            r#"{"$schema": "https://opencode.ai/config.json", "mcp": {"other": {"type": "remote", "url": "https://example.invalid"}}}"#,
        )
        .unwrap();

        configure_opencode_client(&target).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&target).unwrap()).unwrap();
        assert_eq!(
            parsed["mcp"]["rein"],
            serde_json::json!({"type": "local", "command": ["rein", "serve"], "enabled": true})
        );
        assert_eq!(parsed["mcp"]["other"]["type"], "remote");
        assert_eq!(parsed["$schema"], "https://opencode.ai/config.json");
        assert!(parsed.get("mcpServers").is_none());

        // A file without the map yet gets one created.
        let fresh = dir.path().join("fresh.json");
        std::fs::write(&fresh, "{}").unwrap();
        configure_opencode_client(&fresh).unwrap();
        let created: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&fresh).unwrap()).unwrap();
        assert_eq!(created["mcp"]["rein"]["type"], "local");
    }

    #[test]
    fn configure_json_client_does_not_clobber_on_partial_write() {
        // Higher-level check: configure_json_client now routes through
        // atomic_write_string, so the same crash-safety property holds for
        // the user-visible config flow. We exercise this by:
        //   (1) writing a sentinel original (no rein) to the JSON path
        //   (2) running configure_json_client
        //   (3) asserting the final file is well-formed JSON containing rein
        //       (i.e. the rename happened — not a half-baked file)
        //   (4) asserting no `.tmp` orphan was left behind.
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("claude.json");
        std::fs::write(
            &target,
            r#"{"mcpServers": {"other": {"command": "other"}}}"#,
        )
        .unwrap();

        configure_json_client(&target).unwrap();

        let final_content = std::fs::read_to_string(&target).unwrap();
        // Must be parseable JSON post-call (the central failure mode of a
        // partial write).
        let parsed: serde_json::Value =
            serde_json::from_str(&final_content).expect("post-call file must be valid JSON");
        assert!(
            parsed["mcpServers"]["rein"].is_object(),
            "rein entry missing from post-call file: {final_content}"
        );
        // Pre-existing entry preserved.
        assert_eq!(
            parsed["mcpServers"]["other"]["command"].as_str(),
            Some("other"),
            "pre-existing MCP server was dropped: {final_content}"
        );
        // No orphan .tmp.
        assert!(
            !target.with_extension("tmp").exists(),
            "configure_json_client leaked a .tmp sibling"
        );
    }

    // -------------------------------------------------------------------
    // v0.30.4 D3: symlink chain cycle detection + long-chain support
    // -------------------------------------------------------------------

    /// D3 repro: a literal symlink cycle `A → B → A` must NOT hang
    /// `atomic_write_string` and must NOT panic.  The exact path the
    /// resolver returns is implementation-defined (either A or B —
    /// whichever was the last `current` before the cycle was detected);
    /// what we test is that the call completes and writes a regular
    /// file at one of the cycle members.
    #[cfg(unix)]
    #[test]
    fn atomic_write_string_handles_symlink_cycle() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a");
        let b = dir.path().join("b");
        // Build a → b → a.  Order matters: create `b` pointing to `a`
        // first (target doesn't exist yet — symlinks allow that), then
        // `a` pointing to `b`.
        symlink(&a, &b).unwrap();
        symlink(&b, &a).unwrap();
        // Sanity: both are symlinks
        assert!(std::fs::symlink_metadata(&a)
            .unwrap()
            .file_type()
            .is_symlink());
        assert!(std::fs::symlink_metadata(&b)
            .unwrap()
            .file_type()
            .is_symlink());

        // Must complete without hanging (the 256-hop ceiling + visited-set
        // cycle detection both terminate finite-time).  Without the fix
        // the v0.30.3 40-hop loop would also terminate, but on a
        // longer cycle (>40) it would silently return the wrong path.
        atomic_write_string(&a, "cycle-resolved\n").unwrap();

        // One of (a, b) is now a regular file containing the payload.
        // The other is either still the original symlink or also got
        // replaced — implementation-defined under cycle.
        let final_a = std::fs::read_to_string(&a)
            .or_else(|_| std::fs::read_to_string(&b))
            .expect("atomic_write must have written content somewhere in the cycle");
        assert_eq!(final_a, "cycle-resolved\n");
    }

    /// D3 repro: a non-cyclic symlink chain of length > 40 must
    /// resolve to its real terminal target and write THERE, not to an
    /// intermediate symlink.  This is the exact failure the v0.30.3
    /// 40-hop counter caused: a chain of 50 links would silently stop
    /// at hop 40 (still a symlink) and replace that symlink with a
    /// regular file, breaking the chain for downstream readers.
    #[cfg(unix)]
    #[test]
    fn atomic_write_string_follows_long_symlink_chain() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        // Real target file at the end of the chain.
        let target = dir.path().join("real_target");
        std::fs::write(&target, "original\n").unwrap();

        // Build chain hop_50 → hop_49 → ... → hop_1 → target.
        // The user-facing entrypoint we'll write through is hop_50.
        const HOPS: usize = 50; // > 40 (the v0.30.3 ceiling)
        let mut prev = target.clone();
        let mut hops_created = Vec::with_capacity(HOPS);
        for i in 1..=HOPS {
            let link = dir.path().join(format!("hop_{i}"));
            symlink(&prev, &link).unwrap();
            prev = link.clone();
            hops_created.push(link);
        }
        let entry = hops_created.last().unwrap();

        // Note: we deliberately do NOT use `std::fs::canonicalize` here
        // as a sanity check — it traverses the entire chain in a single
        // syscall and the OS imposes a hard ELOOP limit (32 on macOS,
        // 40 on Linux).  That's exactly the limit D3 was filed to
        // *bypass* via per-hop `read_link` walking.  Manual one-hop
        // verification: the entry symlink's immediate target is the
        // hop directly below it in our construction.
        let entry_immediate_target = std::fs::read_link(entry).unwrap();
        assert_eq!(
            entry_immediate_target,
            hops_created[HOPS - 2],
            "entry symlink must point to the hop below it"
        );

        // Now write through the entry symlink.  Pre-D3 (40-hop limit)
        // this would either stop at hop 40 and replace that intermediate
        // symlink with a regular file (breaking the chain), or — on
        // macOS — also hit ELOOP somewhere along the way.  Post-D3
        // (per-hop `read_link` with visited-set cycle detection +
        // 256-hop safety ceiling) the resolver walks the whole chain
        // and writes to `target` itself, NOT subject to OS ELOOP since
        // each hop is a single syscall.
        atomic_write_string(entry, "chain-resolved\n").unwrap();

        // Assertion 1: the real target file received the write.
        let final_target = std::fs::read_to_string(&target).unwrap();
        assert_eq!(
            final_target, "chain-resolved\n",
            "D3: a long symlink chain must resolve all the way to the real target"
        );
        // Assertion 2: every intermediate hop is still a symlink (not
        // replaced with a regular file).  This is what the pre-D3 bug
        // would have broken.
        for hop in &hops_created {
            let meta = std::fs::symlink_metadata(hop)
                .unwrap_or_else(|e| panic!("hop {} must still exist: {e}", hop.display()));
            assert!(
                meta.file_type().is_symlink(),
                "D3 regression: hop {} was replaced with a regular file (chain broken)",
                hop.display()
            );
        }
    }

    // -------------------------------------------------------------------
    // v0.30.4 D5: ownership preservation via post-write chown
    // -------------------------------------------------------------------

    /// D5 same-user invariant: when the writer's uid:gid matches the
    /// target's uid:gid (the common in-place edit case), uid/gid must
    /// be unchanged after the write.  Cross-user chown can't be
    /// exercised in CI without elevated privileges; this test proves
    /// the chown code path runs without errors AND preserves the
    /// invariant on the path that doesn't need privilege escalation.
    #[cfg(unix)]
    #[test]
    fn atomic_write_string_preserves_ownership_same_user() {
        use std::os::unix::fs::MetadataExt;
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("owned_config.json");
        std::fs::write(&target, "{\"original\": true}").unwrap();
        // Snapshot uid:gid before our write.  Whatever uid the test
        // process is running as, the file metadata reflects it.
        let pre = std::fs::metadata(&target).unwrap();
        let pre_uid = pre.uid();
        let pre_gid = pre.gid();

        atomic_write_string(&target, "{\"updated\": true}\n").unwrap();

        let post = std::fs::metadata(&target).unwrap();
        assert_eq!(
            post.uid(),
            pre_uid,
            "D5: post-write uid changed from {} to {}",
            pre_uid,
            post.uid()
        );
        assert_eq!(
            post.gid(),
            pre_gid,
            "D5: post-write gid changed from {} to {}",
            pre_gid,
            post.gid()
        );
        // Sanity: content was actually replaced (proving the rename ran)
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "{\"updated\": true}\n"
        );
    }

    /// D5 fresh-write path: when the target doesn't exist before our
    /// write, `target_uid_gid` is `None` and the chown block is
    /// skipped entirely.  The resulting file is owned by the writer
    /// (the only sensible default).  This test asserts the fresh
    /// path doesn't trip an error from the missing-target metadata
    /// lookup.
    #[cfg(unix)]
    #[test]
    fn atomic_write_string_fresh_write_skips_chown() {
        use std::os::unix::fs::MetadataExt;
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("brand_new.json");
        assert!(!target.exists());

        atomic_write_string(&target, "{\"fresh\": true}\n").unwrap();

        // File exists and is owned by the writer.
        let meta = std::fs::metadata(&target).unwrap();
        // We can't assert specific uid (depends on whoever runs the
        // test) but uid should be readable + nonzero on a real user.
        let _uid = meta.uid();
        let _gid = meta.gid();
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "{\"fresh\": true}\n"
        );
    }

    // -------------------------------------------------------------------
    // strip_jsonc string-aware trailing-comma tests (F5 bonus)
    // -------------------------------------------------------------------

    #[test]
    fn strip_jsonc_preserves_trailing_comma_pattern_inside_string() {
        // Bug class: the v0.30.1 regex-based trailing-comma pass was
        // string-blind, so a JSON string value containing `,}` or `,]`
        // would get its comma silently dropped, corrupting user data.
        let input = r#"{"description": "edge case ,]", "items": [1, 2,]}"#;
        let stripped = strip_jsonc(input);
        // The trailing comma after `2` is real-trailing and should be
        // stripped. The `,]` inside the description string must NOT be
        // touched.
        let parsed: serde_json::Value =
            serde_json::from_str(&stripped).expect("string-aware strip should yield valid JSON");
        assert_eq!(
            parsed["description"].as_str(),
            Some("edge case ,]"),
            "the `,]` inside a quoted string was mangled by strip_jsonc: {stripped}"
        );
        let items: Vec<i64> = parsed["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(items, vec![1, 2]);
    }

    #[test]
    fn strip_jsonc_still_strips_real_trailing_commas() {
        // Regression: ensure the new char-loop implementation didn't
        // accidentally drop the trailing-comma stripping behavior.
        let input = "{\"a\": 1, \"b\": 2,}";
        let stripped = strip_jsonc(input);
        let parsed: serde_json::Value = serde_json::from_str(&stripped).unwrap();
        assert_eq!(parsed["a"].as_i64(), Some(1));
        assert_eq!(parsed["b"].as_i64(), Some(2));
    }

    #[test]
    fn strip_jsonc_handles_unicode_inside_strings() {
        // UTF-8 safety check for the char-by-char pass-2 implementation
        // (the previous byte-iteration draft would mangle non-ASCII).
        let input = "{\"name\": \"中文,]测试\", \"x\": [1,]}";
        let stripped = strip_jsonc(input);
        let parsed: serde_json::Value = serde_json::from_str(&stripped).unwrap();
        assert_eq!(parsed["name"].as_str(), Some("中文,]测试"));
        let xs: Vec<i64> = parsed["x"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(xs, vec![1]);
    }

    // -------------------------------------------------------------------
    // Text-preserving writes
    // -------------------------------------------------------------------

    fn spliced(input: &str, key: &str) -> String {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mcp.json");
        std::fs::write(&path, input).unwrap();
        assert!(configure_json_server_entry(&path, key, mcp_servers_entry("rein")).unwrap());
        std::fs::read_to_string(&path).unwrap()
    }

    #[test]
    fn json_merge_keeps_comments_and_key_order() {
        let input = "{\n  // my servers\n  \"zeta\": 1,\n  \"mcpServers\": {\n    \"zz\": { \"command\": \"x\" }, // keep\n    \"aa\": { \"command\": \"y\" }\n  },\n  \"alpha\": [1, 2,],\n}\n";
        let out = spliced(input, "mcpServers");
        assert!(
            out.contains("// my servers") && out.contains("// keep"),
            "{out}"
        );
        let pos = |needle: &str| {
            out.find(needle)
                .unwrap_or_else(|| panic!("{needle}: {out}"))
        };
        assert!(pos("\"zeta\"") < pos("\"mcpServers\""));
        assert!(pos("\"rein\"") < pos("\"zz\"") && pos("\"zz\"") < pos("\"aa\""));
        assert!(pos("\"aa\"") < pos("\"alpha\""));
        assert!(
            out.contains("\n    \"rein\": {\n      \"args\": ["),
            "{out}"
        );
        let parsed: serde_json::Value = serde_json::from_str(&strip_jsonc(&out)).unwrap();
        assert_eq!(parsed["mcpServers"]["rein"]["args"][0], "serve");
        assert_eq!(parsed["mcpServers"]["zz"]["command"], "x");
    }

    #[test]
    fn json_merge_handles_empty_map_missing_key_and_empty_root() {
        for input in [
            "{\n\t\"a\": 1,\n\t\"mcpServers\": {}\n}\n",
            "{ \"mcpServers\": { /* none yet */ } }",
            "{\n    \"b\": \"}{\",\n    \"a\": {\"mcpServers\": {}}\n}",
            "{}",
            "// header\n{\r\n  \"x\": true\r\n}\r\n",
        ] {
            let out = spliced(input, "mcpServers");
            let parsed: serde_json::Value =
                serde_json::from_str(&strip_jsonc(&out)).unwrap_or_else(|e| panic!("{e}: {out}"));
            assert_eq!(parsed["mcpServers"]["rein"]["command"], "rein", "{out}");
            let mut before: serde_json::Value = if input.trim() == "{}" {
                serde_json::json!({})
            } else {
                serde_json::from_str(&strip_jsonc(input)).unwrap()
            };
            let mut after = parsed.clone();
            after["mcpServers"].as_object_mut().unwrap().remove("rein");
            before
                .as_object_mut()
                .unwrap()
                .entry("mcpServers")
                .or_insert_with(|| serde_json::json!({}));
            assert_eq!(before, after, "other content changed: {out}");
        }
        // The nested `mcpServers` in the third input is not the root one.
        let out = spliced("{\n  \"a\": {\"mcpServers\": {}}\n}", "mcpServers");
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert!(parsed["a"]["mcpServers"].as_object().unwrap().is_empty());
        // Comments and tabs survive.
        assert!(spliced(
            "{\"mcpServers\": { /* keep */ \"zz\": {\"command\":\"x\"} }}",
            "mcpServers"
        )
        .contains("/* keep */"));
        assert!(
            spliced("{ \"mcpServers\": { /* none yet */ } }", "mcpServers")
                .contains("/* none yet */")
        );
        assert!(
            spliced("{\n\t\"a\": 1,\n\t\"mcpServers\": {}\n}\n", "mcpServers")
                .contains("\n\t\t\"rein\": {\n\t\t\t\"args\"")
        );
    }

    #[test]
    fn json_merge_falls_back_when_the_text_edit_would_be_wrong() {
        // Duplicate root key: JSON readers use the last one, the text edit
        // would hit the first. The result must still parse to the merge.
        let out = spliced(
            "{\"mcpServers\": {\"a\": {}}, \"mcpServers\": {\"b\": {}}}",
            "mcpServers",
        );
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert!(parsed["mcpServers"]["rein"].is_object());
        assert!(parsed["mcpServers"]["b"].is_object());
    }

    #[test]
    fn codex_config_keeps_comments_and_one_original_backup() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let original = "# my codex config\nmodel = \"gpt-x\" # favourite\n\n[zeta]\nb = 1\na = 2\n";
        std::fs::write(&path, original).unwrap();
        assert!(configure_codex_client(&path).unwrap());
        let out = std::fs::read_to_string(&path).unwrap();
        assert!(
            out.contains("# my codex config") && out.contains("# favourite"),
            "{out}"
        );
        assert!(
            out.find("b = 1").unwrap() < out.find("a = 2").unwrap(),
            "{out}"
        );
        let parsed: toml::Value = toml::from_str(&out).unwrap();
        assert_eq!(
            parsed["mcp_servers"]["rein"]["command"].as_str(),
            Some("rein")
        );
        assert_eq!(parsed["mcp"]["rein"]["command"].as_str(), Some("rein"));
        assert_eq!(parsed["features"]["hooks"].as_bool(), Some(true));
        assert_eq!(parsed["zeta"]["b"].as_integer(), Some(1));
        // The backup is the file as it was before this run, not the
        // half-edited one from between the two config.toml steps.
        let bak = dir.path().join("config.toml.bak");
        assert_eq!(std::fs::read_to_string(&bak).unwrap(), original);
        // A second run changes nothing and leaves the backup alone.
        assert!(!configure_codex_client(&path).unwrap());
        assert_eq!(std::fs::read_to_string(&bak).unwrap(), original);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), out);
    }

    #[test]
    fn codex_legacy_entry_is_copied_with_comments_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            "# top\n[mcp.rein]\ncommand = \"/opt/rein\" # custom\nargs = [\"serve\"]\n\n[mcp.rein.env]\nREIN_LOG = \"debug\"\n",
        )
        .unwrap();
        assert!(configure_toml_client(&path, true).unwrap());
        let out = std::fs::read_to_string(&path).unwrap();
        assert!(out.contains("# top"), "{out}");
        let parsed: toml::Value = toml::from_str(&out).unwrap();
        assert_eq!(parsed["mcp_servers"]["rein"], parsed["mcp"]["rein"]);
        assert_eq!(
            parsed["mcp_servers"]["rein"]["env"]["REIN_LOG"].as_str(),
            Some("debug")
        );
    }

    #[test]
    fn codex_empty_hooks_file_is_filled() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "").unwrap();
        std::fs::write(dir.path().join("hooks.json"), "").unwrap();
        assert!(codex_hooks_incomplete(&path));
        assert!(configure_codex_client(&path).unwrap());
        assert!(!codex_hooks_incomplete(&path));
    }

    #[test]
    fn empty_file_replacement_keeps_an_earlier_backup() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mcp_config.json");
        let bak = dir.path().join("mcp_config.json.bak");
        std::fs::write(&bak, "{\"mcpServers\":{\"other\":{}}}").unwrap();
        std::fs::write(&path, "").unwrap();
        assert!(create_or_merge_json(&path, "mcpServers", mcp_servers_entry("rein")).unwrap());
        assert_eq!(
            std::fs::read_to_string(&bak).unwrap(),
            "{\"mcpServers\":{\"other\":{}}}"
        );
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains("rein-empty") || n.contains("rein-new"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
    }

    #[test]
    fn proxy_touches_codex_unless_the_user_left_it_out() {
        let opts = |only: Option<&str>, skip: Option<&str>| InitOptions {
            only: only.map(str::to_string),
            skip: skip.map(str::to_string),
            ..Default::default()
        };
        assert!(proxy_may_touch_codex(&opts(None, None)));
        assert!(proxy_may_touch_codex(&opts(Some("cursor, codex"), None)));
        assert!(!proxy_may_touch_codex(&opts(Some("cursor"), None)));
        assert!(!proxy_may_touch_codex(&opts(None, Some("codex"))));
        assert!(!proxy_may_touch_codex(&opts(Some("codex"), Some("codex"))));
    }
}
