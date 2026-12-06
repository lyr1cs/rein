# Installation

This chapter covers installing Rein from source, running it in Docker, enabling
the GUI, configuring MCP clients, and validating a new deployment. Commands are
intended to run from the repository root.

## Prerequisites

- Rust and Cargo for building the `rein` binary. **Minimum supported Rust
  version (MSRV): 1.89** (declared as `rust-version` in `Cargo.toml` and
  enforced by the CI `msrv` job); newer toolchains also work.
- Node.js and npm when building the embedded GUI.
- Optional: an API key for at least one model vendor. Gemini (`GEMINI_API_KEY`)
  powers every surface out of the box; any OpenAI-compatible vendor works per
  surface (see `rein providers vendors`). Keys can live in the environment or in
  `~/.rein/secrets.env` (`rein keys set`).
- Optional: `SUPERMEMORY_CC_API_KEY` when using the Supermemory integration.
- Optional: Docker and Docker Compose for container deployment.

Rein is local-first. By default it stores data in a local SQLite database; set
`REIN_DB` when you want an explicit database path.

## Source Install

Install the CLI and stdio MCP server:

```bash
cargo install --path crates/rein --locked
```

Build and embed the GUI assets before installing a GUI-enabled binary:

```bash
cd crates/rein/gui
npm ci
npm run build
cd ../../..
cargo install --path crates/rein --locked --features gui
```

The `--features gui` build embeds the Vite output into the Rust binary. Without
that feature, the CLI and MCP server still work, but the GUI service has no
embedded assets to serve.

## Install Script

The install script checks for Cargo, builds GUI assets when npm is available,
and installs the binary with locked Cargo dependencies:

```bash
./scripts/install.sh
```

For a CLI-only install through the script:

```bash
REIN_INSTALL_GUI=0 ./scripts/install.sh
```

When `REIN_INSTALL_GUI=1` or unset, npm controls whether the script attempts the
GUI build. If npm is missing, the script falls back to a CLI-only install.

## Remote Install (Pinned Tag)

When you want to install a specific tagged release directly from GitHub
without cloning, use `cargo install --git` with **both** `--tag` **and**
`--locked`:

```bash
# Install a specific release (binary only, no GUI)
cargo install --git https://github.com/lyr1cs/rein --tag v0.37.0 --locked rein
```

To upgrade an existing install in place, add `--force`:

```bash
cargo install --git https://github.com/lyr1cs/rein --tag v0.37.0 --locked rein --force
```

> ⚠️ **`--locked` is mandatory when using `--tag`.** Without `--locked`,
> `cargo install --git` ignores the `Cargo.lock` committed at that tag and
> re-resolves every transitive dependency to the latest semver-compatible
> version on crates.io. A newer dependency may pull in C/SIMD code that
> requires a newer host toolchain than the one on the target machine
> (e.g. `usearch 2.25` introduced `numkong 7.6.0`, whose SIMD probes need
> GCC 13+ or clang 17+ on aarch64 Linux). With `--locked`, you build the
> exact dependency graph that was tested at release time.

If you need the embedded GUI when installing remotely, you must clone the
source instead — `--git` alone does not run `npm` for the GUI bundle:

```bash
git clone --branch v0.37.0 https://github.com/lyr1cs/rein
cd rein
./scripts/install.sh        # builds GUI then runs cargo install --locked --features gui
```

## Docker

Build the image:

```bash
docker build -t rein .
```

Run the container with an HTTP bearer token (outside a container the token can
also be stored once with `rein keys set REIN_HTTP_TOKEN` instead of being
exported):

```bash
export REIN_HTTP_TOKEN="change-this-token"
docker run --rm -p 8680:8680 \
  -e REIN_HTTP_TOKEN \
  -e GEMINI_API_KEY \
  -v rein-data:/data \
  rein
```

The image sets `REIN_DB=/data/memories.db`, listens on `0.0.0.0:8680`, and
refuses to start unless `REIN_HTTP_TOKEN` is set.

## Docker Compose

The Compose file builds the local image, publishes port `8680`, stores data in
the `rein-data` volume, and requires `REIN_HTTP_TOKEN`:

```bash
export REIN_HTTP_TOKEN="change-this-token"
export GEMINI_API_KEY="optional-gemini-key"
docker compose up -d
```

Check the service:

```bash
docker compose logs -f rein
```

## MCP Init

`rein init` finds the coding agents installed on this machine and adds rein
to the ones you pick. Run in a terminal, it shows a numbered list and asks:

```text
$ rein init
Coding agents rein can configure:
  1. [ ] Claude Code          ~/.claude.json  (configured)
  2. [x] Cursor / Grok Build  ~/.cursor/mcp.json  (ready (config will be created))
  3. [x] Antigravity          ~/.gemini/config/mcp_config.json  (ready (config will be created))
  4. [x] Codex                ~/.codex/config.toml  (ready) + Codex hooks
Configure which? Enter = the [x] ones, numbers like 1,3, `all` or `none`:
```

Clients that already have a `rein` entry start unticked. Other ways to run it:

| Command | What it does |
| --- | --- |
| `rein init --list` | Show every known client and its state; writes nothing. Add `--json` for scripts and agents. |
| `rein init --dry-run` | Show the plan (`[x]` = would be configured); writes nothing. Combine with `--only` / `--skip`; `--json` works here too. |
| `rein init --only codex,cursor` | Configure exactly these clients, no prompt. |
| `rein init --skip claude-desktop` | Leave clients out of the default selection or the prompt. |
| `rein init --yes` | Configure every detected client that is not configured yet, no prompt. |
| `rein init --no-hooks` | For Codex, add the MCP server only, without hooks. |

Client ids: `claude-code`, `claude-desktop`, `cursor`, `windsurf`, `vscode`,
`gemini`, `antigravity`, `grok`, `codex`, `opencode`.

When it is not run in a terminal (from an agent or a script) and neither
`--yes` nor `--only` is given, `rein init` prints the plan and writes nothing;
that includes the `--proxy` step. `--json` needs `--list` or `--dry-run` and
cannot be combined with `--proxy`. `--only` stops before writing anything
when it names a client that is not installed, has to be started once first,
or has an unreadable config. If writing one client fails, the others are
still written, `rein init` exits with an error naming the failed ones, and
the `--proxy` step is skipped. `--proxy` also removes an old proxy
`openai_base_url` from Codex's `config.toml`, unless Codex is left out with
`--skip codex` or an `--only` list without it.

**How clients are detected.** A client counts as installed when its config
file exists, its config directory exists (for example `~/.cursor`,
`~/.codex`, `~/.grok`, or `$CODEX_HOME` / `$GROK_HOME` when set), its command
is on `PATH` (`claude`, `cursor`, `code`, `gemini`, `agy`, `grok`, `codex`,
`opencode`, `windsurf`), or, on macOS, its app is in `/Applications` or
`~/Applications`. `rein init --list --json` shows which signal matched
(`detected_by`). The states are:

| State (`--json` value) | Meaning |
| --- | --- |
| `configured` | Already has a `rein` entry (a local command or a remote `url`). `--only` can re-run it (no change to the entry; for Codex it re-checks the hooks). |
| `ready` | Config exists without rein; rein is added. |
| `ready (config will be created)` (`will_create`) | Installed, and its MCP-only config file (Claude Desktop, Cursor, Windsurf, VS Code, Antigravity) is missing or empty; rein creates it. |
| `installed, start it once first` (`needs_first_run`) | Installed, but its config file also holds the app's own settings (Claude Code, Gemini CLI, Codex, Grok, OpenCode) and does not exist yet. Start the app once, then run `rein init` again. (An existing empty Codex or Grok `config.toml` is fine: it counts as `ready`.) |
| `config unreadable` (`unreadable`) | The file exists but is not valid JSON/TOML, is a symlink to a missing file, its server map is not an object, or its `rein` entry has neither a command nor a url; fix it first. The note gives the line and column, never the file's text. |
| `uses Cursor's mcp.json` (`covered_by_cursor`) | Grok Build CLI, and Cursor's `mcp.json` already has rein, and Grok's Cursor import is on (see below). |

Writing inserts the `rein` entry into the existing text, so every other
server, your comments and the key order normally stay as they were (if the
text edit cannot be verified, the file is rewritten in a standard layout and
only the `.bak` keeps the comments). It writes a
`.bak` copy of the file as it was before the run, and never replaces a file
the client creates at the same moment. An edit is
redone from the newest content if the client saves while rein is merging,
but the very last step is not locked against the app, so quit an app before
configuring it if you want to be certain none of its own changes is lost
(the previous version is in the `.bak` file either way). Run `rein init`
again after installing a new client.

When Cursor gets rein in the same run, the Grok Build CLI is left out (it
loads rein from Cursor's `mcp.json`). For a Codex client that is already
configured, the plan still says when hooks would be added.

**Codex also gets hooks.** When Codex is selected, `rein init` does more than
add the MCP server, and does it even when `[mcp_servers.rein]` is already
present: it turns on `[features].hooks` in `~/.codex/config.toml` and adds
rein's six hook handlers to `~/.codex/hooks.json`. Those hooks capture Codex
sessions into rein automatically (see
[Codex CLI hooks](integrations.md#codex-cli-hooks)). The prompt marks this
with `+ Codex hooks`. For the MCP server only, use `--no-hooks`.

| Client | Config file `rein init` edits | Entry it writes | Hooks |
| --- | --- | --- | --- |
| Claude Code | `~/.claude.json` | `mcpServers.rein` | Yes, see [integrations](integrations.md#claude-code-hooks) |
| Claude Desktop | `<app config>/Claude/claude_desktop_config.json` | `mcpServers.rein` | No (or use the [DXT](#claude-desktop-one-click-via-dxt)) |
| Cursor / Grok Build desktop | `~/.cursor/mcp.json` | `mcpServers.rein` | No |
| Windsurf | `~/.codeium/windsurf/mcp_config.json` | `mcpServers.rein` | No |
| VS Code (Copilot) | `<app config>/Code/User/mcp.json` | `servers.rein` with `"type": "stdio"` | No |
| Gemini CLI | `~/.gemini/settings.json` | `mcpServers.rein` | No |
| Antigravity (IDE, `agy` CLI, App) | `~/.gemini/config/mcp_config.json` | `mcpServers.rein` | No |
| Grok Build terminal UI (`grok`) | `~/.grok/config.toml`, only when it does not get rein from `~/.cursor/mcp.json` (see below) | `[mcp_servers.rein]` | No |
| Codex CLI | `~/.codex/config.toml` | `[mcp_servers.rein]` | Yes, see [integrations](integrations.md#codex-cli-hooks) |
| OpenCode | `~/.config/opencode/opencode.json` | `mcp.rein` with `"type": "local"` | No |

`<app config>` is `~/Library/Application Support` on macOS, `%APPDATA%` on
Windows, and `$XDG_CONFIG_HOME` (default `~/.config`) on Linux. Every
`mcpServers` entry has the same shape:

```json
{
  "mcpServers": {
    "rein": { "command": "rein", "args": ["serve"] }
  }
}
```

For desktop apps (Claude Desktop, Cursor / Grok Build, Windsurf, VS Code,
Antigravity) `rein init` writes the absolute path of the `rein` your shell
finds instead of bare `rein`, because apps launched from the Dock often do
not inherit the shell's `PATH` (see [below](#gui-apps-and-path)). Terminal
clients get bare `rein`. `rein init --dry-run` prints the command each client
would get.

VS Code's user `mcp.json` receives `servers.rein` with `"type": "stdio"`, and
OpenCode's `opencode.json` receives `mcp.rein` with `"type": "local"` and
`"command": ["rein", "serve"]`, the shapes those two clients actually read.

"Hooks: No" means rein runs there as an MCP server only: the agent can call
`rein_store` and `rein_recall`, but nothing is captured or recalled
automatically. To capture those sessions without hooks, use the
[record-only proxy](integrations.md#record-only-proxy).

### Antigravity

The Antigravity IDE, the `agy` CLI and the Antigravity App share one global
MCP file, `~/.gemini/config/mcp_config.json` (a workspace can add its own
`.agents/mcp_config.json`). Antigravity only creates that file after a server
is added, so `rein init` creates it when it finds any of
`~/.gemini/antigravity`, `~/.gemini/antigravity-cli` or
`~/.gemini/antigravity-ide`, the `agy` command, or the Antigravity app.
Antigravity's settings migration can also leave the file empty (0 bytes);
`rein init` fills that in, without overwriting a save Antigravity makes at
the same moment.

Older Antigravity IDE releases read `~/.gemini/antigravity/mcp_config.json`
instead. `rein init` never edits that file. When it has content but no `rein`
entry, `rein init` (and `--dry-run`) prints a note; update Antigravity, or
copy the `rein` entry there by hand. An empty file there is a leftover
placeholder and can be ignored.

You can also let the CLI write the entry:

```bash
agy mcp add rein "$(command -v rein)" serve
agy mcp list
```

Antigravity has its own hook system (`~/.gemini/config/hooks.json`, events
such as `SessionStart`, `PreInvocation` and `PostToolUse`). rein does not ship
an adapter for it yet.

### Grok Build (formerly Cursor)

The Grok Build desktop app still reads Cursor's `~/.cursor/` folder, so the
Cursor row above applies to it unchanged. The Grok Build terminal UI (`grok`)
keeps its own settings in `~/.grok/config.toml`. It also scans Cursor's
`mcp.json` by default (`[compat.cursor] mcps = true`), so a
`~/.cursor/mcp.json` that already has rein is enough: `rein init` then marks
the Grok Build CLI as `uses Cursor's mcp.json` and leaves
`~/.grok/config.toml` alone to avoid registering rein twice. When Cursor's
file has no rein entry, or Grok sets `[compat.cursor] mcps = false`,
`rein init` adds this table to an existing `~/.grok/config.toml` (or
`$GROK_HOME/config.toml`), keeping your comments:

```toml
# ~/.grok/config.toml
[mcp_servers.rein]
command = "rein"
args = ["serve"]
```

Hook processes started by Grok Build are labelled `grok-build` in rein's
records. rein's hooks are otherwise not tested with Grok Build. The terminal UI also loads hooks
from Claude Code's settings, so rein's Claude Code hooks may fire inside
`grok` sessions too. To stop that without touching Claude Code, turn off
Grok's Claude hook import in `~/.grok/config.toml` (or set
`GROK_CLAUDE_HOOKS_ENABLED=0`):

```toml
[compat.claude]
hooks = false
```

### GUI apps and `PATH`

Desktop apps started from the Dock or Finder (Claude Desktop, Cursor / Grok
Build, Windsurf, VS Code, the Antigravity IDE) often do not inherit your
shell's `PATH`, so `"command": "rein"` can fail with "command not found" or
"spawn rein ENOENT" even though `rein` works in a terminal. `rein init`
writes an absolute path for these apps; entries written by hand or by older
releases may still say `rein`. `rein doctor` lists them under `mcp_clients`.
Replace `rein` with the absolute path printed by `command -v rein`, for
example `/Users/<you>/.cargo/bin/rein`.

The absolute path is the one your shell finds (for example
`~/.cargo/bin/rein` or a Homebrew symlink), so reinstalling or upgrading
`rein` in the same place keeps working. If you move `rein` elsewhere, run
`rein doctor` and update the entries it reports.

### Codex

Codex uses TOML; the official Codex MCP server table shape is:

```toml
[mcp_servers.rein]
command = "rein"
args = ["serve"]
```

Plain stdio MCP startup does not run background warmup by default. For Codex
agent-team workflows this avoids one side-index rebuild per subagent; run
`rein warmup` explicitly after bulk memory changes or keep the HTTP/GUI service
enabled for service-level startup warmup.

See the OpenAI Codex MCP documentation entry in
`docs/reference/bibliography.md` for the upstream config format reference.

## Claude Desktop (One-click via DXT)

Rein ships as a Claude Desktop Extension (DXT, file extension `.mcpb`) for
macOS Apple Silicon. This path requires no Rust toolchain and no manual
`mcpServers` editing.

### What gets installed

A `.mcpb` is a zip archive containing:

- `manifest.json` — declares the binary, env vars, and the user-config
  fields Claude Desktop should prompt for at install time.
- `server/rein-darwin-arm64` — precompiled rein binary (~16 MB with GUI).

Claude Desktop unpacks the archive into its extension directory, prompts
the user for the fields declared in `user_config`, injects them as env
vars, and spawns `rein serve` over stdio.

### Quick install (5 steps)

1. **Download** `rein-v<version>.mcpb` from
   [GitHub Releases](https://github.com/lyr1cs/rein/releases/latest).
2. **Clear macOS quarantine** (one-time — the build is unsigned):

   ```bash
   xattr -d com.apple.quarantine ~/Downloads/rein-v*.mcpb
   ```

   Without this, double-click triggers Gatekeeper's "cannot be opened
   because the developer cannot be verified" dialog. Alternative: open
   `Settings → Privacy & Security` after the rejection and click `Open
   Anyway`.

3. **Double-click** the `.mcpb`. Claude Desktop displays an install dialog.
4. **Fill in user config**:

   | Field                  | Required | Notes |
   | ---------------------- | :------: | ----- |
   | `Gemini API Key`       | yes      | Stored encrypted by Claude Desktop. Injected as `GEMINI_API_KEY`. Get a key at <https://aistudio.google.com/apikey> (1500 req/day free tier). |
   | `Memory database path` | no       | Defaults to `~/.rein/memories.db`. Override only if you maintain multiple memory stores. |
   | `Supermemory API Key`  | no       | Optional cross-validation source. Leave blank to skip Supermemory hybrid search. |

5. **Click Install.** Claude Desktop will spawn `rein serve` on the next
   conversation. ~40 `rein_*` tools appear in the tool list.

### Verifying the install

- **Tool count**: in a new chat, ask Claude to list rein tools. Expect
  `rein_recall`, `rein_store`, `rein_stats`, plus 37 others.
- **Process check**: `ps aux | grep "rein serve"` should show one process.
- **Logs**: `~/Library/Logs/Claude/mcp-server-rein.log`. Tail it with
  `tail -F` while exercising the extension.

### Upgrading

Download the new `.mcpb`, clear quarantine, double-click. Claude Desktop
replaces the existing extension in place; your `user_config` values are
preserved unless you reset them in `Settings → Extensions → rein`.

### Uninstalling

`Settings → Extensions → rein → Disable` (keeps config) or `Remove`
(deletes config). The SQLite database at `~/.rein/memories.db` is **not**
deleted — remove it manually if you want a clean slate:

```bash
rm -rf ~/.rein/
```

### Troubleshooting

| Symptom | Likely cause | Fix |
| ------- | ------------ | --- |
| "rein cannot be opened because the developer cannot be verified" | Build is unsigned | `xattr -d com.apple.quarantine` (step 2) or `Settings → Privacy & Security → Open Anyway` |
| Install dialog never appears after double-click | Claude Desktop < 1.0 | Update Claude Desktop. `Help → About Claude` shows the version. |
| Tools not appearing in chat | `GEMINI_API_KEY` unset or wrong | Check `mcp-server-rein.log` for `gemini api key not set` or HTTP 401. |
| `unable to open database` on first run | Sandbox can't write `~/.rein/` | Set `Memory database path` explicitly in `user_config` to a path inside Claude Desktop's data directory. |
| High memory or CPU after months of use | Memories DB grew | Run `rein gc` from a terminal install (or via the MCP `rein_gc` tool). |
| `cargo install` fails with `inlining failed in call to 'always_inline' 'vdotq_s32'` (or similar SIMD intrinsic name) on aarch64 Linux | `cargo install --git --tag` re-resolved dependencies and pulled a newer `usearch`/`numkong` requiring GCC 13+ / clang 17+ | Add `--locked` to the install command (see [Remote Install (Pinned Tag)](#remote-install-pinned-tag)). |

### Cowork, claude.ai, and mobile (remote MCP)

This DXT path enables rein in Claude Desktop's **Chat** tab only. It does
**not** make rein available in **Cowork** (the agentic-work tab in Claude
Desktop), **claude.ai** web, or the **Claude mobile** apps. Those clients
route MCP traffic through Anthropic's cloud rather than local stdio, so
they need a public HTTPS endpoint they can reach. See
[02b-remote-mcp-deployment.md](02b-remote-mcp-deployment.md) for the full
remote-MCP deployment guide (Cloudflare Tunnel / Tailscale Funnel / Caddy +
Let's Encrypt / ngrok recipes plus the Claude UI configuration flow).

### Other platforms

The current DXT ships only macOS Apple Silicon binaries. Intel Mac, Linux,
and Windows users have two alternatives:

1. **Claude Code plugin marketplace** — see the project README's
   [Claude Code (plugin marketplace)](../../README.md#claude-code-plugin-marketplace) section. Requires
   `cargo install --git https://github.com/lyr1cs/rein --tag v0.37.0 --locked rein` separately.
2. **Manual MCP entry** — edit
   `~/Library/Application Support/Claude/claude_desktop_config.json`:

   ```json
   {
     "mcpServers": {
       "rein": {
         "command": "/Users/<you>/.cargo/bin/rein",
         "args": ["serve"],
         "env": { "GEMINI_API_KEY": "..." }
       }
     }
   }
   ```

   Use the **absolute path** because Claude Desktop does not inherit shell
   `PATH`. With v1.5.0 you can instead run `rein keys set GEMINI_API_KEY` once
   and drop the `env` block: every `rein serve` started by any host reads the
   same `~/.rein/secrets.env`.

For maintainers building the `.mcpb` artifact, see
[docs/guides/dxt-build.md](../guides/dxt-build.md).

## Troubleshooting And Debugging

Work through these in order; each step rules out one layer.

1. **The binary runs.** `rein --version` prints a version. `type -a rein`
   lists every `rein` on your `PATH`, first one wins. If you have more than one (for example
   `~/.cargo/bin/rein` and `~/.local/bin/rein`), the client may be starting a
   different one; use an absolute path in its config.
2. **Store and providers are healthy.** `rein doctor` checks the database,
   indexes, queues and provider keys. `rein doctor --network` also sends one
   real embedding request, which catches a wrong or expired API key.
   `rein doctor --json` gives the same report for scripts and agents, and
   `rein doctor --fix` applies the safe local repairs it lists (side-index
   rebuilds, queue repair).
3. **The MCP server answers.** This sends the MCP `initialize` request by
   hand; a JSON line with `"serverInfo"` means stdio MCP works:

   ```bash
   printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"probe","version":"0"}}}' \
     | REIN_LOG=warn rein serve 2>/dev/null | head -c 200
   ```

4. **The client points at it.** `rein doctor` reports, under `mcp_clients`,
   which client configs have a `rein` entry, which do not, and any entry
   whose command does not exist (Codex has its own `codex_mcp`
   check). `rein init --list` shows which clients it detects (`--json` adds
   why, in `detected_by`). Then
   fully quit and reopen the client: most clients only read MCP config at
   startup.
5. **The client uses the current binary.** After an upgrade, `rein serve`
   processes started by long-running clients keep running the old build until
   the client restarts. On macOS, `lsof -c rein | grep txt` shows the file
   each running `rein` was started from.
6. **Read the logs.** In stdio mode rein logs to stderr, which the client
   captures: Claude Code shows it in `/mcp`, Claude Desktop writes
   `~/Library/Logs/Claude/mcp-server-rein.log`, and Cursor / Grok Build, VS
   Code and Windsurf show it in their MCP output panel. Set `REIN_LOG=debug` in
   the server's `env` block for more detail. For HTTP mode run
   `REIN_LOG=debug rein serve --sse` in a terminal.

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `spawn rein ENOENT`, "command not found", server shows as failed | Client cannot find `rein` on its `PATH`, or the binary moved | `rein doctor` (`mcp_clients`) names the entry; use the absolute path from `command -v rein` |
| Store works but recall misses obvious matches, or `rein doctor` warns about the provider | No API key for embeddings, or the key is rejected | `rein providers show embedding` names the key that surface uses; `rein keys set <that key>`, then `rein doctor --network` |
| Changes to config have no effect | Client was not restarted | Quit the client completely and reopen it |
| A client you use is `not installed` in `rein init --list` | None of its signals matched (custom install location) | Add the entry by hand from the table above |
| A client shows `installed, start it once first` | Its settings file does not exist yet | Start the app once, then run `rein init` again |
| `config unreadable`, or `Failed to configure` | Config file is not valid JSON/TOML | Fix the syntax (a `.bak` copy is kept next to it) and run again |
| New features missing after upgrading | Client still runs the old `rein serve` | Restart the client (step 5) |

The [Diagnostics](06-operations.md#diagnostics) chapter describes `rein doctor`
and its output format.

## HTTP, SSE, And GUI

Start stdio MCP for local MCP clients:

```bash
rein serve
```

Start HTTP/SSE MCP:

```bash
export REIN_HTTP_TOKEN="change-this-token"
rein serve --sse
```

Start the GUI in the foreground:

```bash
export REIN_HTTP_TOKEN="change-this-token"
rein serve --gui
```

Manage the GUI as a background service:

```bash
export REIN_HTTP_TOKEN="change-this-token"
rein gui on
rein dashboard
rein gui off
```

HTTP/SSE and GUI API routes require `REIN_HTTP_TOKEN` unless you explicitly set
`[server].auth = "public"` or `"loopback_only"` on a loopback bind. The other
two policies are `"bearer_required"` (token required) and `"oauth"` (built-in
OAuth provider). Wildcard binds also require either a bearer token or explicit
`allowed_hosts`. (v0.35.0 removed the legacy
`[server].allow_unauthenticated_loopback` bool; older configs that still set
it are migrated automatically to the equivalent `auth = "public"` /
`"bearer_required"` at TOML load time.)
`"public"` with a `public_url` / `allowed_hosts` set is read-only over REST
(GUI feedback included); use `"oauth"` or `"bearer_required"` when the GUI
must write.

## Proxy

The proxy transparently forwards LLM traffic and records eligible responses; it
does not inject memories into requests.

Start it in the foreground:

```bash
export REIN_PROXY_TOKEN="change-this-token"
rein serve --proxy
```

Or manage it as a background service:

```bash
export REIN_PROXY_TOKEN="change-this-token"
rein proxy on
rein dashboard
rein proxy off
```

Proxy clients should send `x-rein-token` from `REIN_PROXY_TOKEN`. Proxy startup
also accepts `REIN_HTTP_TOKEN` as a fallback, but setting a distinct proxy token
keeps HTTP and proxy credentials easier to rotate independently.

Tokenless loopback use requires an explicit `[proxy].auth = "public"` opt-in
(honored only on loopback binds). (v1.2.0 removed the legacy
`[proxy].allow_unauthenticated_loopback` bool; older configs that still set it
are migrated automatically at TOML load time, mirroring the v0.35.0 `[server]`
migration.)

`rein init --proxy` can generate shell helpers and Codex provider overrides for
common proxy flows. Generated Codex proxy examples use `env_http_headers` so the
token is read from `REIN_PROXY_TOKEN` at invocation time.

## Environment Variables

| Variable | Purpose |
| --- | --- |
| `REIN_DB` | Override the SQLite database path. |
| `GEMINI_API_KEY` | Google embedding and LLM API key. |
| `OPENAI_API_KEY`, `PERPLEXITY_API_KEY`, … | Vendor keys; `rein providers vendors` lists the variable each preset reads, `api_key_env` overrides it. |
| `REIN_SECRETS_FILE` | Override the key file path (default `~/.rein/secrets.env`). The file is read on every config load, after the process environment, so an exported variable always wins. The file must be mode `600`. |
| `SUPERMEMORY_CC_API_KEY` | Supermemory API key. |
| `REIN_HTTP_TOKEN` | Bearer token for HTTP/SSE, GUI APIs, and Docker. |
| `REIN_SSE_BIND` | Override HTTP/SSE bind address. |
| `REIN_SSE_PORT` | Override HTTP/SSE port. |
| `REIN_PROXY_TOKEN` | Proxy bearer token for `x-rein-token`. |
| `REIN_PROXY_BIND` | Override proxy bind address. |
| `REIN_PROXY_PORT` | Override proxy port. |
| `REIN_ASYNC_MEMORY_PROVIDER` | Override async memory worker provider. |
| `REIN_EVAL_GATE_ROOT` | Absolute eval-gate artifact root for A12 recall-fusion calibration on installed daemons outside a source checkout. Relative paths fail closed. |
| `REIN_INSTALL_GUI` | Set to `0` to skip GUI build in `scripts/install.sh`. |
| `REIN_LOG` | Set Rust tracing level, such as `info` or `debug`. |

## Validation Smoke Tests

Validate client auto-configuration without writing:

```bash
rein init --dry-run
```

Run diagnostics:

```bash
rein doctor
```

Check services and store metrics:

```bash
rein dashboard
```

Store and recall a memory:

```bash
rein store --topic install-smoke --content "Rein install smoke test" --importance low --keywords smoke,install
rein recall "install smoke" --topic install-smoke --limit 5
```

For HTTP/SSE or GUI deployments, include the bearer token in API clients:

```bash
curl -H "Authorization: Bearer $REIN_HTTP_TOKEN" http://127.0.0.1:8680/api/version
```

For proxy deployments, smoke the metrics endpoint after startup:

```bash
curl -H "x-rein-token: $REIN_PROXY_TOKEN" http://127.0.0.1:8690/rein/metrics
```

## Auth Notes

Stdio MCP does not use HTTP bearer auth because it communicates over the local
process transport. HTTP/SSE, GUI API routes, Docker, and proxy deployments are
token-protected by default. Unauthenticated loopback is an explicit local-only
configuration choice, not the default.
