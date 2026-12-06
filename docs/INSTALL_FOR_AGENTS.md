# Installing rein: instructions for coding agents

This file is written for an AI coding agent (Claude Code, Codex, Cursor / Grok
Build, Antigravity, Gemini CLI, OpenCode, …) that a user has asked to install
or debug rein. Humans can follow it too; the shorter human guide is the
[README](../README.md#installation).

Run the steps in order. Each step has a check; do not go on until it passes.
If a check fails, follow its "If it fails" line, and if that does not help,
stop and report the exact command and output to the user.

## Rules

- **Never handle the user's API key yourself.** Do not ask for it in chat, do
  not put it in a command line, a config file or a commit. Ask the user to run
  `rein keys set GEMINI_API_KEY` in their own terminal (it prompts with hidden
  input). In Claude Code they can type `! rein keys set GEMINI_API_KEY`.
- **Do not delete or overwrite** `~/.rein/` (the user's memory database) or
  existing client config files. `rein init` only adds a `rein` entry and keeps
  a `.bak` copy.
- **Ask before** installing a Rust toolchain, configuring a client with
  `rein init --only …` (it edits that client's config) or restarting the
  user's apps.
- Prefer `rein doctor --json` over parsing human output.

## Step 1: Is rein already installed?

```bash
type -a rein          # every rein on PATH, in lookup order
rein --version
```

- Prints nothing: go to step 2.
- Older than 1.5.0: the `rein keys` and `rein providers` commands used below
  do not exist yet. Ask the user before upgrading (step 2 with `--force`).
- 1.5.0 or newer: skip to step 3.
- More than one path listed (for example both `~/.cargo/bin/rein` and
  `~/.local/bin/rein`): tell the user, and use the absolute path of the one
  they want in every client config from here on.

## Step 2: Install the binary

Needs Rust 1.89 or newer (`cargo --version`). If Cargo is missing, ask the
user before installing it from <https://rustup.rs>.

Install a tagged release. Find the newest tag first, then install that tag
(`v1.5.5` below is only an example):

```bash
git ls-remote --tags --refs https://github.com/lyr1cs/rein 'v*' \
  | sed 's#.*/##' | sort -V | tail -1

# CLI + MCP server (no web GUI); add --force to upgrade an existing install
cargo install --git https://github.com/lyr1cs/rein --tag v1.5.5 --locked rein
```

Always keep `--locked`. Leaving out `--tag` builds the unreleased `master`
branch; only do that if the user asks for a development build. For the web
GUI, clone the repo at the tag and run `./scripts/install.sh` instead (needs
Node.js + npm).

**Check:** `rein --version` prints a version.
**If it fails:** if the build stopped on a C/SIMD compile error, the toolchain
is too old or `--locked` was dropped. If the build succeeded but `rein` is not
found, `~/.cargo/bin` is not on `PATH`; use the absolute path
`~/.cargo/bin/rein`.

## Step 3: Model provider and API key

Ask the user which of these they want:

- **Gemini (default, free tier).** Nothing to configure. The key is
  `GEMINI_API_KEY`.
- **Another vendor.** `rein providers vendors` lists the 26 presets, whether
  each one offers chat and/or embeddings, and its key variable. Pick a vendor
  with `emb = yes` for the `embedding` surface and `chat = yes` for `llm`.
  Always pass `--model` with a model name the user confirms from the vendor's
  own model list; without it the surface has no usable model. For example:

  ```bash
  # Embedding: also set the vector size the model returns
  rein providers set embedding --provider openai --model text-embedding-3-small --dimensions 1536
  # Shared LLM, then let extraction and query expansion follow it
  rein providers set llm --provider openai --model <chat-model-the-user-picks>
  rein providers set extract --provider inherit
  rein providers set query_expansion --provider inherit
  ```

  Then run `rein providers status` and check that **every** surface marked
  `ready` resolves to the chosen vendor; any surface still showing `google`
  needs `--provider inherit` or its own `set`. If the user already has
  memories, changing the embedding model needs a re-embed: follow the `next:`
  line the command prints.
- **No key.** Store and full-text recall work without any key; vector search
  and LLM features stay off. Skip the rest of this step.

Then check the key:

```bash
rein providers status
rein keys list
```

- The key the chosen provider needs is listed as set: continue.
- Not set: ask the user to run `rein keys set <KEY_NAME>` themselves (see
  Rules) and wait for them to confirm.

**Check (skip for no-key installs):** `rein keys probe` reports the key as
working.

## Step 4: Connect MCP clients

First check whether this binary has client selection (added after v1.5.5):

```bash
rein init --help | grep -q -- '--list' && echo selectable || echo legacy
```

**`legacy`:** do not run `rein init` (it configures every client it finds
without asking). Skip to the "Manual entries" table below and add
the entries the user picked by hand.

**`selectable`:** list what is installed, ask the user which clients to
configure, then configure exactly those:

```bash
rein init --list --json          # one object per client: id, state, config_path, command, hooks, detected_by, note
rein init --dry-run --only <ids> # show the plan for the user's choice
rein init --only <ids>           # write it (add --no-hooks for MCP-only Codex)
```

Offer the clients whose `state` is `ready` or `will_create`; `configured`
ones already have rein. `needs_first_run` means the app must be started once
before rein can be added; `unreadable` means its config file must be fixed
first (the `note` field says what is wrong); `covered_by_cursor` (Grok Build)
means it already loads rein from Cursor's `mcp.json`; `not_installed` ones
are not on this machine. Ids: `claude-code`, `claude-desktop`, `cursor`, `windsurf`, `vscode`,
`gemini`, `antigravity`, `grok`, `codex`, `opencode`. Plain `rein init`
without `--only` or `--yes` writes nothing when it is not attached to a
terminal, so it is safe to call by mistake. File paths and entry formats:
[docs/manual/02-installation.md → MCP Init](manual/02-installation.md#mcp-init).

Tell the user before they approve: **for Codex, `rein init` also enables
hooks** (`"hooks": true` in the JSON; `[features].hooks` in
`~/.codex/config.toml`, six handlers in `~/.codex/hooks.json`) that capture
Codex sessions automatically, even if the MCP entry already exists. If they
want Codex as MCP-only, add `--no-hooks`.

Manual entries (for a `legacy` binary, or clients `rein init` reports as
`not_installed`). Full per-client paths and formats:
[02-installation.md → MCP Init](manual/02-installation.md#mcp-init).

| Client | Manual command or entry |
| --- | --- |
| Claude Code | `claude mcp add --scope user rein -- rein serve` |
| Antigravity (`agy`, IDE, App) | `agy mcp add rein "$(command -v rein)" serve` (writes `~/.gemini/config/mcp_config.json`) |
| Grok Build terminal UI (`grok`) | Uses `~/.cursor/mcp.json` when present; otherwise `[mcp_servers.rein]` with `command = "rein"`, `args = ["serve"]` in `~/.grok/config.toml` |
| Codex | `codex mcp add rein -- rein serve` (writes `[mcp_servers.rein]` in `~/.codex/config.toml`; MCP only, no hooks) |
| VS Code (`<app config>/Code/User/mcp.json`) | `"servers": { "rein": { "type": "stdio", "command": "/abs/path/to/rein", "args": ["serve"] } }` |
| OpenCode (`~/.config/opencode/opencode.json`) | `"mcp": { "rein": { "type": "local", "command": ["rein", "serve"], "enabled": true } }` |
| Claude Desktop, Cursor, Windsurf, Gemini CLI (`mcpServers` JSON) | `"mcpServers": { "rein": { "command": "rein", "args": ["serve"] } }` |

When adding entries by hand, write the absolute path from `command -v rein`
instead of `"rein"` for desktop apps (Claude Desktop, Cursor / Grok Build,
Windsurf, VS Code, Antigravity IDE): apps launched from the Dock often lack
the shell's `PATH`.

**Check (`selectable`):** `rein doctor --json` → the `mcp_clients` check
lists the client under "rein configured in" and reports no missing command.
(Codex is covered by the separate `codex_mcp` check.)

**Check (`legacy`):** that binary's doctor has no `mcp_clients` check.
Instead, confirm each edited file still parses and names an existing
binary, for example `python3 -m json.tool <file> >/dev/null` for JSON
configs and `ls -l "$(command -v rein)"`; step 5 then tests the server
itself.

## Step 5: Verify

```bash
rein doctor --json
```

Look at the top-level status and any check that is not `ok`. Also read the
`mcp_clients` message even when it is `ok`: "desktop apps using bare `rein`"
lists entries that fail when the app starts without the shell's `PATH`
(switch those to the absolute path). Then test the
MCP server and a store/recall round trip:

```bash
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"probe","version":"0"}}}' \
  | REIN_LOG=warn rein serve 2>/dev/null | head -c 200
```

The store/recall test uses a throwaway database, so the user's real memories
are never touched and nothing needs cleaning up:

```bash
CHECK_DIR="$(mktemp -d)"
REIN_DB="$CHECK_DIR/check.db" rein store -t install-check -c "rein install check" -I low
REIN_DB="$CHECK_DIR/check.db" rein recall "rein install check" --topic install-check
rm -rf "$CHECK_DIR"
```

**Check:** the `initialize` command prints JSON containing `"serverInfo"`, and
the recall returns the stored line.

## Step 6: Hand back to the user

Tell the user:

1. Which clients were configured, and the file for each.
2. That each of those apps must be **fully quit and reopened** before rein's
   tools appear (MCP config is read at startup). You cannot do this for them
   unless they ask.
3. That hooks (automatic capture and recall) exist only for Claude Code and
   Codex; see [docs/manual/integrations.md](manual/integrations.md). Other
   clients use rein through its MCP tools (`rein_store`, `rein_recall`).

## Debugging an existing install

Work through
[docs/manual/02-installation.md → Troubleshooting And Debugging](manual/02-installation.md#troubleshooting-and-debugging).
The short version:

| Symptom | First command |
| --- | --- |
| Client shows rein as failed / `spawn rein ENOENT` | `rein doctor --json`: the `mcp_clients` message names entries whose command is missing and, even with status `ok`, desktop apps using bare `rein`; then `type -a rein` and use the absolute path in the config |
| Tools work but recall is poor | `rein doctor --network` |
| Something is unhealthy | `rein doctor --json`; `rein doctor --fix` applies the safe repairs it lists |
| New version installed but behaviour unchanged | Client still runs the old process: restart the client; `lsof -c rein \| grep txt` shows which file each running `rein` came from |
| Need more logs | Set `"env": { "REIN_LOG": "debug" }` on the client's `rein` entry and restart it |
