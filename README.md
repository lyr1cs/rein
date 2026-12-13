# rein

> Local-first, self-adaptive memory for AI agents, shared by every MCP client you use.

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">中文</a>
</p>

<p align="center">
  <img src="docs/assets/readme/hero.webp" alt="Illustration: many agents contributing memories to one shared, linked store" width="100%">
</p>

Each new agent session starts without the context of earlier ones, and what one agent learned is not visible to another. rein stores facts, decisions, preferences and session outcomes in one local database and lets any connected agent recall them later.

rein is a single Rust binary. It runs as an MCP server (40 tools), a CLI, a REST API, a web GUI, a set of agent hooks and a record-only proxy, all reading and writing one SQLite file on your machine. It is self-adaptive: ranking weights, decay curves, dedup thresholds and tier boundaries are learned from how memories are actually used, instead of being fixed by hand.

**Current release: [`v1.6.0`](https://github.com/lyr1cs/rein/releases/tag/v1.6.0)** (2026-12-13): machines can upload their long-term memories to a hub you run yourself ([hub sync](#7-hub-sync-on-a-server-you-run)), plus fixes from a whole-codebase review. The database moves to schema 8 on first open and 1.5.x can no longer open it afterwards, so back up `~/.rein` before upgrading. Building from source needs Rust 1.89 or newer. See [CHANGELOG.md](CHANGELOG.md) for what changed in each release and [docs/release-history.md](docs/release-history.md) for the long-form release notes that used to live here.

## Contents

- [How rein works](#how-rein-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [The web GUI](#the-web-gui)
- [Everyday commands](#everyday-commands)
- [Configuration](#configuration)
- [Agent integrations](#agent-integrations)
- [Performance and cost](#performance-and-cost)
- [Documentation](#documentation)
- [License](#license)

## How rein works

rein has six main parts: ingestion, recall, a shared store for all clients, cross-validation with a knowledge graph, self-adaptive maintenance, and local-first security.

### 1. Storing memories

<p align="center">
  <img src="docs/assets/readme/store.webp" alt="Illustration: storing a memory" width="85%">
</p>

Memories arrive three ways: an agent calls `rein_store`, agent hooks (Claude Code, Codex) capture tool output and session ends, or the record-only proxy watches model traffic. Hooks do a quick local pattern pass and queue the rest; a background worker does the LLM extraction later, so the agent is not kept waiting.

Before anything is written, rein checks whether it already knows it:

- **Admission scoring** weighs LLM confidence, novelty, memory type and recency, so noise stays out.
- **Dedup** compares new text with existing memories (lexical similarity, then embeddings in the slow channel). Chinese, Japanese and Korean text is segmented with `jieba-rs` plus character bigrams.
- **Nothing is thrown away.** When two memories merge, the loser becomes an evidence record under the surviving canonical memory, and every merge decision is written to an append-only ledger (`rein dedup-log`).
- Sessions also produce **concepts, links and an episode** in the knowledge graph.

Learn more: [Mechanism → Ingestion](docs/manual/03-mechanism.md#ingestion-lifecycle), [Storage, canonical and evidence model](docs/manual/03-mechanism.md#storage-canonical-and-evidence-model), [Deduplication](docs/manual/05-algorithms.md#deduplication).

### 2. Recall

<p align="center">
  <img src="docs/assets/readme/recall.webp" alt="Illustration: recalling a stored memory" width="85%">
</p>

A query first goes through a rule-based classifier (no LLM call) that picks one of six strategies: episodic, temporal, preference, exact keyword, semantic or exploratory. Then three channels search in parallel:

1. **Full text**: Tantivy BM25, with SQLite FTS5 as fallback.
2. **Vectors**: an HNSW index over cached embeddings.
3. **Knowledge graph**: concept search plus graph expansion along linked concepts.

Results are fused (RRF or convex combination, with weights learned from feedback), weighted by memory strength, reranked, and collapsed so you get one canonical memory with an `evidence_preview` instead of five near-copies. Query expansion and an LLM reranker are optional. `rein_recall` also accepts a time range (`from` / `to`) and can return a short written synthesis (`synthesize=true`).

<details>
<summary>Recall pipeline diagram</summary>

```mermaid
flowchart TD
    Q[Query] --> CL[Query classifier\n6 strategies · rule-based · 0 LLM calls]
    CL -->|strategy + alpha| EX[Query expansion\noptional · 2-3 variants]
    EX --> P1[Channel 1: Tantivy BM25]
    EX --> P2[Channel 2: HNSW vector]
    EX --> P3[Channel 3: KG FTS + BFS]
    P1 --> FU[RRF / CC fusion\nlearned alpha]
    P2 --> FU
    P3 --> FU
    FU --> TF[Tier filter\ncold excluded for non-exploratory queries]
    TF --> SW[Strength weighting\nper-cluster survival curve]
    SW --> RF[Multi-feature rerank\nlearned weights]
    RF -->|optional| LR[LLM reranker]
    RF --> CC[Canonical-first collapse\nevidence_preview attached]
    LR --> CC
    CC --> CV[Cross-validate\nSupermemory + auto-memory files]
    CV --> RES[Results with confidence]
```

</details>

Learn more: [Recall lifecycle](docs/manual/03-mechanism.md#recall-lifecycle), [Algorithms → Recall pipeline](docs/manual/05-algorithms.md#recall-pipeline), [Query classification](docs/manual/05-algorithms.md#query-classification).

### 3. Sharing memories across agents

<p align="center">
  <img src="docs/assets/readme/share.webp" alt="Illustration: passing a memory from one agent to another" width="85%">
</p>

There is one store, and every client reads the same one. Something Claude Code learned is there when you open Codex, Cursor or Claude Desktop.

- `rein init` detects which of ten MCP clients are installed and adds rein to the ones you pick: Claude Code, Claude Desktop, Cursor / Grok Build (desktop and terminal), Windsurf, VS Code (Copilot), Gemini CLI, Antigravity, Codex and OpenCode.
- Local clients talk to `rein serve` over stdio. Cloud-routed clients (Claude Cowork, claude.ai, the mobile apps) reach the same store through the Streamable HTTP endpoint at `/mcp`. See [Install via Remote MCP](#remote-mcp-cowork-claudeai-mobile).
- Agents that only allow a base-URL override can still feed rein through the record-only [proxy](#record-only-proxy).

### 4. Cross-validation and the knowledge graph

<p align="center">
  <img src="docs/assets/readme/crossvalidate.webp" alt="Illustration: several sources checking and linking memories" width="85%">
</p>

A memory seen in more than one place is worth more than one seen once. rein can compare its local results with hook-extracted memories, Claude Code auto-memory files and Supermemory, and it reports a confidence that rises with the number of agreeing sources.

Memories are also connected. The **temporal knowledge graph** groups concepts into memoirs, links them with nine relation types (`part_of`, `depends_on`, `related_to`, `contradicts`, `refines`, `alternative_to`, `caused_by`, `instance_of`, `superseded_by`) and records when things changed:

- every concept edit keeps a revision (`rein_concept_history`);
- each session becomes an episode node (`rein_timeline`);
- links carry `valid_from` / `valid_until`, and expired links are skipped during traversal;
- a definition that contradicts the old one expires the old links.

So questions like "what changed last week?" or "what did I know about Y before March?" have real answers.

Learn more: [Knowledge graph retrieval](docs/manual/05-algorithms.md#knowledge-graph-retrieval), [MCP tools](docs/reference/mcp-tools.md).

### 5. Self-adaptive maintenance

<p align="center">
  <img src="docs/assets/readme/adapt.webp" alt="Illustration: maintaining and merging stored memories" width="85%">
</p>

rein's design rule is to avoid hand-tuned constants. Bootstrap defaults exist for a cold start, and a slow background channel replaces them with values learned from your own data:

| Module | What it learns |
|---|---|
| **M1** event sourcing | The foundation: an append-only log of recall, store and feedback events |
| **M2** fusion weights | How much to trust text vs. vectors, globally, per query type and per cluster, by replaying past recalls |
| **M3** survival decay | How fast memories stop being useful, as Kaplan-Meier curves per semantic cluster |
| **M4** clustering | Semantic neighbourhoods (pure-Rust HDBSCAN) that the other modules learn within |
| **M5** tiering | Hot / warm / cold boundaries; cold memories move to an archive |
| **M6 / A1** dedup thresholds | Per-cluster similarity cutoffs for merging |

Critical memories never decay; frequently used ones decay more slowly; short-term memories are promoted to long-term when their cluster's survival curve says so. Explicit feedback (`rein_feedback`, GUI thumbs) and an optional LLM judge feed the same loop. Newer learned recall-fusion parameters (the ARS / A12 policy) run in shadow mode and stay fail-closed until live evidence passes a release gate.

Learn more: [Adaptive slow channel](docs/manual/03-mechanism.md#adaptive-slow-channel), [Decay and survival](docs/manual/05-algorithms.md#decay-and-survival), [Adaptive learning](docs/manual/05-algorithms.md#adaptive-learning).

### 6. Local-first storage and security

<p align="center">
  <img src="docs/assets/readme/ward.webp" alt="Illustration: a protected local store that admits trusted clients only" width="85%">
</p>

Your memories stay on your machine. rein needs no GPU and runs no local model by default; the only network calls go to the embedding and LLM providers you configure, plus Supermemory if you enable cross-validation with it.

- The HTTP server binds to `127.0.0.1` by default, and exposure is governed by an explicit `[server].auth` policy: `loopback_only` (default), `bearer_required` (owner token), `oauth` (built-in OAuth 2.0 provider with PKCE and dynamic client registration, for remote MCP) or `public`. Unknown `Host` headers are rejected unless listed in `allowed_hosts`.
- API keys can live in `~/.rein/secrets.env` (mode 600, managed with `rein keys`) instead of shell profiles or plain config. Every status surface shows them masked.
- The proxy forwards requests unmodified and never logs auth headers.

Learn more: [Security](docs/manual/07-security.md), [Remote MCP deployment](docs/manual/02b-remote-mcp-deployment.md).

### 7. Hub sync on a server you run

<p align="center">
  <img src="docs/assets/readme/hub.webp" alt="Illustration: memories travelling from distant homes to one lone, lit tower above the clouds" width="85%">
</p>

New in v1.6.0, and off by default. If you use rein on more than one machine, each one can upload its long-term memories to a **hub**: another rein database, on a server you run yourself. Nothing goes to a third-party service.

- On the server, `rein hub server enable` makes a new, empty database a hub, and `rein hub device add` issues one token per machine. The hub takes uploads at `POST /api/sync/push`, keeps one memory per text with every machine that sent it as an origin, and refuses ordinary writes. It is served only under `[server].auth = "bearer_required"` or `"oauth"`.
- On each machine, `rein hub enable --hub <url>` turns uploading on (the token goes in `REIN_HUB_TOKEN`, see `rein keys set`). Edits, replacements, deletions and forgets follow the memory to the hub; `rein hub status` and `rein doctor` show what is queued.
- A forget removes the text from the hub's database file, its full-text index, its write-ahead log and its Tantivy segments.
- This is the first step: machines upload, but recall does not read from the hub yet. Later releases add that.

Learn more: [Hub Sync](docs/manual/06-operations.md#hub-sync), [Running A Hub](docs/manual/06-operations.md#running-a-hub), [Hub device tokens](docs/manual/07-security.md).

## Installation

| Client | Recommended path |
|---|---|
| Claude Desktop **Chat** tab, macOS Apple Silicon | [One-click DXT](#claude-desktop-dxt-macos-apple-silicon) |
| Claude Code (CLI) | [Plugin marketplace](#claude-code-plugin-marketplace) |
| Claude **Cowork**, claude.ai, mobile | [Remote MCP connector](#remote-mcp-cowork-claudeai-mobile) |
| Cursor / Grok Build, Windsurf, VS Code, Gemini CLI, Antigravity, Codex, OpenCode | [From source](#from-source), then `rein init` ([per-client paths](docs/manual/02-installation.md#mcp-init)) |
| Anything else, or full control | [From source](#from-source) |

### Install with a coding agent

Paste this into Claude Code, Codex, Cursor, Gemini CLI or any other coding agent:

```text
Install rein (https://github.com/lyr1cs/rein) on this machine. Follow
https://raw.githubusercontent.com/lyr1cs/rein/master/docs/INSTALL_FOR_AGENTS.md
step by step and run the check after each step. Ask me which clients to
configure before you change any config, and never ask me to paste an API key
into the chat.
```

[docs/INSTALL_FOR_AGENTS.md](docs/INSTALL_FOR_AGENTS.md) is written for agents: install the binary, set up the model provider, list the installed clients and configure the ones you pick, then verify. The same file covers debugging an existing install. For doing it by hand, see [Troubleshooting and debugging](docs/manual/02-installation.md#troubleshooting-and-debugging) when something is not working.

You need an API key for embeddings and LLM features. Google Gemini is the default (it has a free tier); any of 26 OpenAI-compatible vendors works too, see [Configuration](#configuration).

<a id="install-on-claude-desktop-dxt--macos-apple-silicon"></a>

### Claude Desktop (DXT, macOS Apple Silicon)

One-click install, no Rust toolchain.

1. Download [`rein-v1.6.0.mcpb`](https://github.com/lyr1cs/rein/releases/download/v1.6.0/rein-v1.6.0.mcpb).
2. Clear the macOS quarantine flag once (the build is unsigned):

   ```bash
   xattr -d com.apple.quarantine ~/Downloads/rein-v1.6.0.mcpb
   ```

3. Double-click the file. Claude Desktop opens its install dialog.
4. Enter your Gemini API key. Leave the database path and Supermemory key blank for the defaults.
5. Click **Install**. The `rein_*` tools appear in your next chat.

Upgrade, uninstall and troubleshooting: [docs/manual/02-installation.md → Claude Desktop](docs/manual/02-installation.md#claude-desktop-one-click-via-dxt). Maintainers: [docs/guides/dxt-build.md](docs/guides/dxt-build.md). The bundle is macOS Apple Silicon only; on other platforms use the plugin marketplace or a source install.

<a id="install-via-claude-code-plugin-marketplace"></a>

### Claude Code (plugin marketplace)

```text
/plugin marketplace add lyr1cs/rein
/plugin install rein@rein
```

The plugin registers the MCP server entry. You still need the `rein` binary on your `PATH`:

```bash
# Pinned release (recommended)
cargo install --git https://github.com/lyr1cs/rein --tag v1.6.0 --locked rein

# Latest master
cargo install --git https://github.com/lyr1cs/rein --locked rein
```

> **Keep `--locked`.** Without it Cargo ignores the committed `Cargo.lock` and may pull dependency versions that need a newer toolchain than yours. This command builds the binary without the GUI; for the built-in OAuth flow (whose approval pages live in the GUI) use the GUI source install described in [Recipe E](docs/manual/02b-remote-mcp-deployment.md#recipe-e-built-in-oauth-provider-recommended-for-v030).

Then set `GEMINI_API_KEY`, or store it with `rein keys set GEMINI_API_KEY`.

<a id="install-via-remote-mcp-cowork-claudeai-mobile"></a>

### Remote MCP (Cowork, claude.ai, mobile)

Claude Cowork, claude.ai and the Claude mobile apps send MCP traffic through Anthropic's cloud, so they need a public HTTPS URL; the DXT and plugin paths do not apply. rein serves Streamable HTTP at `/mcp`. In short:

1. Pick an auth policy in `~/.rein/config.toml`: `[server].auth = "oauth"` (recommended), `"bearer_required"` with `REIN_HTTP_TOKEN`, or `"public"` behind a non-discoverable hostname.
2. Add your public hostname to `[server].allowed_hosts`, for example `allowed_hosts = ["rein.example.com"]`. Without it rein answers `403 Host header is not allowed`.
3. Start the listener with `rein serve --sse` (default `127.0.0.1:8680/mcp`).
4. Expose it with Cloudflare Quick Tunnel (`cloudflared tunnel --url http://localhost:8680`, no account needed), ngrok, Tailscale Funnel, a Cloudflare Tunnel on your own domain, or Caddy / nginx.
5. In Claude: **Customize → Connectors → + → Add custom connector**, and paste `https://<your-host>/mcp`.

Sessions survive idle gaps and `rein serve` restarts (since v1.4.2). Custom connectors need a Pro, Max, Team or Enterprise plan. Step-by-step recipes for every tunnel and auth option: [docs/manual/02b-remote-mcp-deployment.md](docs/manual/02b-remote-mcp-deployment.md).

### From source

Requires Rust 1.89+ (and Node.js + npm for the GUI).

```bash
git clone https://github.com/lyr1cs/rein.git
cd rein

# CLI + MCP server only
cargo install --path crates/rein --locked

# With the Neural Wiki GUI (recommended)
cd crates/rein/gui && npm ci && npm run build && cd ../../..
cargo install --path crates/rein --locked --features gui
```

Or run `./scripts/install.sh`, which builds the GUI when `npm` is available (`REIN_INSTALL_GUI=0` for CLI only). Docker, Docker Compose and smoke tests: [docs/manual/02-installation.md](docs/manual/02-installation.md).

## Quick start

```bash
# 1. Give rein an API key (or: export GEMINI_API_KEY=...)
rein keys set GEMINI_API_KEY

# 2. Pick which installed coding agents get rein (asks first; --list to just look)
rein init

# 3. Check that everything is wired up
rein doctor
```

Client selection was added in v1.5.6. With v1.5.5 or older (`rein init --help` has no `--list`), plain `rein init` configures every client it finds without asking, Codex hooks included: run `rein init --dry-run` first, or add entries by hand ([agent install guide](docs/INSTALL_FOR_AGENTS.md#step-4-connect-mcp-clients)).

Restart each configured app afterwards; most read MCP config only at startup. `rein doctor` lists which clients have rein configured and flags entries whose command no longer exists.

Your MCP client starts `rein serve` itself. To try it by hand:

```bash
rein store -t debug -c "OOM in the worker was the connection pool size" -I high
rein recall "connection pool"
```

## The web GUI

rein ships a web dashboard, the Neural Wiki, inside the binary. Build with `--features gui`, run `rein gui on` (or `rein serve --gui`), and open <http://localhost:8680>. The screenshots below come from a demo store seeded with notes about a made-up invoicing app (English and Chinese); none of it is real data.

<table>
  <tr>
    <td width="50%"><img src="docs/assets/readme/gui-dashboard.webp" alt="Dashboard page: activity chart, memory, concept and topic counts, AI key status and recent memories"><br><b>Dashboard.</b> Activity over time, store totals, which AI keys are in use, and the newest memories.</td>
    <td width="50%"><img src="docs/assets/readme/gui-memories.webp" alt="Memories page: a grid of memory cards with tier badges, topics and importance, plus search and tier filters"><br><b>Memories.</b> Search and filter by topic or tier (hot / warm / cold); open a card to see its evidence.</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/readme/gui-brain.webp" alt="Brain View page: a force-directed graph of memories and concepts with a time slider"><br><b>Brain View.</b> Every memory and concept as a graph, coloured by tier, with a time slider.</td>
    <td width="50%"><img src="docs/assets/readme/gui-timeline.webp" alt="Timeline page: a session episode card followed by the memories created in it"><br><b>Timeline.</b> Sessions (episodes) and the memories they produced, in date order.</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/readme/gui-graph.webp" alt="Knowledge Graph page: concepts of a project linked by relations such as part_of and depends_on, with an inspection panel for one concept"><br><b>Knowledge Graph.</b> One memoir's concepts and typed links; click a concept to see its definition, revision and neighbours.</td>
    <td width="50%"><img src="docs/assets/readme/gui-providers.webp" alt="AI Keys page: a flow diagram of the AI roles rein uses, each with its provider and model"><br><b>AI Keys.</b> Which provider and model each AI role uses (writing memories, embeddings, query rewriting, summaries, grading), with keys masked.</td>
  </tr>
</table>

Other pages: Adaptive Engine (learned weights, tiers, survival curves), Artifacts, Provenance, Synthesis Lab, Connectors and Settings. Page reference and GUI auth: [Integrations → Neural Wiki GUI](docs/manual/integrations.md#neural-wiki-gui).

## Everyday commands

| Command | What it does |
|---|---|
| `rein store` / `recall` / `update` / `forget` | Write, search, edit and delete memories |
| `rein recent`, `topics`, `stats`, `health` | Look around the store |
| `rein canonicals`, `evidence <id>`, `dedup-log` | See canonical memories, the evidence behind them, and merge history |
| `rein cleanup [topic \| --all] [--dry-run]` | Consolidate topic variants, dedup, then refresh adaptive state; never hard-deletes |
| `rein gc`, `organize`, `consolidate`, `dedup` | Individual maintenance passes |
| `rein init`, `doctor`, `config`, `status` | Set up clients, diagnose, show configuration and service status |
| `rein providers …`, `keys …` | Choose model vendors per surface and manage API keys |
| `rein gui on/off`, `proxy on/off` | Run the GUI or the proxy in the background |
| `rein serve [--sse] [--gui] [--proxy]` | Run the MCP server (stdio by default) |

More commands: [docs/reference/cli.md](docs/reference/cli.md); exact flags: `rein <command> --help`. All 40 MCP tools: [docs/reference/mcp-tools.md](docs/reference/mcp-tools.md). REST API: [docs/reference/rest-api.md](docs/reference/rest-api.md).

## Configuration

Settings are resolved in this order (first wins): environment variables, then the TOML file (`$REIN_CONFIG`, otherwise the first of `~/.rein/config.toml` and `~/.config/rein/config.toml` that exists), then built-in defaults. API keys are read from the environment, then `~/.rein/secrets.env`, then a plain `api_key` in the config file.

Common environment variables:

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Google Gemini key (default provider for embeddings and LLM features) |
| `OPENAI_API_KEY`, `PERPLEXITY_API_KEY`, … | Vendor keys; `rein providers vendors` shows which variable each vendor reads |
| `REIN_HTTP_TOKEN` | Owner bearer token for HTTP access beyond loopback |
| `REIN_DB`, `REIN_CONFIG` | Override the database or config file path |
| `REIN_LOG` | Log level (`info`, `debug`, …) |

**Providers.** Embeddings and every LLM surface (extraction, query expansion, reranking, summaries, the judge) can each use Google Gemini or one of 26 OpenAI-compatible vendor presets, including OpenAI, Anthropic, OpenRouter, DeepSeek, Mistral, Voyage and local Ollama / LM Studio / vLLM. For example:

```bash
rein providers vendors                               # what you can pick
rein providers set embedding --provider perplexity --model pplx-embed-v1-4b --dimensions 2560
rein keys set PERPLEXITY_API_KEY --stdin < key.txt
rein providers status --probe                        # call each provider once
rein warmup --reembed-all                            # needed after changing the embedding model
```

One embedding model is active per database. All config keys: [docs/reference/config.md](docs/reference/config.md). Providers, keys and model migration: [Operations → Providers and API keys](docs/manual/06-operations.md#providers-and-api-keys). Using rein behind a firewall or through an API gateway: [docs/manual/integrations.md → Endpoint override](docs/manual/integrations.md#endpoint-override).

## Agent integrations

`rein init` writes most of this for you. Full configs live in [docs/manual/integrations.md](docs/manual/integrations.md).

- **Claude Code hooks.** `PostToolUse`, `PreCompact` and `Stop` feed the async memory pipeline. `UserPromptSubmit` can inject recalled context into each prompt (`[hooks.claude] prompt_context_source = "recall"`, off by default). [Full settings](docs/manual/integrations.md#claude-code-hooks)
- **Codex CLI hooks.** Six events (session start, pre-tool, permission, post-tool, prompt, stop); the pre-tool and permission hooks only ever deny clearly destructive shell commands. [Full settings](docs/manual/integrations.md#codex-cli-hooks)
- <a id="record-only-proxy"></a>**Record-only proxy.** `rein serve --proxy` listens on `127.0.0.1:8690` and records conversations from Claude Code, Codex (API key or ChatGPT login), Cursor, Windsurf or any OpenAI-compatible client, forwarding every request unmodified. [Setup and shell aliases](docs/manual/integrations.md#record-only-proxy)
- **Other clients.** Cursor / Grok Build, Windsurf, VS Code, Gemini CLI, Antigravity and OpenCode use rein through its MCP tools only; rein ships no hooks for them yet. The proxy above can record any of them that lets you override the model base URL.
- **HTTP / SSE and the GUI.** `rein serve --sse` or `--gui` on port 8680; non-loopback binds require a token. [Details](docs/manual/integrations.md#remote-access-over-httpsse)

## Performance and cost

| Metric | Target |
|---|---|
| BM25, HNSW, FTS5 and cached-vector search | < 1 ms |
| Vector search with an embedding API call | < 300 ms |
| Store with dedup | < 5 ms |
| Memory footprint | 2-5 MB |
| Release binary | ~13 MB (CLI), ~16 MB (with GUI) |

With Gemini's free tier for embeddings and local SQLite storage, typical personal use costs nothing; at scale it stays under $0.03 a month. Supermemory is optional.

## Documentation

| If you want to… | Read |
|---|---|
| Understand the whole system | [Manual](docs/manual/README.md): overview, mechanism, architecture, algorithms |
| See every feature, default and diagram in one place | [Feature reference](docs/manual/feature-reference.md) |
| Run and maintain a store | [Operations](docs/manual/06-operations.md) |
| Expose rein remotely | [Remote MCP deployment](docs/manual/02b-remote-mcp-deployment.md), [Security](docs/manual/07-security.md) |
| Wire up hooks, the proxy or the GUI | [Integrations](docs/manual/integrations.md) |
| Look something up | [CLI](docs/reference/cli.md) · [MCP tools](docs/reference/mcp-tools.md) · [REST](docs/reference/rest-api.md) · [Config](docs/reference/config.md) |
| See what changed | [CHANGELOG](CHANGELOG.md) · [Release history](docs/release-history.md) · [GitHub Releases](https://github.com/lyr1cs/rein/releases) |
| Contribute | [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md) |

## License

Copyright (C) 2026 lyr1cs. Licensed under **AGPL-3.0-or-later**; see [LICENSE](LICENSE).

rein is a server (MCP / REST / GUI). Under AGPL §13, if you run a modified version of rein as a network service that other people use, you must offer those users the modified source. Personal self-hosting, internal deployment inside your organization, and tools that talk to rein through its public API (Claude Code, Cursor, IDE plugins and so on) are not affected.

For a non-AGPL commercial license, open an issue: the copyright holder can dual-license.
