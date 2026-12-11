# AGENTS.md

## Overview

rein v1.5.6 — Current released baseline. Rust single binary (**MSRV: Rust 1.89**) with a frozen 40-tool MCP surface, config schema version 4, and database schema version 8 (the v1.6.0 development line: version 5 adds `memory_provenance`, version 6 the hub outbox tables, version 7 the hub server tables, version 8 replaces the `memories_au` / `memories_ad` triggers so that they find a memory's `memories_fts` rows through the full-text index, `MEMORIES_TRIGGERS_SQL` in `store/schema.rs`; a released v1.5.6 database is at version 4, is migrated on first open, and can then no longer be opened by 1.5.x). v1.5.6 makes `rein init` selectable (`init.rs`: `detect_clients` -> `plan_selection` -> `configure_one`; flags `--list`, `--json`, `--dry-run`, `--only`, `--skip`, `--yes`, `--no-hooks`; outside a terminal it only prints the plan unless `--yes` / `--only` is given), adds Antigravity and the Grok Build CLI as clients, edits client configs in the text so comments and key order survive (one `.bak` per run), and adds the doctor `mcp_clients` check; Codex paths honour `CODEX_HOME` through `init::codex_home`. No schema or config change. v1.5.5 is a dependency security refresh with no behaviour, schema or config change: the lockfile moves to patched releases of openssl, zstd, rustls-webpki, webpki-roots and tokio, `rusqlite` moves 0.34 -> 0.41 (`libsqlite3-sys` 0.39), `cargo audit` is clean with one documented ignore (RUSTSEC-2026-0462, rmcp client transports that rein does not compile; remove it on the rmcp 3.x migration), and the MSRV rises 1.86 -> 1.89. v1.5.4 builds OpenAI-compatible chat requests per vendor (`vendors::chat_dialect` / `vendors::chat_request_body`, used by the extractor, query expander and reranker): Anthropic gets no `temperature`, no `response_format = json_object` attempt, and `thinking: {type: disabled}` instead of the `/no_think` prompt line; every other vendor keeps the previous shape; the key probe sends `anthropic-version` to Anthropic's model list. v1.5.3 resolves the owner token like provider keys: `ReinConfig::http_token()` (`secret("REIN_HTTP_TOKEN")`: process environment, then `~/.rein/secrets.env`) is the only production read, used by auth policy resolution, HTTP startup, the REST owner / protected-read gates, session cookies, OAuth owner approval, proxy startup, the dashboard and doctor, so a command line without the variable agrees with the running server; the value is trimmed everywhere; the provider reveal route refuses the owner and proxy tokens; `REIN_PROXY_TOKEN` and the legacy auth-bool migration stay environment-only. v1.5.2 was a maintenance patch for GitHub #5 and #6 and the code around them (no config-schema or `user_version` change; the OAuth tables move to `schema_migrations` version 2 through an every-open heal that drops a legacy UNIQUE on `oauth_clients.client_name`): bulk embedding (`embed::BulkEmbedSession`, used by warmup, reindex staging and vec_dedup) packs requests by a character budget, splits failed requests down to single texts and waits out rate limits; texts the provider refuses on their own are recorded in `metadata` (`embed/unembeddable.rs`: `unembeddable:<id>` = provenance + text hash) and skipped until the text or model changes, and a reindex publishes around them; opening a current database takes no write lock; Tantivy search returns nothing for a zero limit; dedup merges and evolution refines never shorten content and bound what they append; extraction admits nothing over the `rein_store` size limit and the pattern fallback splits on CJK terminators and paragraph breaks; consolidation leaves a group untouched when its LLM call fails; judge drift alerts clear after a recovered window; cold-archive failures back off; OAuth and REST handlers answer internal failures with a fixed message; the DCR rate limit keys on the forwarded address behind a loopback proxy with a ceiling across all callers; the proxy uses connect/idle timeouts, streams unrouted responses, and defaults `max_request_body` to 64 MiB. v1.5.1 was a maintenance patch from a whole-project review of v1.5.0 (no schema or config change): consolidation carries the evidence inherited from earlier merges to the replacement and, like `rein upgrade`, merge refinement and the manual archive-summary refresh, verifies every source snapshot inside the write transaction instead of overwriting a concurrent edit; merge refinement and group synthesis send the whole text or fall back instead of truncating; dedup never compares vectors across embedding models and vector search ignores rows stamped for another model; recall re-applies topic / time / keyword / tier filters after canonical collapse and CC fusion keeps tied candidates; the reranker learner joins feedback per request (`request_id`) and only consumes settled feedback; reindex single-flight is a kernel `flock` and HNSW saves carry a `.usearch.saving` marker; the Stop hook ingests the newest turns of a long transcript; proxy extraction handles string Responses deltas, UTF-8 split across chunks and per-turn WebSocket queries; `doctor --fix` respects live workers; `rein init` writes VS Code `servers` / OpenCode `mcp` shapes; a plain-HTTP remote Gemini endpoint disables the embedder. v1.5.0 is the multi-provider release: every embedding and LLM surface accepts `provider = "google"` or any OpenAI-compatible vendor name (`crates/rein/src/vendors.rs` presets: endpoint, key env var, auth header, embedding encoding / role / dimensions fields, batch size; capability-checked at config load), the judge can run on its own vendor (`[ars.llm_judge].provider`), keys resolve from the process environment then `~/.rein/secrets.env` (`crates/rein/src/secrets.rs`, mode 600) then a config-file `api_key`, and the wiring is reported by one module (`ops/handlers/providers.rs`: `rein providers status|set|show|vendors`, `rein keys list|set|unset|probe`, `rein status`, `GET /api/providers`, owner-only `POST /api/providers/reveal`, doctor checks) and by the GUI AI Keys page (`gui/src/pages/Providers.tsx`). Keys are masked everywhere except the reveal endpoint. `providers` is REST-only because `main()` intercepts inventory CLI names before clap; `rein providers` is a derived clap subcommand. v1.4.2 is a maintenance patch: Streamable HTTP sessions that rmcp expired after 300 s idle (or that predate a `rein serve` restart) are re-created transparently from a persistent `SessionStore` sidecar instead of answering 404 (GitHub #4; rmcp 1.6 → 1.8 makes idle expiry a DEBUG event); every MCP tool schema is emitted in the portable subset all clients accept with nullability kept as `[x, "null"]`, and string-encoded arguments are repaired only after a rejected decode; provider error bodies, LLM output, memory and query text stay out of default-level logs; transitive dependency advisories closed. v1.4.1 was a maintenance patch: the staged Tantivy rebuild loads the corpus through one writer (automatic merges off, one explicit final merge) so a 10.6k-memory index is one segment instead of one per memory and rebuilds in seconds instead of ~28 minutes; single inserts wait for their scheduled merges; background warmup runs on a detached OS thread so `rein serve` exits on SIGINT/SIGTERM mid-rebuild; GUI synthesis thumbs latch only after the server accepts the vote; doctor skips the GUI self-probe when it is served by the GUI process; and `#[op]` validates literal REST paths at expansion time. v1.4.0 is the runway automation line: the adaptive pipeline records every stage to `adaptive_pipeline_last_run` (doctor / `adaptive-status` / `rein gc`), A12 publishes a calibration whose store moved mid-run instead of discarding it (activation stays fail-closed on the input epoch), the leave-one-out corpus build uses an exclusion index with identical semantics (hours to seconds), `rein warmup` backfills `vec_memories` rows behind a `vec_rows_provenance` stamp that refuses mixed-model writes, and `[hooks.claude]` gives Claude Code prompt-time recall context. v1.3.0 remains the self-supervised activation line underneath (A12 structural LOO calibration, input-epoch coherence, structural Judge calibration, C2 dedup safety) — all default fail-closed/shadow. Released ≠ activated: production weight activation still requires accumulated live evidence plus the release gate.

rein v1.0.1 — Multi-source cross-validated memory MCP server for AI agents. Rust single binary (**MSRV: Rust 1.86**, gated by CI `msrv` job). 40 MCP tools (v0.28.6 added `rein_trust_measurement`; v0.28.4 added `rein_ars_acceleration_gate`; no new tools since). **v1.0.1** is a correctness patch: `canonical_id_for` now resolves transitively to the live tip of a supersede chain (a depth-≥2 chain A→B→C could surface the stale superseded middle revision B at recall); the strong-signal recall fast-path and canonical collapse share one liveness predicate so the channel-skip can't over-count survivors. No schema/config change. **v1.0 freeze surface**: schema frozen behind the forward-migration framework (`baseline_schema_is_frozen` test), MCP tool arg-schemas pinned (`mcp_tool_arg_surface_is_frozen`), MSRV pinned to 1.86, `config_version` schema-version key + load-time downgrade guard, and the `/v1/*` REST versioned alias (header-token authed; GUI session cookie stays `Path=/api`). **v0.39** lands #A5 durable triple persistence — the first real forward migration (`memory_triples` table at schema version 2) populated behind the default-off `[dedup].persist_triples` flag; default recall/dedup path bit-identical. **v0.38.0** is the schema-versioning foundation (global `PRAGMA user_version` + fail-loud atomic forward-migration framework). **v0.38.0** is the schema-versioning foundation: a single global `PRAGMA user_version` counter + a fail-loud, atomic forward-migration framework (`Migration` runner + downgrade guard + resurrection-safety gating) replace the additive-only probe-then-ALTER bring-up, unlocking rename/type-change/drop migrations (the shared prerequisite for triple persistence, the fact-layer refactor, and a v1.0 schema freeze); every legacy `ADD COLUMN` reachable from bring-up now fails loud on real errors (tolerating only the benign duplicate-column race); no new MCP tools, default recall/algorithm path bit-identical to v0.37.0; all four eval-gate baselines re-cut at 0.38.0. **v0.37.0** is an algorithm + hooks pass: explicit negative feedback — `rein_feedback` with `helpful:false` now trains the M2 counterfactual alpha optimizer + 6-dim shadow-weight learner as a parameter-free symmetric signal (positives ranked up, explicitly-unhelpful memories ranked down); hook ingestion now collapses identical content surfaced by multiple agents or hook sources at the queue, eliminating duplicate captures; plus a re-confirmed data-driven dedup-threshold sweep (production threshold held pending live-traffic calibration) and confirmation that the v0.28 multi-weight shadow-fusion canary path is mechanism-complete and operator-activated. All four eval-gate baselines re-cut at 0.37.0. **v0.36.0** is an algorithm + performance pass: #P1 recall strong-signal confirmed fast-path, #C2 data-driven dedup threshold sweep, #C3 admission gray-zone margin hardening, the #ablation-harness `rein-eval ablate` subcommand, and audit follow-ups (open-interval confidence guard); all four eval-gate baselines re-cut at 0.36.0 (recall 1.000 / dedup 0.850 / admission 1.000 / latency 1.000) and README EN+ZH version history caught up. **v0.35.0** shipped four pillars: claude.ai connector polish (sliding owner-cookie window, JSON 404 from OAuth metadata endpoints when policy ≠ oauth); Phase 3 bearer-auth removal (`[server].allow_unauthenticated_loopback` field + helper + doctor branches deleted, load-time `migrate_legacy_server_auth` keeps old configs loadable, `REIN_SSE_BIND` honored so an env-overridden non-loopback bind can't silently land at `auth = "public"`); eval-gate corpus expansion to 20 fixtures/gate (dedup re-baselined 0.850); and a T&M Phase 3 slice (`IndexConsistencyReport.repair_advice` pointing at `rein migrate --reindex` + `ActiveLearningReport.judge_drift_alert_total`). **v0.34.0** is bearer-auth migration Phase 1 (non-breaking): `rein doctor` flips OK→WARN on legacy `[server].allow_unauthenticated_loopback` when no explicit `[server].auth` is set (deployments with explicit auth stay Healthy); the auth-policy ADR is rewritten as a posture decision matrix (private single-user → public; multi-user / write-from-claude.ai → oauth; strict local-only → loopback_only). **v0.33.0/v0.33.1** are eval-gate Phase 2: the dedup / admission / latency stub gates become working gates (each metric recast as a per-fixture bool criterion with a hand-crafted corpus + documented default threshold + committed baseline), `GateScorecard` / `compare_scorecards` unchanged; v0.33.1 lays bearer-auth migration groundwork. **v0.32.0/v0.32.1** are Trust & Measurement Phase 2: the eval-gate harness (`rein-eval gate {baseline,run,compare,status} --gate <name|all>`) turns the v0.28.6 measurement inventory into reproducible benchmarks with paired-McNemar Ship / Bail / NoData verdicts (recall gate full-impl over 20 fixtures; dedup / admission / latency shipped as NoData stubs); `trust_measurement.eval_gates` now reads real scorecards instead of placeholders; v0.32.1 adds run-freshness corpus fingerprinting. **v0.31.0–v0.31.4** harden the OAuth provider from the 2026-05-11 5-agent master audit: A-H1 JWT `kid` unconditional-fallback forgery during the 1h key-rotation overlap (now strict kid match, unknown/empty kid rejected); A-H2 `migrate_oauth_tables` not schema-version gated (ran per /mcp request → gated via `schema_migrations.version`); A-H3 `verify_bearer` perf cliff under claude.ai polling (30s SHA-256 verified-claim cache + 60s debounced last-used + pool-backed connection); plus the v0.31.1–v0.31.4 OAuth recovery-paths tail and build-time path normalization. **v0.30.2** is the recall launch-failure fix on top of v0.30.1: 5-agent fan-out audit found 9 HIGH + 15+ MED triggered by the "deploying rein broke Claude" symptom; resolved warmup B1-B5 chain (sync rebuild on search path → spawn + FTS5 fallback; destructive remove_dir_all → staged-then-atomic-rename for both tantivy and HNSW; HNSW spawned rebuild missing `catch_unwind` → wrap + marker recovery + doctor TTL); plus 23 rounds of codex review --uncommitted converging to ~36 additional fixes across 11 source files (JSON-RPC envelope on `/mcp` body-collect rejection, atomic config writes with chain-symlink resolve / unique tmp / Windows compat, SQLite `apply_rein_pragmas` busy_timeout-first, dirty-marker moved outside swap dir with legacy migration, dotted-DB-name aliasing for HNSW staging, etc.). 5 deferred corner cases in `docs/backlog/v0.30.4-recovery-paths.md`. **v0.30.1** was the operator-driven follow-up to v0.30.0: every `/mcp` 4xx is wrapped in a JSON-RPC 2.0 error envelope (Anthropic's MCP client now surfaces actual rejection reasons instead of "An unknown error occurred connecting to the MCP server"); `rein doctor` flags the v0.30.0 release-day `refresh_token_fingerprint` migration's grant-revoke state with a single actionable WARN. **v0.30.0** adds the built-in OAuth provider for Claude Cowork / claude.ai / mobile remote MCP connectors: explicit `[server].auth` policy, Authorization Server metadata, protected-resource metadata, Dynamic Client Registration, Authorization Code + PKCE S256, refresh rotation, revocation, SQLite-backed OAuth clients/grants/signing keys, owner approval, GUI Connectors management, OAuth GC, doctor checks, and local/live readiness scripts. **v0.28.18** was the agent-team audit follow-up to v0.28.17: unauthenticated public HTTP blocks mutating MCP/REST calls from non-loopback Hosts; same-origin browser mutation guard accepts HTTPS reverse-proxy origins; `rein doctor` validates both Codex MCP tables, stdio args, `REIN_DB` / `REIN_CONFIG` / `HOME` split risks, loopback URL parsing, and release manifest version drift. **v0.28.17** made the original Cowork/auth traps visible: `REIN_HTTP_TOKEN` winning over `[server].allow_unauthenticated_loopback=true`, and Codex MCP pointing at a non-loopback HTTP URL whose database may differ from local CLI. **v0.28.16** closed Codex 0.129 `[mcp.<name>]` → `[mcp_servers.<name>]` compatibility, completing the v0.28.15 hooks-gate rename patch. **v0.28.11** is the verified Tailscale Funnel walkthrough / Cowork deployment docs patch. **v0.28.10** closed the remote-MCP docs gap for Claude Cowork / claude.ai / mobile. **v0.28.9** added Claude Desktop DXT and Claude Code plugin marketplace distribution. v0.28.8 was a second-pass audit hardening on v0.28.7. Unified operation registry (CLI / MCP / REST authored once via `#[op]` macro). Self-adaptive engine (M1-M6), 3-channel retrieval (FTS + Vector + KG), transparent LLM proxy, async memory pipeline, unified dedup architecture, canonical-first read model, evidence-aware recall, hybrid CJK tokenization, cluster-aware admission, service management, and Neural Wiki GUI remain core surfaces.

## v0.30.1 release (2026-05-11)

Operator-driven follow-up to v0.30.0 closing two debugging-tax issues from
the first end-to-end claude.ai integration cycle on v0.30.0.

Changed:

- `crates/rein/src/mcp/server.rs` — every `/mcp` 4xx response is now
  wrapped in a JSON-RPC 2.0 error envelope
  (`{"jsonrpc":"2.0","id":<echoed-or-null>,"error":{"code":<code>,"message":"..."}}`)
  with `Content-Type: application/json` so claude.ai's MCP UI can surface
  the actual rejection reason. Covers host/Origin guards, generic auth
  Deny, OAuth `WWW-Authenticate` challenge (header preserved per RFC 6750
  / RFC 9728), and the public-mutation block. `/api/` REST keeps plain
  text. New helpers `mcp_jsonrpc_error_response` and `extract_jsonrpc_id`
  factor envelope + body-id parsing.
- `crates/rein/src/doctor.rs` — `oauth_provider` check emits a
  `Configuration` WARN when `auth_policy = "oauth"` AND `oauth_clients > 0`
  AND `active_grants = 0`. Catches the v0.30.0 release-day
  `refresh_token_fingerprint` migration revoke and any other state where
  every grant is revoked, with a one-line hint to remove + re-add the rein
  connector on claude.ai.
- `docs/manual/02b-remote-mcp-deployment.md` — adds a
  `## Choosing your auth posture` decision tree for `public` / `oauth` /
  `bearer_required` / `loopback_only` and recommends `auth = "public"` for
  single-user private Tailscale Funnel deployments (v0.28.18 mutation gate
  keeps writes locked).

Validation:

- `cargo test --workspace` — 1570 passed, 3 ignored
- `cargo clippy --workspace --all-targets -- -D warnings` — clean
- `cargo fmt --all -- --check` — clean
- Codex review on uncommitted diff — 0 P1 (saturation per memory pattern)

## v0.30.0 release (2026-05-10)

Built-in OAuth provider release for secure remote MCP connector deployment.

Changed:

- `crates/rein/src/config.rs`, `crates/rein/src/auth/policy.rs`, `crates/rein/src/mcp/server.rs`, and REST routing — `[server].auth` is the explicit HTTP auth policy source with `loopback_only`, `bearer_required`, `oauth`, and `public`. `REIN_HTTP_TOKEN` no longer silently changes the policy; in OAuth mode it is the owner-approval credential.
- `crates/rein/src/auth/oauth/` and SQLite schema migrations — OAuth Authorization Server metadata, protected-resource metadata, Dynamic Client Registration, Authorization Code + PKCE S256, refresh-token rotation, revocation, durable client caps/rate limits, grants, auth codes, and signing keys.
- `crates/rein/gui/` — owner approval flow and Connectors management page for viewing and revoking authorized clients.
- `crates/rein/src/doctor.rs` — OAuth/auth-policy diagnostics, expired OAuth record visibility, and release metadata checks.
- `scripts/oauth-e2e-test.sh` and `scripts/oauth-live-readiness.sh` — hermetic OAuth flow testing and public endpoint readiness checks.
- `docs/decisions/auth-policy-explicit.md`, `docs/decisions/oauth-provider.md`, `docs/manual/02b-remote-mcp-deployment.md`, and `docs/guides/oauth-provider-completion-audit.md` — ADRs, remote deployment Recipe E, and completion evidence.

Validation:

- Full workspace gates passed during release prep: Rust tests, clippy, fmt, cargo audit, GUI lint/build, release GUI build, OAuth e2e, DXT packaging, doctor, MCP stdio smoke, and Codex hook smoke.
- Live claude.ai/Cowork validation completed over Cloudflare Quick Tunnel with Dynamic Client Registration, browser approval, OAuth callback, and a fresh Claude conversation using the rein connector to read the memory count.

## v0.28.18 release (2026-05-09)

Agent-team audit follow-up to the Cowork/auth diagnostics patch.

Changed:

- `crates/rein/src/mcp/server.rs` — unauthenticated public HTTP blocks mutating MCP/REST calls from non-loopback Hosts. Read-only Cowork recall stays usable; local loopback dev stays writable.
- `crates/rein/src/mcp/server.rs` — browser same-origin mutation guard accepts `https://` origins for TLS-terminating reverse proxies while keeping cross-origin blocks.
- `crates/rein/src/doctor.rs` — `codex_mcp` validates both `[mcp_servers.rein]` and legacy `[mcp.rein]`, catches non-stdio args such as `rein serve --sse`, checks explicit `REIN_DB` mismatch, warns on `REIN_CONFIG` / `HOME` split risks, and treats all loopback IPs as loopback.
- `crates/rein/src/doctor.rs` — release metadata version drift check covers DXT and Claude plugin manifests.
- `README.md`, `docs/manual/02-installation.md`, `docs/guides/dxt-build.md`, DXT/plugin manifests, and `crates/rein/config/codex.toml` — current install/version metadata updated.

Regression tests cover public MCP mutation detection, HTTPS same-origin reverse-proxy requests, dual Codex MCP tables, non-stdio Codex args, DB/config/env split diagnostics, release metadata versions, and `rein init` cloning env/cwd customizations.

## v0.28.17 release (2026-05-09)

Diagnostics patch for the 2026-05-09 Cowork/auth incident class. No auth behavior changes: when `REIN_HTTP_TOKEN` is set, bearer auth still wins. The patch makes that effective posture visible instead of silent, and adds a Codex MCP endpoint sanity check for cross-machine database confusion.

Changed:

- `crates/rein/src/mcp/server.rs` — startup WARN when `REIN_HTTP_TOKEN` and `[server].allow_unauthenticated_loopback=true` are both present on a loopback bind.
- `crates/rein/src/doctor.rs` — `http_auth` reports WARN for the same conflict, with a hint to unset `REIN_HTTP_TOKEN` for loopback/public testing or disable the loopback flag when bearer auth is intended.
- `crates/rein/src/doctor.rs` — new `codex_mcp` check reads `~/.codex/config.toml` and warns when `[mcp_servers.rein]` / legacy `[mcp.rein]` uses a non-loopback `url`, because MCP recall may be served by a different machine/database than local CLI recall.
- `crates/rein/src/config.rs` — shared loopback-unauth helper plus regression coverage for loopback-only binds.

Regression tests cover Codex stdio MCP, Codex loopback HTTP MCP, Codex non-loopback HTTP MCP, token-vs-loopback doctor warning, and loopback bind classification.

## v0.28.11 release (2026-05-06)

Docs-only polish on v0.28.10. Captures the verified end-to-end deployment experience from a single operator's first-time Tailscale Funnel + Claude Desktop Custom Connector setup performed during the v0.28.11 development session itself, so the next operator (or the same operator on a different machine) can copy-paste through it without re-discovering each gotcha.

New file content:

- `docs/manual/02b-remote-mcp-deployment.md` — `### Verified end-to-end walkthrough (macOS Apple Silicon, 2026-05-06)` subsection added under Recipe B (Tailscale Funnel). 7 steps with explicit commands, expected outputs, and per-step diagnostic guidance:
  - Step 1: FQDN discovery via `tailscale status --json | python3 -c "...['Self']['DNSName']"`
  - Step 2: `~/.rein/config.toml` `[server]` block with both `allow_unauthenticated_loopback = true` AND `allowed_hosts = ["<funnel-fqdn>"]`
  - Step 3: `env -u REIN_HTTP_TOKEN nohup rein serve --sse > /tmp/rein-sse.log 2>&1 &` — the `env -u` is critical (many setups have `REIN_HTTP_TOKEN` exported in shell so other rein clients authenticate locally; rein inherits that on spawn and switches to bearer-required mode, overriding `allow_unauthenticated_loopback`; loopback curl then returns 401 and Anthropic's connector — which has no UI field for arbitrary bearers — fails)
  - Step 4: `tailscale funnel --bg --https=443 http://127.0.0.1:8680` (modern Tailscale ≥ 1.50 syntax replaces the older positional form)
  - Step 5: External-curl verification with explicit caveat about LAN-side `*.ts.net` DNS interception making the test unreliable on many networks (some LANs remap it to `198.18.x.x`); `tail -F /tmp/rein-sse.log` is the ground-truth fallback
  - Step 6: Claude Desktop **Customize → Connectors → "+" → "Add custom connector"** (top-level Connectors, NOT the per-plugin sub-tab) with the FQDN URL ending in `/mcp`, OAuth fields blank
  - Step 7: Cowork tab verification — open new chat, ask Claude to call `rein_stats`
- `docs/manual/02b-remote-mcp-deployment.md` — `### Tailscale Funnel — common pitfalls (from the v0.28.11 walkthrough)` subsection enumerating the four operator traps:
  1. `REIN_HTTP_TOKEN` shell-inheritance — rein inherits the env var on `nohup rein serve --sse` spawn; symptom is loopback 401 despite `allow_unauthenticated_loopback = true`; fix is `env -u REIN_HTTP_TOKEN`
  2. Plugin marketplace `rein` vs custom Cowork connector — they're two different MCP transports (stdio vs cloud-routed remote), both can be enabled, Chat tab uses stdio automatically, Cowork uses remote
  3. LAN-side `*.ts.net` DNS interception — local curl tests are unreliable; use `tail -F /tmp/rein-sse.log` as ground truth
  4. Let's Encrypt cert provisioning takes 30s–2min on first Funnel under a new hostname; `tailscale cert <fqdn>` can force provisioning (writes `<fqdn>.crt` + `<fqdn>.key` private key into cwd — delete after; the v0.28.11 `.gitignore` patch closes that footgun)

`.gitignore` patch (`f4e4e09`, committed 2026-05-06 between v0.28.10 and v0.28.11):

- New patterns: `*.crt`, `*.key`, `*.pem`, `*.p12`, `*.pfx` — defense-in-depth against tooling that drops private keys into the working tree (concrete trigger: `tailscale cert <fqdn>` writes `.crt` + `.key` into cwd, and `source/rein/` was a plausible cwd during v0.28.11's Funnel setup). No keys were committed to origin (verified via `git ls-tree -r origin/master`); a future `git add -A` would have included them. Defensive patterns prevent that.

Modified for version bump:

- `crates/rein/Cargo.toml` — `version = "0.28.11"`
- `Cargo.lock` — synced
- `README.md` — Current/Previous release headlines bumped, `Previous release: v0.28.10` block compressed into one paragraph (full v0.28.10 detail moves to AGENTS.md and devlog)
- `AGENTS.md` — this section added, Overview headline updated

**No source code changes.** Binary bit-identical to v0.28.10 (and therefore v0.28.9 and v0.28.8) with the version field bumped from 0.28.10 → 0.28.11. Tests / clippy / fmt status unchanged: 1462 passed / 0 failed / 3 ignored; clippy clean; fmt clean.

This release closes the Cowork distribution arc with field-tested operator documentation. Future remote-MCP work (codesigning, multi-platform DXT, OAuth gateway integration) is independent of v0.28.11; the channels themselves are stable.

## v0.28.10 release (2026-05-06)

Docs-only patch on v0.28.9. Closes the remote-MCP gap that v0.28.9 didn't address: Claude **Cowork**, **claude.ai web**, and **mobile** route MCP traffic through Anthropic's cloud, not local stdio. The local-stdio paths from v0.28.9 (DXT + plugin marketplace + `claude_desktop_config.json`) are invisible to those clients. Per Anthropic help center: "Local MCP servers configured in Claude Desktop via claude_desktop_config.json are a separate mechanism... those aren't available in Cowork or claude.ai."

rein already serves the **Streamable HTTP** transport (current MCP spec since 2025-06-18) at `/mcp` on its built-in HTTP server (`crates/rein/src/mcp/server.rs:588` — `rmcp::transport::streamable_http_server::StreamableHttpService`). The v0.28.10 patch is purely the deployment guide and UI flow documentation.

New file:

- `docs/manual/02b-remote-mcp-deployment.md` (~280 lines) — full guide:
  - Architecture diagram (Anthropic cloud → public HTTPS endpoint → loopback rein)
  - Recipe A: **Cloudflare Tunnel** (recommended — free, no public IP, automatic HTTPS) with optional Cloudflare Access for OAuth termination at the edge
  - Recipe B: **Tailscale Funnel** (alternative for Tailscale users; no built-in identity layer)
  - Recipe C: **Self-hosted Caddy + Let's Encrypt** (with nginx alternative; reverse proxy bearer-injection pattern shown)
  - Recipe D: **ngrok** (development only; ephemeral URL on free tier)
  - Authentication tradeoffs section: why rein's `REIN_HTTP_TOKEN` doesn't map cleanly to Anthropic's connector UI (no arbitrary-bearer field), why Cloudflare Access OAuth is the practical default, and how to terminate bearer auth at the proxy when needed
  - Claude UI configuration step-by-step: Pro/Max path (`Customize → Connectors → "+" → Add custom connector`) and Team/Enterprise path (`Organization settings → Connectors → Add → Custom → Web`), exact URL format `https://rein.<your-domain>.com/mcp`
  - Verification steps: `curl` initialize + `rein_*` tools-list expectations
  - Operating considerations: always-on requirements (`launchd`/`systemd` for `cloudflared`/`tailscale`/`caddy` + rein), memory database location for VPS deployment (single source of truth pattern, no built-in distributed mode)
  - Limitations (no OAuth in rein itself; mobile path not yet validated by rein team; single-tenant by design)

Modified:

- `README.md` — install table now lists 4 paths (Chat tab DXT / Claude Code marketplace / **Cowork remote MCP** / from source); new `### Install via Remote MCP (Cowork, claude.ai, mobile)` section in the Installation block
- `AGENTS.md` — Overview headline updated to v0.28.10; this section added
- `crates/rein/Cargo.toml` — `version = "0.28.10"`

**No source code changes.** Binary is bit-identical to v0.28.9 with the version field bumped. Tests / clippy / fmt status unchanged: 1462 / 0 fail / 3 ignored / 0 clippy / 0 fmt.

This unblocks rein in Claude Cowork (the agentic non-coding tab inside Claude Desktop, launched January 2026) and claude.ai web, completing the v0.28.9 → v0.28.10 distribution-channels arc covering all four major Claude MCP entry points (Claude Code CLI, Claude Desktop Chat, Claude Desktop Cowork, claude.ai web).

## v0.28.9 release (2026-05-06)

Distribution-channels patch on v0.28.8. Two new install paths:

- **Claude Desktop DXT (macOS Apple Silicon)** — `.mcpb` artifact attached to GitHub Release. `dxt/manifest.json` declares `server.type = "binary"`, `entry_point = "server/rein-darwin-arm64"`, and three `user_config` fields (`gemini_api_key` sensitive+required, `rein_db` optional, `supermemory_key` sensitive+optional). `scripts/build-dxt.sh` reads the version from `crates/rein/Cargo.toml`, runs `cargo build -p rein --release --locked --features gui`, stages the binary at `server/rein-darwin-arm64`, patches the manifest version with `jq`, and zips with `zip -r -X` (the `-X` strips macOS extended attributes that confuse Claude Desktop's unpacker). Output: `target/rein-v<version>.mcpb`. Build is **unsigned** — users must `xattr -d com.apple.quarantine` before double-click. Codesign + notarization deferred (see ADR).
- **Claude Code plugin marketplace** — `.claude-plugin/marketplace.json` at repo root with `metadata.pluginRoot = "./plugins"`. One plugin entry: `rein` at `plugins/rein/`, declaring `.mcp.json` with `mcpServers.rein = { command: "rein", args: ["serve"] }`. Plugin assumes the user has `rein` on `PATH` (via `cargo install` or release binary). Install: `/plugin marketplace add lyr1cs/rein && /plugin install rein@rein`.

Docs added:

- `docs/manual/02-installation.md` — new `## Claude Desktop (One-click via DXT)` section: 5-step quickstart, verifying the install, upgrade, uninstall, troubleshooting table, other-platforms fallback (manual MCP entry pattern with absolute path).
- `docs/guides/dxt-build.md` — full maintainer guide: prerequisites, repo layout, build script flow, manifest field reference, local testing, release flow, adding new platforms, codesign rationale, DXT spec compatibility, common pitfalls.
- `docs/decisions/distribution-channels.md` — ADR documenting why DXT macOS arm64 only + plugin marketplace, what was rejected (multi-platform DXT, codesign, Homebrew, nix), and re-evaluation triggers.
- `README.md` — top-level Install section restructured with a path-selection table (Claude Desktop / Claude Code / from source) and the two new subsections.

**Test/lint/fmt status unchanged from v0.28.8**: 1462 tests / 0 fail / 3 ignored / 0 clippy / 0 fmt. No source-code changes outside docs and the new manifest/script files; binary behavior bit-identical to v0.28.8.

Re-evaluation triggers for revising distribution channels: a Windows Claude Desktop user filing an install issue, Intel Mac install attempts >5% of total `.mcpb` downloads, DXT spec reaching v1.0 stable, Anthropic shipping official Linux Claude Desktop, or >5 distinct user issues per quarter blamed on the unsigned binary.

## v0.28.8 release (2026-05-04)

Second-pass audit hardening on v0.28.7. **17 codex review rounds** (R1–R17) saturated at 2-consecutive-clean; **15 P2 + 1 P3** findings closed; **0 P1** throughout. **1462 tests / 0 fail / 3 ignored / 0 clippy / 0 fmt.** Default-OFF behavior bit-identical to v0.28.7.

- **M-8 (R13 — cluster-bucket alignment, structural)**: learn-time `top_vec_hit_cluster` now PREFERS looking up the recall-time top-vec memory id in the CURRENT `memory_clusters` map, returning the post-recluster cluster id a fresh read would also see. The legacy R3 `cluster_version_at_recall` version-match path stays as a backward-compat hook for pre-R13 events. Closes the M4-then-M2 normal pipeline-order bug where `cluster_version_at_recall` was invalidated for every event in the common path, silently dropping scoped learning whenever the read-time top-vec hit was filtered or canonical-collapsed between recall and event emission. New event field: `query_top_vec_memory_id_at_recall: Option<String>`.
- **L6 (R12 — LRU fallback preservation)**: `evict_learned_shadow_fusion_lru_if_at_cap` and `shrink_learned_shadow_fusion_to_cap` restrict eviction targets to cluster-scoped buckets (`{query_type}:{cluster_id}` shape, identified by `is_cluster_scoped_bucket` predicate). The `global` + per-query-type fallback chain that `get_shadow_fusion_weights` depends on stays intact under high cluster cardinality; if the cluster-scoped victim pool is exhausted, the cap is allowed to overshoot rather than corrupt the fallback chain (degenerate state — only ~7 fallback keys exist).
- **`ars_parameter_policy` schema robustness**: peek `schema_version` from raw JSON Value before typed deserialize (R8 — future-schema rows with unknown enum variants no longer fall into `Corrupt` and get deleted by `doctor --fix`); CAS UPDATE predicate uses schema-aware COALESCE default `?4` rather than `0` (R8 — rows missing the `schema_version` field accept refresh); peek comparison uses `>` rather than `!=` (R15 — older `schema_version=0` rows recover via `Corrupt` arm rather than stalling refresh forever); `repair_corrupt_parameter_policy` wraps load+delete in `BEGIN IMMEDIATE` (R10 — peer-race window between earlier load and unconditional delete closed).
- **M-1 persistence-side per-surface scalar split**: 4 new `ars_effective_scalars` keys — `judge_sample_rate_{cold_start,warm}_{synthesis,concept_summary}` — with `ars_effective_scalar_with_legacy_fallback` consulting the legacy cluster-shared key as a one-time first-tick-after-upgrade source. Per-surface drift visibility is now end-to-end. Schema-additive — pre-v0.28.8 snapshots remain readable.
- **M-5 / M-6**: M-5 anchors `static_threshold` on the config default when `runtime_adoption_weight ≈ 0` (closes the rollback-window hole in v0.28.7's H2 fix-closed promise); M-6 outer-blends ARS simplex score against route-aware `legacy_score` by `runtime_adoption_weight` (preserves ExactKeyword's alpha=0.85 BM25-heavy signal during partial-adoption canaries).
- **R10 P2 — SQL-fallback cluster id**: split `query_cluster_id_from_snapshot` (used for event payload, atomic with snapshot's cluster_version) from `query_cluster_id` (used for read-time alpha selection, falls back to SQL for live serving). The recorded field falls to `None` when SQL fallback fired, forcing learn-time to re-derive from candidates.
- **R10 P3 — doctor delete race**: `repair_corrupt_parameter_policy` (new public helper in `store/ars_parameter_policy.rs`) wraps load + DELETE in `BEGIN IMMEDIATE`, observes status under the write lock, and DELETEs only if still `Corrupt`.
- **L1 / L4 / L5 / L7**: `sanitize_bootstrap_priors` bounds weights and `prior_confidence` by `1e6`; auth-policy regression locks for `/api/trust-measurement` + `/api/ars-acceleration-gate` (currently `Public`); doctor recovery covers Corrupt policy rows; release-gate test coverage extended (5 new tests in `tests/ars_release_gate.rs`).
- **Schema additions** (snapshot blob): 4 per-surface scalar keys land alongside the existing legacy keys (legacy keys still updated for downgrade-rollback compat); `policy.adoption_weights` warn-cap at 4128 (warn-only, no eviction); `learned_shadow_fusion` LRU at 4096 (cluster-scoped only).

## v0.28.7 release (2026-05-02)

- **H0 — `[ars.llm_judge]` defaults reverted to `false`**: v0.28.6 defaulted `[ars.llm_judge].enabled` and `[ars.llm_judge.nightly_cron].enabled` to `true`, which would have triggered implicit LLM spend on a routine `cargo install` upgrade. v0.28.7 reverts both defaults to `false` in code AND embedded `default.toml` per the v0.28 charter Non-Goal "Do not make LLM judge default-on" — runtime LLM judge stays opt-in until v0.29 surface-policy gating lands. `[ars.acceleration]` stays `true` (the canary path is unchanged). Operators who already opted in via TOML config see no behavior change.
- **H1 — bootstrap-priors replay consumer held inactive**: the `bootstrap_priors_from_replay` consumer is wired but the v0.29 producer hasn't landed; the consumer is guarded against the placeholder `signal_hint` producer so it never advances against an empty source.
- **H2 — drift-triggered canary→shadow rollback**: `apply_local_fixes` now refreshes `ars_parameter_policy` when `judge_calibration_state.judge_drift_alert*` is positive while the policy is in Canary. The refresh demotes the policy back to Shadow with `runtime_adoption_weight = 0` on the next `refresh_ars_parameter_policy` tick — drift cannot be "merely logged".
- **H3 — `route_context` shadow buckets isolated from production cap**: shadow `route_context` buckets get a separate `CONCEPT_SUMMARY_BY_CLUSTER_SHADOW_CAP = 4096` LRU; recall via the shadow path cannot evict production cache entries.
- **M-1 input-side**: `JudgeSurface` is threaded through 5 helpers + handlers so per-surface drift visibility (Synthesis vs ConceptSummary) is preserved end-to-end. **M-2**: `bootstrap_priors_from_replay` watermark cutoff now uses state watermark (D3 replay-idempotence). **M-9**: `DrainStats` per-reason counters + `tracing::warn` on dropped cap + doctor `judge_call_ledger` saturation check. **M-4**: docs.
- **Verification**: 1419 tests / 0 fail / 3 ignored, 3 `codex review --uncommitted` rounds. Default-OFF behavior bit-identical to v0.28.6. M-1 persistence-side residual + LOW/NIT items deferred to v0.29.

## v0.28.6 release (2026-05-02)

- **Default-on, fail-closed ARS acceleration**: `[ars.acceleration]`, `[ars.llm_judge]`, and `[ars.llm_judge.nightly_cron]` now default on, but runtime adoption still requires a healthy canary parameter policy and positive scoped weights.
- **Scoped dynamic adoption**: `ars_parameter_policy.adoption_weights` covers recall fusion global/query/cluster keys plus `synthesis_gate`, `concept_summary_gate`, `judge_sample_rate`, `llm_feedback_decay`, and `signal_hint_priors`.
- **Auto promote / rollback**: adaptive refresh promotes eligible evidence to Canary with gradual scoped weights and rolls back to Shadow with zero weights when evidence, config, or policy health stops allowing runtime adoption.
- **Trust & Measurement**: `rein_trust_measurement` / `rein trust-measurement` / `/api/trust-measurement` reports release-gate state, eval gates, index consistency, background observability, and active-learning status.

## v0.28.5 release (2026-05-01)

- **Gradual ARS runtime adoption**: `ars_parameter_policy` now stores `runtime_adoption_weight` in `[0, 1]`; adaptive refresh moves it by at most 0.05 per durable snapshot toward the evidence-backed target and resets it to 0 outside live canary mode.
- **Weight-gated dynamic tuning**: recall fusion, synthesis/concept gates, judge sample rates, LLM feedback decay, and SignalHint-derived useful-rate priors multiply dynamic trust by `runtime_adoption_weight`, so static configured values remain the anchor throughout rollout.
- **Observability**: `rein doctor` and `rein ars-acceleration-gate` report the adoption weight alongside `live_allowed`, making stale rows, missing rows, and partial canaries visible without changing runtime defaults.

## v0.28.4 release (2026-05-01)

- **ARS acceleration full pass**: SignalHint/bootstrap priors now feed useful-rate formulas, dynamic scalar values persist for smoothing, and judge drift calibration tracks synthesis vs concept-summary separately.
- **Cap A recall-context production threading**: concept-summary GUI feedback dual-folds into the synthetic judge-aligned bucket and the real recall route bucket; `concept_state` prefers warmed real route buckets before falling back to synthetic.
- **Release/eval and optimizer groundwork**: `rein_ars_acceleration_gate` reports canary/default-on readiness without writing config or policy, judge input caps are configurable, recall-ranking judge jobs are safely recognized and dropped while default-off, and shadow fusion replay includes deterministic GP+EI proposals.

## v0.28.3 release (2026-05-01)

- **Dynamic ARS scalar gates**: synthesis and concept-summary cold-start/useful-rate gates now resolve effective values from static config plus calibrated adaptive evidence. Runtime adoption is fail-closed behind `ars_parameter_policy`, canary mode, calibration, and drift checks.
- **LLM acceleration hints**: synthesis and concept-summary judge jobs preserve shadow-only `signal_hint` payloads through cache enqueue and manual rehydrate, giving the worker bounded deterministic evidence without new LLM calls.
- **Shadow optimizer expansion**: `search/alpha_optimizer.rs` evaluates deterministic simplex candidates, accessed centroids, and accessed-vs-other gaps for six-dimensional fusion replay, so blended BM25/vector/KG/episode/support/diversity weights can be learned in shadow mode.

## v0.28.2 release (2026-05-01)

- **ARS parameter policy**: live ARS acceleration now requires a healthy metadata-backed `ars_parameter_policy` activation row. Missing/corrupt policy rows fail closed to disabled, `rein doctor` reports policy health, and `/api/adaptive` exposes the policy status.
- **Dynamic adoption weights**: learned fusion weights are blended from static priors through a trust function instead of replacing static values abruptly. Trust is driven by evidence count, calibration, drift state, prior strength, and canary mode.
- **LLM feedback acceleration**: the LLM judge `weight_decay_rate` can move from the static config value toward calibrated κ reliability only under policy-gated canary mode. Drift alerts zero the LLM contribution.

## v0.28.1 release (2026-04-30)

- **ARS recall canary activation**: `shadow_only=false` is now accepted as an explicit canary mode. Recall reads eligible six-dimensional fusion weights from `AdaptiveState.learned_shadow_fusion` and applies them only after live-row filtering, before cold-tier filtering and take/limit.
- **Snapshot-backed dynamic weights**: shadow replay now persists global, query-type, and query-type+cluster weights through the normal adaptive snapshot save path. Default `enabled=false` and shadow mode still leave production ranking unchanged.
- **Unchanged**: synthesis gates, concept summary behavior, and default deployments remain on the existing shipped path.

## v0.28.0 release (2026-04-30)

- **ARS acceleration groundwork**: `[ars.acceleration].enabled = false` by default and `shadow_only = true` was the safe default. v0.28.0 production recall fusion, synthesis gates, and summary behavior remained on the existing shipped path.
- **Shadow fusion replay observability**: `/api/adaptive` now includes `ars_acceleration.shadow_fusion_replay` with bounded preview fields: `enabled`, `shadow_only`, `status`, `replay_limit`, `eligible_samples`, `min_samples`, `global`, `by_query_type`, and `by_cluster`. Disabled/default installs report `status: "disabled"`, zero eligible samples, `global: null`, and empty bucket arrays.
- **R7-#1 shipped as shadow-first groundwork**: recall event replay can preview global, query-type, and cluster-scoped fusion weights from committed recall/access signals without committing adaptive offsets or altering production scoring.
- **Deferred at v0.28.0**: production activation of accelerated fusion, non-shadow mode, and any default-on ARS acceleration remained out of scope until the v0.28.1 canary slice.

## v0.27.6 release (2026-04-30)

- **Codex hook parity**: `rein hook` now covers `session-start`, `pre`, `permission`, `post`, `compact`, `prompt`, and `stop`; `SessionStart` / `UserPromptSubmit` can emit official `hookSpecificOutput.additionalContext`; `PreToolUse` / `PermissionRequest` apply conservative deny-only guardrails.
- **Install + doctor coverage**: `rein init` configures the six Codex hook events and enables `[features].codex_hooks = true` in Codex config; `rein doctor` reports the hook set as healthy only when all expected events are present.
- **Deployment**: local and Mac mini binaries updated; Mac mini launchd plists run `rein serve --gui` and `rein serve --proxy` through `/bin/zsh -l -c`, and Homebrew Rust (`cargo` / `rustc`) is installed for source builds.

## v0.27.5 release (2026-04-29)

- **Released and deployed**: `Cargo.toml` carries `0.27.5`; tag `v0.27.5` pushed; GitHub release published with 18.2MB GUI binary; `~/.cargo/bin/rein` replaced v0.27.4 → v0.27.5; GUI + proxy services restarted; doctor reports operational.
- **R10-residual cleanup** (closes 3 P2s deferred from v0.27.4): **R1** `memories.last_too_large_at` column + `claim_batch` ORDER BY backoff (NULL first → oldest stamp → FIFO) so oversized cold rows don't starve newer ones; stamp/clear discipline across success / manual refresh / `update()` semantic_changed / `apply_evolution` refine. **R2** `ClusterConceptSummaryStats.last_event_id` + `evict_concept_summary_lru_if_at_cap` helper replaces v0.27.4 drop-new-bucket so vaults with > 4096 distinct feedback-receiving concepts learn fresh signal. **R3** new `cron_claims` table + atomic `try_claim_cron` (INSERT OR IGNORE) primitive arbitrates concurrent crons before `reserve_call`/LLM (no double cap-burn); `claim_token` ownership-safe release + 5min stale-claim takeover + post-claim TOCTOU re-check + post-emit-crash reaper.
- **Codex saturation**: 10 serial `codex review --uncommitted` rounds — R6 + R10 fully clean (0 P1 / 0 P2 / 0 P3). Full ledger: `reviews/review-20260429-v0.27.5-remediation-report.md`.
- **Engineering**: 1035 lib tests / 0 clippy / 0 fmt. 16 files / +969 / -167.
- **Out of scope (still v0.28+)**: R7-#1 architectural threading (recall→enqueue cross-layer `(query_type, cluster_id)`); `[ars.llm_judge].enabled = false` default unchanged.

## v0.27.4 release (2026-04-29)

- **Released and deployed**: `Cargo.toml`/`Cargo.lock` carry `0.27.4`; tag `v0.27.4` pushed; GitHub release published with 18.1MB GUI binary; `~/.cargo/bin/rein` replaced v0.26.2 → v0.27.4; GUI + proxy services restarted; doctor reports operational. Vault release notes: `docs/devlog/v0.27.4-release-notes.md`.
- **Audit-team remediation**: 5-agent disjoint-slice fan-out closed 1 CRITICAL + 8 HIGH + 9 MEDIUM + 5 LOW from the 2026-04-28 v0.27.3 audit (vault doc `reviews/review-20260428-agent-team-v0.27.3-audit.md`). 10 serial `codex review --uncommitted` rounds saturated at 0 P1 across R7-R10 (full ledger: `reviews/review-20260429-v0.27.4-remediation-report.md`).
- **Headline fixes**: **C1** `[server,proxy].allow_unauthenticated_loopback` default flipped to `false` in code AND embedded `default.toml` (was bypassed by TOML merge); **E1** `refine_concept` conditional `living_summary*` clear; **E2** M5 strip `BEGIN IMMEDIATE` + post-COMMIT side-index discipline; **B1** Cap C input cap with wrapper-overhead reserve; **C2** proxy Host/Origin guard parity with server; **C3** wildcard bind requires token OR allowed_hosts; **C4** `/api/version` + `/rein/metrics` auth-gated; **D1+D2** Cap A bucket alignment via SHA-256-prefix synthetic `cluster_id` (closes R7-#1 deferred from v0.27.x); **A1+A2** judge handler null-`concept_id` reject + SQL hardening; **A3** OfflineCron UNIQUE migration with `json_valid` guard; **A5** ledger 7-day prune independent of cache TTL; **B2** dispatch ceiling pre-`reserve_call`; **D3** `*LlmJudge` replay-idempotence tests.
- **Engineering**: 1265 tests / 0 fails / 0 clippy / 0 fmt / 25 files / +1977 / -191. ~23.2 GB build artifacts cleaned post-deploy.
- **Known v0.27.5+ residuals** (documented in code comments at affected sites): cold_archive oversized backoff via `last_too_large_at`, Cap A 4096-bucket LRU eviction, cron pre-LLM `cron_claims` row.

## v0.27.3 highlights (2026-04-28)

- Full audit remediation patch (commit `6a3574e`); served as the base for the v0.27.4 audit-team work.
- Tracked the full-vault/source audit ledger in vault doc `docs/backlog/v0.27.3-full-audit-remediation.md`.
- v0.27.0 added Cap A mirror feedback + fact-layer dedup; v0.27.1/v0.27.2 added runtime LLM judge, `[llm]` config inheritance, cache reaper, `judge_model_override` extractor swap, judge ledger/doctor checks.

## v0.26.2 highlights (2026-04-26)

- **32-bug security + correctness hotfix**: 8 HIGH + 8 MEDIUM from a user-driven Codex (gpt-5.4) audit on v0.26.1, plus 16 audit-cycle additions discovered across 11 follow-up `codex review --uncommitted` rounds (3 P1 + 13 P2). Closed via 5-agent parallel fan-out (auth+proxy / recall+search / store integrity / adaptive ops / synthesis full-stack); R11 reported zero new findings.
- **Auth default-deny**: `mcp/server.rs::http_request_needs_auth(method, path, gui_enabled)` — non-`/api/`, non-`/mcp` paths now require bearer auth unless `gui_enabled` (closes the `POST /not-mcp` MCP-service bypass).
- **Recall correctness**: SQL `status IN ('active','updated')` filter on every FTS+vec path; `recall.rs` adds defensive `memory_map.retain` for Tantivy/KG/episode channels that bypass SQL; superseded rows preserved so `collapse_to_canonicals` maps them to live canonical successors.
- **`apply_evolution` side-index discipline**: deprecation uses `mark_superseded` + in-savepoint `vec::delete_embedding` + post-RELEASE Tantivy/HNSW removal; refine path does DB-only update inside savepoint + queues side-index refresh until after RELEASE.
- **Synthesis bucket round-trip**: `RecallSynthesisOutcome.{query_type, cluster_id}` carried backend → REST → GUI metadata (`SynthesisCard` and `SynthesisLab.immediate_requery` POST). cluster_id calc hoisted so `decide_synthesize` and `outcome.cluster_id` use the same source — D-direction adaptive gate now lives on GUI traffic.
- **`update()` archival lifecycle**: clears all 6 archival_summary cols (incl. `archival_summary_at`) on semantic content change; drops `cold_archive` row only when `content` itself changes (not topic/summary alone).
- **M5 strip bypasses `update()`**: raw SQL + direct `update_tantivy` + vec/HNSW invalidation, so the strip can't trigger update()'s cold_archive delete.
- **Engineering**: 1002 tests / 0 clippy / 0 GUI lint / 19 files / +2318 / -92.

## v0.26.1 highlights (2026-04-25)

- **D direction query_type wiring fix**: v0.26.0 hardcoded `query_type = "Semantic"` inside `run_recall_synthesis`, which silently routed every non-Semantic query event into one bucket while the per-query gate read another — turning the per-cluster `useful_rate` gate into dead code for Episodic / Temporal / Preference / ExactKeyword / Exploratory queries. v0.26.1 introduces `QueryType::synthesis_bucket_label()` returning the canonical capitalised label and threads it from the recall handler (MCP/CLI + REST) into `decide_synthesize`.
- **Configurable cold-start threshold**: new `[ars].synthesis_cold_start_n` config knob (default 10, matches `SYNTHESIS_COLD_START_N` const). Operators on a fresh canary may lower to 3-5 to let the per-cluster gate fire against the partial event stream a soak collects without waiting for the bootstrap default.
- **`rein-eval cold_archive` subcommand**: parallel to `concept-summary` and `synthesis`. Baseline scores the post-M5-strip surface (`topic + summary` — `memory.content` is replaced by `memory.summary` per `ops/adaptive.rs:750`); `Run` invokes `ColdArchiveSummaryGenerator::generate` over fixture content and scores `topic + summary + archival_summary`; `Compare` runs paired McNemar under the additive `DecideShipKind::Synthesis` rule. 7 fixtures bundled across 4 categories (technical_decisions × 3, narrative_logs × 2, cjk_mixed × 1, multi_topic × 1). `print_summary` now flags `n < 12` corpora as power-limited.
- **Engineering**: 967 tests / 0 clippy / +5 unit tests for cold_archive + +3 for D direction wiring (synthesis_bucket_label correctness, Episodic-query bucket-lookup wiring, configurable cold_start_n).

## v0.26.0 highlights (2026-04-25)

- **ARS Capability C (cold-tier archival summary)**: opt-in `[ars].cold_archive_enabled` flag. Slow-channel worker in `ops/cold_archive_summary.rs` claims cold-tier rows via 5-way CAS (id + per-row ULID `archival_claim_token` + status-live + tier-still-cold + snapshot updated_at + needs-still-1 + superseded-NULL), runs a 3-invariant lossless contract (bounded length INV-3 + script preservation INV-5 catches LLM auto-translation + trigram coverage INV-1 catches fabrication), persists archival_summary on the row. 3-strike per-pass exhaustion fuse, 5-min stale-claim takeover, 180-second batch wall-time budget. New manual refresh op `rein_archive_summary_refresh`. Step 3a in `run_adaptive_pipeline`; the M5 strip stays inside `run_tiering`. v0.26.0 patch (commit `4f51c52`) added a `cold_archive.content` fallback inside `attempt_one` so Cap C reads the original content even when strip ran first.
- **D direction (synthesis interaction events + M1 consumer + per-query adaptive decision)**: new `EventType::SynthesisInteraction` variant with payload (Viewed / ClickedSource / ImmediateRequery / ExplicitThumb + metadata). M1 consumer `synthesis_feedback` strict 5-invariant pattern mirroring `recompute_concept_refresh_stats`. `decide_synthesize` per-query gate cold-start fallback to global flag at events < 10. `RecallSynthesisOutcome.synthesis_id` (ULID) + `skipped_adaptive_decision` flag. `/api/adaptive` extends with `synthesis: { by_cluster, global }` projection; `rein_feedback` MCP tool accepts `kind: "synthesis_interaction"`. GUI: SynthesisCard hooks (dwell + click + thumb), Adaptive page Synthesis Quality panel. Useful_rate formula 9 bootstrap constants; `by_cluster` hard cap 4096 + query_type whitelist normalize. Records-only on first install; gated on Cap B default-on (v0.25.4) + 2-4 weeks canary traffic before adaptive decision actually kicks in.
- **GUI 12-finding cleanup** from v0.25.1 audit (M1-M4 + L1-L7 + L8 unspecified).
- **Engineering**: 958+ tests / 0 clippy / 8-agent parallel fan-out via implementation contract / 2 Codex audit rounds (R1: 4 P1 + 5 P2 / R2: 0 P1 + 3 P2, HIGH/P1 saturation reached).

## v0.25.0 highlights (2026-04-24)

- **ARS Capability B (recall-time synthesis)**: opt-in `synthesize=true` param on `rein_recall` (MCP) + `?synthesize=true` on `/api/memories` (REST) + `--synthesize` on `rein recall` (CLI). When `[ars].recall_synthesis_enabled = true` (default `false`) AND results.len() ≥ `[ars].recall_synthesis_min_results` (default 3) AND an LLM provider is configured, the LLM produces a 3-6 sentence narrative over the top-N results and returns it as `RecallSynthesisOutcome` alongside the normal results list. `/api/recall_stream` intentionally NOT wired (paginated, would duplicate LLM cost).
- **Prompt-size safety net**: `build_synthesis_prompt` honours `extract::llm::resolve_max_input_for_kind(config, &extractor)` budget. Priority-aware truncation: top-ranked memories preserved whole, first overflow truncated mid-content + `[…remaining memories truncated]` notice + remaining dropped. Query itself capped to `max(max_chars / 4, 256)` chars. Final defensive `take(max_chars)` safety net guarantees prompt length ≤ cap regardless of edge cases.
- **Hallucination guardrail**: synthesis SYSTEM_PROMPT explicitly says "synthesize from the provided memories only; do not invent facts" and notes contradictions when memories disagree.
- **No new MCP tool**: Cap B extends existing `rein_recall`, MCP tool count stays at 34. JSON shape stays bit-identical for callers that don't pass `synthesize=true` (synthesis field absent, not null).
- **Tests**: 12 unit tests in `ops/recall_synthesis.rs` (5 outcome states + 7 prompt-cap edge cases including long-query, huge-query, extreme-tight-cap, no-cap path).
- **4 Codex audit rounds**: Round 1 caught REST + CLI not wired (P2x2 fixed), Round 2 caught unbounded prompt size (P2 fixed), Round 3 caught long-query bypass of size cap (P2 fixed), Round 4 clean.

## v0.24.0 highlights (2026-04-24)

- **ARS Capability A (Concept Living Summary)**: `living_summary` field on Concept nodes refreshed via `should_refresh_living_summary` trigger; new MCP tools `rein_concept_state` + `rein_concept_summary_refresh`; cluster-aware refresh-interval percentiles via `ConceptSummaryRefreshed` feedback events.
- **L4 concurrent CAS protection**: `write_living_summary_if_revision_unchanged` predicates on both `revision` AND `living_summary_source_revision IS prior` so two concurrent first-refreshes can't both commit.
- **Cross-cutting peek+commit refactor**: 5 consumers (M2/M3/A1/concept-summary/etc) migrated to peek-then-commit watermark pattern (Codex hammered this 5 HIGHs across 4 rounds before clean).

## v0.20.0 highlights (2026-04-17)

- **Full-stack audit sweep** (6 Explore agents + codex rescue): 45 findings total (1 CRITICAL + 15 HIGH + 17 MEDIUM + 12 LOW/NIT), 509 tests green.
- **CRITICAL data-integrity fix**: `consolidate_by_ids_atomic` now scrubs `memories.related_ids` and `episodes.memory_ids` before deleting — closes the dangling-ref corruption that silently accumulated on every `rein consolidate` / `rein cleanup --all` run.
- **Concurrency**: `apply_decay` uses a `WHERE last_accessed = ?` CAS predicate so a racing `record_access`/`intelligent_merge` no longer gets clobbered by a stale snapshot. New `pending_grayzone_jobs` SQLite table persists gray-zone dedup pairs inside the store transaction; drained at startup so the post-COMMIT enqueue window is no longer silent data loss. `session_artifacts.episode_id` backfilled on startup to heal stop-hook orphan episodes.
- **Algorithms (principled, data-driven)**: alpha optimizer returns None on zero-variance events (preserves prior instead of biasing to 0.0); CC fusion skips tied channels instead of awarding max to all; survival falls back to Ebbinghaus when `event_count == 0`; MMR handles all-negative relevance scores correctly; expanded queries deduped inter-variant as well as against original; expansion thread is cancellation-aware.
- **Security**: REST + proxy signal handling (Ctrl-C + SIGTERM graceful shutdown), GUI responses carry CSP / X-Frame-Options / nosniff / Referrer-Policy, Gemini endpoint scheme validation + retry with exponential backoff + Retry-After, `/api/memories` read gate aligned with `/api/artifacts`, proxy `token_eq` hashes both sides to close length leak, max_input_chars default 0 resolves to 1M-char cap on large-context models instead of unlimited.
- **Storage**: vec_memories DELETE fatal inside transaction (no more ghost embeddings), symmetric HNSW remove / update mark_dirty, session buffer file capped at 16 MiB, `feedback_events` prune ignores stale consumers.
- **GUI/REST polish**: polling interval is now reactive to Settings slider, Run Fix requires confirmation, Graph relation colors match the real server enum, server version shown dynamically via new `/api/version`, Memories delete errors surfaced in a toast, Brain page memoir exports parallelized via `Promise.all`.
- **Cleanup**: WebSocket mirror `assistant_text` capped at 200 KB matching stream_response; path-traversal guard rejects `..`/`//` segments before routing; `consolidate_atomic` / `consolidate_topics_atomic` gated behind `#[cfg(test)]` to close the latent trap; dedup containment direction preserved so new-contains-old supersedes old instead of merging into it.

## v0.18.0 highlights (2026-04-17)

- **Codex subscription proxy Phase C/D**: `codexsubp` (recommended loopback) + `codexsubpws` (experimental WS-first) entrypoints via `rein init --proxy`. `chatgpt_base_url` set to `http://127.0.0.1:PORT/backend-api` (v0.20.1 fix: removed `/codex` suffix — Codex hard-codes `/codex/` in analytics URL and uses `contains("/backend-api")` for `wham/apps`, so trailing `/codex` causes double-prefix 404s). `/api/codex/*` path family also accepted.
- **Security hardening (28 fixes, 29 regression tests)**: WS deflate-bomb cap (1 MiB), JWT `exp` validation + redact helper, `/api/artifacts` `require_read_token` gate, `expand.rs` prompt-injection defense, rerank strict validation, KM degenerate-curve early-return, HDBSCAN single-point guard, deterministic tiering reservoir, dedup `Option<f32>` API for both-empty sets, adaptive cache TTL.
- **New config**: `config.search.strong_signal_{ratio,single}`, `config.adaptive.cache_ttl_secs`.

## Build & Test

This is a 2-crate Cargo workspace since v0.21 A1: `crates/rein` (main) + `crates/rein-macros` (proc-macro for `#[op]`).

```bash
cargo build -p rein               # Debug build of main crate
cargo test --workspace            # All tests across both crates must pass
cargo build -p rein --release     # Optimized binary (~7MB)
cargo install --path crates/rein  # Install to ~/.cargo/bin/rein
docker build -t rein .            # Docker image (~165MB), build context = workspace root
```

## Directory Structure

```
src/
├── main.rs          # CLI entry point (clap subcommands, 20+ commands)
├── commands.rs      # CLI command handler bodies (extracted from main.rs)
├── lib.rs           # Public API re-exports
├── config.rs        # Configuration loading (TOML + env), includes [extract] section
├── ops/             # Shared business logic (modularized)
│   ├── mod.rs       # Ingestion, GC, topic utilities, re-exports
│   ├── adaptive.rs  # M2-M6 adaptive pipeline, alpha learning, clustering, tiering, cluster profiles for UI
│   ├── dedup.rs     # Dedup strategies, merge, batch dedup (cluster-grouped, ANN fallback for None bucket)
│   └── consolidation.rs # Topic consolidation, cleanup orchestration, summary normalization
├── init.rs          # Auto-configure MCP clients (JSON + TOML)
├── types/           # Memory, Importance, Embedder trait, errors (incl. Extract variant)
├── store/
│   ├── sqlite.rs    # Core CRUD, FTS, vector search, decay, auto_link, organize, recent
│   ├── memoir.rs    # Knowledge graph CRUD, traversal, export
│   ├── knowledge.rs # Knowledge units, evolution, linking, organizing
│   ├── quality.rs   # Self-learning quality scoring, pruning, recall tracking
│   ├── schema.rs    # DDL, migrations, model-change detection
│   ├── migrate.rs   # QMD import, reindex
│   ├── fts.rs       # FTS5 search with sanitization
│   ├── vec.rs       # sqlite-vec operations
│   ├── hnsw.rs      # HNSW approximate nearest neighbor (usearch)
│   ├── tantivy_fts.rs # Tantivy BM25 full-text search (BooleanQuery topic filter)
│   ├── jieba_tokenizer.rs # Custom Tantivy tokenizer: jieba-rs word segmentation + CJK bigrams
│   ├── adaptive.rs  # Feedback event sourcing, AdaptiveState cache, per-consumer offsets
│   ├── hdbscan.rs   # Pure Rust HDBSCAN clustering (dendrogram → condensed tree → EOMBST)
│   └── tiering.rs   # Three-tier memory (Hot/Warm/Cold) with streaming quantile estimator
├── embed/
│   ├── gemini.rs    # Google Gemini embedding API
│   ├── omlx.rs      # OMLX local embedding (OpenAI-compatible)
│   └── cache.rs     # Embedding cache with TTL
├── search/
│   ├── recall.rs    # 3-channel recall pipeline (FTS + Vector + KG) + evidence-aware rerank + RRF/CC fusion + R2 rerank
│   ├── classify.rs  # Query routing (Episodic/Temporal/Preference/ExactKeyword/Semantic/Exploratory)
│   ├── kg_search.rs # KG retrieval: concept FTS + BFS "land and expand" with temporal filtering
│   ├── rerank.rs    # Multi-feature reranker (8 features, learned weights from M1/M2)
│   ├── rrf.rs       # Reciprocal Rank Fusion + Convex Combination
│   ├── scoring.rs   # Ebbinghaus decay + KM survival curve scoring
│   ├── warmup.rs    # Background warmup: embeddings + HNSW/Tantivy rebuild
│   ├── chunker.rs   # Semantic text chunking
│   ├── alpha_optimizer.rs # Counterfactual offline alpha optimization for CC fusion (now includes KG/episode/support/diversity signals)
│   ├── expand.rs    # Query expansion (Gemini Flash Lite / OMLX dual backend) → 2-3 query variants
│   ├── rerank_llm.rs # LLM reranker (Gemini / OMLX) + strong-signal bypass
│   ├── mmr.rs       # Maximal Marginal Relevance re-ranking for result diversity
│   └── survival.rs  # Kaplan-Meier non-parametric survival analysis for adaptive decay
├── extract/
│   ├── llm.rs       # LLM extraction (Gemini + OMLX/Ollama), fallback to patterns
│   ├── postprocess.rs # Rule-based post-processing (date keywords, preference tagging, knowledge update)
│   ├── patterns.rs  # Rule-based keyword scoring (fallback when LLM unavailable)
│   ├── hooks/       # Hook commands + async pipeline
│   │   ├── mod.rs   # Hook orchestration (post, compact, prompt no-op, stop)
│   │   ├── queue.rs # Async memory queue (file-based, flock-protected, crash-safe)
│   │   ├── working_set.rs # Project-scoped memory surfaces (working set + always-on index)
│   │   ├── persist.rs # Memory persistence + working-set updates
│   │   ├── parsing.rs # JSON payload extraction, agent detection
│   │   ├── buffer.rs  # Session buffer I/O
│   │   └── scoring.rs # Signal scoring and filtering
│   ├── dedup.rs     # Similarity (hybrid CJK tokenization: jieba-rs + bigrams, Jaccard + containment, hot-path cluster-aware hints)
│   └── intelligent_merge.rs # LLM-driven semantic verdict classifier (opt-in: ignore/update/merge/create_new for gray-zone cases)
├── sync/
│   ├── supermemory.rs # Supermemory v4 API client
│   ├── auto_memory.rs # ~/.claude/ file scanner
│   └── validate.rs    # Cross-source validation
├── proxy/
│   ├── mod.rs       # Transparent proxy server (record-only, dedicated store thread)
│   ├── provider.rs  # Provider detection (Anthropic / OpenAI, extensible for Gemini)
│   ├── anthropic.rs # Anthropic /v1/messages format handling
│   ├── openai.rs    # OpenAI /v1/chat/completions format handling
│   ├── policy.rs    # Extraction policy decisions
│   └── extract.rs   # Async response extraction + queue integration
└── mcp/
    ├── server.rs    # MCP server (31 tools, stdio + HTTP/SSE + GUI)
    ├── rest.rs      # REST API layer (33 inventory routes + 2 legacy derived)
    ├── tools.rs     # Tool parameter structs
    └── compact.rs   # Output formatters

gui/                 # Neural Wiki GUI (React 18 + TypeScript + Tailwind + Vite)
├── src/
│   ├── App.tsx      # Router + QueryClientProvider
│   ├── api/         # Fetch wrapper, TypeScript types
│   ├── hooks/       # TanStack Query hooks with configurable polling
│   ├── components/  # Layout (icon sidebar + vitals header)
│   └── pages/       # 8 pages: Dashboard, Brain, Memories, Adaptive, Graph, Timeline, Artifacts, Settings
└── vite.config.ts   # Dev proxy + manual chunks for react/charts/graph vendors

Dockerfile           # Multi-stage build (rust:latest → debian:trixie-slim)
docker-compose.yml   # One-command deployment
```

## Key Invariants

- All SQL uses parameterized queries (except vec table DDL which uses usize)
- FTS5 queries sanitized via `sanitize_fts_query()`
- LIKE queries escape `%` and `_`
- HTTP server requires REIN_HTTP_TOKEN for non-localhost bind
- Dedup threshold: per-cluster adaptive via A1 (P90 intra-cluster similarity); 0.70 global fallback. All paths (store, batch, vec dedup, CLI, MCP) use `get_dedup_threshold(cluster_id)` via `ops::effective_dedup_threshold()`
- Intelligent merge (opt-in via `[intelligent_merge] enabled = true`): LLM pre-flight classification of gray-zone (0.50–0.85 sim) pairs chooses ignore/update/merge/create_new. Pre-flight runs OUTSIDE `BEGIN IMMEDIATE` to avoid holding the write lock. Every verdict is logged to `dedup_decisions` with `operator='llm_verdict'`; Update/Merge snapshot the pre-merge existing memory into `memory_evidence` so the prior version is recoverable.
- Provenance lives in `memory_provenance` (`store/provenance.rs`, schema v5), written only by server code, one row per `(memory_id, agent, project, origin)`. Rows are written inside the transaction of the memory write, at four places: the manual store op, hook persist (the queue worker, `extract/hooks/persist.rs`) and ingest (`rein_ingest_session`, `POST /api/ingest_session`, `rein ingest`) go through `store_with_dedup_from` / `store_with_dedup_from_all`, which record on whichever memory the write resolved to; the `update` op records its caller on the memory it rewrote, and only when the stored content actually changed. Each of them also records on the live tip when that memory is already superseded. `origin` says how the row was established: `hook` — agent label and project determined by rein's own hook runtime on this machine; `local` — a manual store, update or ingest by a local process (CLI or stdio MCP), with that process's runtime label and checkout (`extract/hooks/project.rs`); `client` — the name the MCP client reported about itself in `clientInfo.name`, not verified; `claimed` — a label supplied as a request parameter or carried inside submitted data (the ingest `agent_label` parameter, `session.source_agent`), recorded in addition to the caller's own row when the caller is known, and alone otherwise, and also what the hook queue records for a queue line written by an older build and for a `hook` or `local` entry merged onto text its source did not capture (below); `backfill` — derived by the v5 migration from historical `agent:` keywords. Rows are copied, keeping their origin, by `mark_superseded` (onto the live tip, and onto the superseding row itself when that intermediate row is not the tip; this covers the store's Supersede and MergeIntoMany outcomes, `apply_n_merge` and the supersede branch of `apply_evolution`), by consolidation (onto the replacement) and by the refine branch of `apply_evolution` (the new memory's rows onto the memory its text was appended to). The `memory_provenance_memories_ad` trigger deletes a memory's rows with the memory. Keywords are never read as provenance at runtime: the v5 backfill is the one place they were read, and its rows are marked `backfill`; the `agent:<label>` keyword on extracted memories is kept for search only. Stores, updates and ingests over REST or the HTTP MCP server record nothing from the server's own environment or working directory, and proxied traffic names nobody (a proxy job is queued with an empty contributor list). Every job this build queues in the hook queue (`extract/hooks/queue.rs`) carries its contributor list (`provenance`: the hook's label and project with origin `hook` for a hook job, the caller's entries for an ingest job, nothing for a proxy job; agent labels collapsed, equal entries listed once, no `claimed` entry next to a `hook` or `local` entry for the same collapsed agent and project, at most 32 entries) and `hook_captured` (`true` or `false`: whether the event that queued the job, or the last event whose text replaced the job's text, came from one of rein's hook entry points; an older line that takes a contributor without a text change is rewritten with `false`; only the presence of the field is read, no decision depends on its value); the worker records every entry of the list. Older queue lines: a line with neither field was written by rein 1.5.x, which queued hook, ingest and proxy jobs in the same shape, so its `agent_label` and `project` are recorded as one row with origin `claimed`; when the label is the `manual-ingest` fallback the agent is left empty, so such a line records nothing without a project and one `claimed` row with an empty agent and that project when it has one. A line with a list but no `hook_captured` was written by an earlier v1.6.0 development build: its entries are recorded with `hook` and `local` turned into `claimed`. Reading: a queue line is a job exactly when the keys rein 1.5.x knew parse as they did there; `provenance`, `hook_captured` and `project` are picked out of the line unparsed and each is read on its own afterwards, so no syntactically valid value in them makes the line unreadable. One of these keys reads as absent when it occurs more than once on the line or when its value does not read as the expected type (a wrong type, `null`, nesting past the parser's depth limit, a number out of range, a string with a lone surrogate): an absent `provenance` means the line's label is recorded as `claimed`, as above, an absent `hook_captured` means the list is treated as an earlier development build's, and an absent `project` means no project. A `provenance` list keeps only the entries that are JSON objects and parse as a contributor (string-or-null `agent` and `project`; an `origin` that is not a known string is `claimed`); an entry that is an array, a scalar or `null`, or an object that does not parse (wrong-typed or repeated `agent` / `project`, a value in `origin` the parser rejects), is left out. The pre-v1.6.0 keys are as strict as they were. The three dedup steps (the recent-events check, the covered-by-pending check and the pending extension replace) decide exactly as before v1.6.0, so who captured a text never causes a second extraction: none of them compares the project, the contributor list or `hook_captured`, the preview-similarity path of the recent-events check and the extension replace compare the exact agent label, and the full-text path of the recent-events check and the covered-by-pending check compare no label. Contributors of an event that is not queued are merged, under the queue lock and only into a job that is still in the queue file: an event covered by a pending job goes onto that job; an event whose longer text replaces a pending job's text goes onto that job; an event suppressed by the recent-events check goes onto the newest pending job whose text is byte-identical to the event's, else the newest whose text has the event's text as a byte prefix, else the newest whose text is a byte prefix of the event's — a job that only resembles the event gets nothing. Merging never changes the job's `agent_label` and `project`. One trust rule decides origins, with no exception for who queued what: an entry keeps `hook` or `local` on a job only while the text its contributor supplied is byte-identical (after secret redaction) to the text the job holds. So when the job keeps its own text (covered, or suppressed and credited), the event's entries keep their origins only if the event's text is byte-identical to the job's, and otherwise its `hook` / `local` entries are added as `claimed`; when the event's text replaces the job's, the list is rebuilt as the event's entries with their origins, then the job's `hook` / `local` entries turned into `claimed`, then the job's other entries in the order they had, and `hook_captured` becomes the event's value. Whenever a list is built or changed, a `claimed` entry is dropped if the list holds a `hook` or `local` entry for the same collapsed agent and project (so a growing transcript from one agent in one project keeps a single `hook` entry); `client` and `backfill` entries and a `claimed` entry for another agent or project are kept. Cap: a `hook` or `local` entry arriving at a full list replaces the last `claimed` entry in list order, whatever that entry supplied; it is dropped when the list holds no `claimed` entry, and an entry of any other origin arriving at a full list is always dropped. List order is arrival order except after a text replace: that rebuild pushes the event's entries, then the job's formerly trusted entries (as `claimed`), then the rest, and whatever does not fit is dropped from the end of that order, which can include formerly trusted entries when there are more than the cap allows. Failures: a line that takes a contributor is rewritten through a temporary file and a rename, without syncing to disk, as before v1.6.0. A suppressed event reads the queue file once, looks only at the `text` of each line, parses the one matching line as a job and writes nothing when that job's list does not change. If the temporary file cannot be created or written, or the rename fails, a covered event still returns `CoveredByPending` and a suppressed one `SuppressedDuplicate` (logged at debug, contributor not recorded, queue file unchanged), while the extension replace returns the error to its caller, as it did before v1.6.0, with the pending job unchanged. Known limits: `rein upgrade` and the session buffer flush can mix text from several authors under one contributor; the contributor of a suppressed event is not recorded anywhere when the earlier job has already been extracted or is in flight with a worker, or when no pending job matches its text exactly or by prefix; a `claimed`, `client` or `backfill` entry that arrives at a full list is not recorded, nor is a `hook` or `local` one when the list holds no `claimed` entry; a pending line written by a v1.6.0 development build that already wrote `hook_captured` is read as written, including `hook` entries that build merged under its older rule. `memory_provenance` has one reader, the hub push (next item), which sends a memory's contributors with it. After upgrading, every running rein process must be restarted: a 1.5.x process that rewrites a queue line drops the new fields, and that line then records its label as `claimed`.
- Hub sync, device side (`crates/rein/src/hub/`, schema v6, off until `rein hub enable`; `rein sync`, `src/sync/` and `[sync]` are Supermemory and unrelated). The detailed description is the "Hub Sync" section of `docs/manual/06-operations.md`; keep it in step with the code. The rules:
  - The four `hub_outbox_*` triggers only mark an id in `hub_outbox` and decide nothing. A missing `hub_state` row never aborts the user's write. A missing `hub_state` or `hub_outbox` table does, on every database, enabled or not: inserts into and deletes from `memories`, and updates of a mirrored column, fail with "no such table". Every open that initialises the schema (`SqliteStore::new`, `in_memory`, `from_conn_checked`; not a pool connection from `pool::open_conn`, nor `SqliteStore::from_conn`) recreates a missing hub table (empty), index or trigger (`heal_hub_tables` in `store/schema.rs`: two reads and no write when nothing is missing, and no write inside a caller's transaction). When it recreates a table it writes `hub_state.healed_at`, which `rein doctor` reports until `rein hub enable` removes it (on a hub database: until `rein hub server enable` does; there the `hub_server` check reports it). A rebuild of `memories` must recreate the triggers, and a migration that renames or drops a hub table must update or remove that heal.
  - Every decision is made at push time, from the memory's current state and `hub_sent` (`outbox::resolve_to_send`). A dry run writes nothing.
  - `?` (`MAYBE_HASH`) is written to `hub_sent` in the transaction that draws the item's `rev`, and synced to disk, before the request leaves. A mark for an item that never left is taken back.
  - Settle by `(memory_id, seq)`, also where a page's rows that need no item are settled in one transaction: an entry marked again meanwhile survives. A real change (trigger or `note_*`) always takes a fresh `seq`.
  - No transaction is open while a request is in flight.
  - The last look re-validates every item just before its request is sent.
  - Code-side notes (`note_superseded`, `note_resurrected`, `note_forgotten`) are gated on whether hub sync was ever used, not on the switch alone. Ask that only through `state::ever_enabled`: an `ever_enabled` row with any value but the text `0` is enabled, so a damaged value fails safe, and so is `enabled` holding the text `1`, so a lost `ever_enabled` row fails safe while the switch is on; with neither, hub sync was never enabled. (`state::ever_enabled_is_damaged` is the one other reader of the row: it reports a value other than `1` to `rein doctor` and decides nothing.) All but the forget note never fail the caller.
  - Forget is atomic with its delete (`SqliteStore::delete_forgetting`) and fails as a whole if its note cannot be written.
  - A replaced id that the hub holds or may hold waits for its live successor's upsert, which names it. A forgotten id never waits. The one other exception: an id the hub named in `not_removed` gets an item of its own in that same push, resolved without the defer rule (`outbox::resolve_undeferred`) and not held back by the last look, unless the push stopped or reached its item limit; then the next push does it.
  - Reconciliation (`outbox::reconcile`) runs at `rein hub enable` and once a day at the start of a real push, always under the push lock. It adds rows and list entries, and a list it appends to is rewritten from the ids that could be read in it (what else it held is lost, with a WARN). It never reorders pending rows, never writes `hub_sent`, and runs a fixed number of statements when there is nothing to append.
  - The hub must: ignore an item whose `rev` is not above the last one applied for that (device, id), answering `stale` with the `rev` it has; keep that `rev` after removing the id; apply a `supersedes` removal only when the item's `rev` is above the id's last `rev`, and otherwise name the id in `not_removed`.
  - `supersedes` and `hub_state` values are read tolerantly (`outbox::read_supersedes`, `state::get`), and no JSON function runs on them in SQL. So are the other columns of an outbox row (`outbox::read_pending`): a `seq` of the wrong type or above `outbox::SEQ_CEILING`, or a `forgotten` of the wrong type, moves the row to the tail with a fresh integer `seq` and a `forgotten` written again (0 while the memory has a row, 1 once it has none), and a `memory_id` that is not text deletes it; each is counted in `errors` once (`outbox::set_aside`, by `rowid` and only while the row still holds the `seq` and `memory_id` that were read). No value stored in `hub_outbox` or `hub_state` fails the walk's reads of them; a row of `memories`, `hub_sent` or `memory_provenance` that cannot be read fails that entry's resolution, which skips the entry.
  - A page's rows that need no item are settled in one transaction; if it fails they are settled one by one and a row that still fails moves to the tail (`outbox::settle_nothing`); a database locked by another connection is returned as the error instead.
  - A request that got no answer within the time one request is given (`PushError::Timeout`: the total deadline, which includes sending the body; never a connection that could not be made) makes the next push send smaller requests: half the items and half the item bytes of the request that timed out (`push::RequestLimit`, kept in `hub_state.request_limit`), doubling again only after a push that ran to its end with every request answered (`stopped` is `None`). Nothing else changes the size. A request of one item that times out moves the item to the tail, stops the push, and records `hub_state.slow_item_at`; nothing is skipped: the next push walks the whole queue again, that item last. `rein hub status` and `rein doctor` show the note until a push went through the whole queue. While such an item cannot get through, every push ends `unreachable` after its 30 seconds and the size never grows back (documented cost, `docs/manual/06-operations.md` "When a request gets no answer in time"). `rein hub enable --moved` / `--reset` remove `request_limit` and `slow_item_at`. `hub_state.slow_item` is not read; a push and `rein hub enable` delete the row. A 200 with fewer results than the request held items (the hub stopped at a busy database, or failed an item) is applied as far as it goes and then stops the push as `unreachable`, without growing the size or clearing the note. HTTP 403 is `PushError::Forbidden` (result `forbidden`), not a refused token: a hub answers an unknown token with 401.
  - INFO/WARN logs and errors returned to callers carry no memory id, URL, token, agent label, memory text or hub-supplied text.
  - Tests talk only to loopback stubs started inside the test, and pin the token (`push::TokenSource::Fixed`) instead of changing the process environment.
- Hub sync, hub side (`crates/rein/src/hub/server/`, tables of schema v7; a database is a hub after `rein hub server enable`). The detailed description is the "Running A Hub" section of `docs/manual/06-operations.md`; keep it in step with the code. The rules:
  - Whether a database is a hub is asked through `server::is_hub` only (`is_hub_for_write` on the write paths): the `hub_state.role` row exists, whatever it holds, or `hub_devices`, `hub_uploads` or `hub_groups` holds a row. Nothing caches the answer. A database is a device or a hub, never both, and a hub starts empty.
  - `hub_uploads` is the truth and `memories` is derived from it. On a hub every ordinary write entry point of `SqliteStore` for `memories` refuses with `server::write_refusal`, the adaptive pipeline and the background workers return at their gate, and `store/derived.rs` is the one path that writes a memory. Only `hub::server::ingest` and `hub::server::operate` call it.
  - A derived row is replaced (delete and insert), never updated, inside the transaction that changed its uploads: one `BEGIN IMMEDIATE` per pushed item, per operator forget, per batch of a device purge, and one for `disable --purge`. No reader sees a group half applied. Tantivy and HNSW are brought up to date after the commit and never fail the answer. The same transaction records what is still to do for them: a `hub_state` row `reindex:<memory id>` per changed memory (`ingest::note_reindex`, written by `ingest::rederive`) and `scrub_pending` for a removal on request (`ingest::note_scrub`). `ingest::settle` does the work and removes a record only while it holds the value that was read. It goes through every `reindex:` record, `ingest::REINDEX_PASS` at a time, with Tantivy and HNSW recorded as done separately (a record whose Tantivy half is done carries `ingest::TANTIVY_DONE` and stands for HNSW alone); a writer that stays locked leaves the records and does not mark the index dirty. It returns what the database still records (`ingest::pending`, also behind `rein hub server status` and the doctor warning). It runs after every operator removal command, which tries again for up to five seconds while work is left (`ingest::settle_before_reporting`), and at server start, before the background warmup and again after it, also after one that panicked (`ingest::settle_at_start`, `start_background_work` in `mcp/server.rs`); a request ends with the index half only (`ingest::receive_answering_first`), and waits neither for the index gate (when another thread holds it the records stay) nor for another process: a quarter of a second for Tantivy's writer and not at all for the HNSW lock (`store::derived::IndexWait`), with the records left and no index marked dirty. Whenever a request leaves anything recorded, whatever its answer (200, a stop at a busy database, 401), the handler calls `ingest::settle_later`: one thread per database, which stays queued until its `settle` returned, looks at the records again under the queue's lock before it ends, and tries again with a doubling wait (a quarter of a second up to a minute) while work is left; a thread that ends by a panic takes itself out of the queue. A running HTTP server also looks at the records once a minute (`look_for_hub_work` in `mcp/server.rs`, `ingest::settle_later_if_pending`: a read-only connection, hub or not, since only a hub writes such records) and starts that thread when none is queued, which is what finishes the work a removal command on the command line left; the look never wakes a thread that is waiting. `refresh_derived_hnsw` asks whether a memory has a vector row once it holds the HNSW lock. Whoever adds a path that writes or removes a derived row must go through `rederive` or write the record itself.
  - `derive::derive` is pure: no clock, no randomness, no I/O, and its output does not depend on the order of the uploads. A group is the held uploads whose content is identical after trimming whitespace (`derive::group_key`); nothing merges near-duplicates.
  - Rev rules: an item is applied only when its `rev` is above the last one recorded for `(device, origin_id)`, else `stale` with the recorded `rev`; the `rev` outlives the upload; a `supersedes` id is removed only by a higher `rev`, else named in `not_removed`. An answer is written only after its transaction committed; an item that fails has no answer. An item is applied only while its device has a row that is not revoked, asked inside the item's transaction (`ingest::device_is_active`); a request stops at the first item that finds it otherwise (401) and at the first item that finds the database busy (200 with the results so far). A request holds at most `ingest::MAX_REQUEST_ITEMS` items; a device sends at most `push::MAX_REQUEST_ITEMS`, and the hub's bound must stay above what fits into `push::MAX_REQUEST_BYTES`.
  - A removed upload keeps `(device_id, origin_id, rev, state, removed_at)` and no text; audit rows never hold text. Forget is per device. The operator's forget keeps the record's `rev`.
  - A forget (device, `upload forget`, `device purge`, `disable --purge`) runs the scrub steps (`ingest::keep_no_deleted_text` before the write, `ingest::scrub_after_forget` after the index refresh, through `ingest::settle`), and `scrub_tests.rs` pins by a byte search what is and is not removed. The scrub is of use only once the forgotten document is deleted in Tantivy, so `settle` reads the scrub record first, does the index work, and runs the scrub and removes the record only when Tantivy was brought up to date for every record it read, and only while the record still holds the value read first: a forget committed meanwhile keeps its own record, and a Tantivy refresh that could not be done keeps both. Do not reorder these. The HTTP handler answers first and has the scrub run on the background settle's thread (`ingest::settle_later`); everything else runs it before returning, and the operator commands print what is left (`operate::render_left_after`). A scrub that could not finish (a blocked checkpoint, a locked index writer) stays recorded and is tried again by that thread and by the next `settle`; a try that fails is logged at DEBUG, and the thread says once at WARN that work is left. Every connection to a hub runs with `secure_delete` (`store/pool.rs`).
  - A device token is accepted only in `Authorization: Bearer`, only for `POST /api/sync/push`, resolved once per request with no cache (`mcp/device_push.rs`); only its SHA-256 is stored. The lookup runs on the blocking pool through a read-only connection that initialises nothing, at most `MAX_DEVICE_LOOKUPS` at once (503 beyond that), and a token that is not of a token's form opens nothing. A push without a device gets the one JSON 401 from the server before the policy's decision. The handler requires the device the server resolved, so no other credential opens the route. Nothing in the body names the device.
  - One push per device and database is applied at a time, and at most `rest::most_pushes_in_flight()` per database (the available parallelism, two at least); a push beyond either is answered 503 with nothing applied (`rest::take_push_slot`). A device takes 503 as "try later" and pushes one request at a time, so it never meets the first bound by itself.
  - The HTTP server (`mcp/server.rs`, every rein HTTP server: MCP, REST, GUI, hub) accepts a connection only while a permit is free (`accept_loop`); `run_http` first raises the soft open-file limit to the hard one, on Apple targets to `kern.maxfilesperproc` at most, and never lowers it (`raise_descriptor_limit`; children started later inherit it: only rein's own worker and `ps`); the number comes from the open-file limit (`connection_cap`: what the process can open, `descriptors_usable`, less what is open at start, three per database connection that is not a request's own (the pools and `MAX_DEVICE_LOOKUPS`), the files a Tantivy rebuild holds open at once (`tantivy_fts::descriptors_while_writing`; a segment that is only read is mapped and holds none) and two for HNSW, divided by `DESCRIPTORS_PER_CONNECTION` (4: a socket, and the store a request in flight opens with `ReinConfig::open_store`, which is a connection of its own every time); a limit that leaves nothing serves one at a time with a WARN; not counted are sockets to an embedding or LLM provider and the further requests in flight on one HTTP/2 connection, for which the server sets no stream limit of its own (hyper's default; cleartext prior knowledge only): a device cannot use that (one push slot per device taken before the store is opened in `rest::api_sync_push`, lookups bounded by `MAX_DEVICE_LOOKUPS` and reserved), an anonymous caller opens a store only under `oauth` (the `/oauth/*` handlers and `oauth::verify_bearer`, all synchronous) or `public`, the owner and approved clients can); `run_http` counts before it starts the background warmup, whose rebuild would otherwise be counted both as open descriptors and in the index reserve. With no permit free it accepts nothing (128 clients wait in the listen backlog; beyond it a connect is reset on macOS) and counts into one WARN line per ten minutes (count and permits, no address). After an accept error it waits (`ACCEPT_RETRY_FIRST`, doubling to `ACCEPT_RETRY_MOST`) and counts into one WARN line per ten minutes; `rein proxy` runs the same loop without a bound (`accept_proxy_connections`). `serve_http_connection` closes a connection without a first request head after 30 s, an idle HTTP/1 connection after 100 s, and an HTTP/2 connection whose peer does not answer a ping (sent after 100 s without a frame) within 30 s; a live idle HTTP/2 connection is bounded only by the permits. A connection error is logged at DEBUG. Anything that reads a request body before it knows who is asking must bound it; `DELETE /api/session` reads none.
  - A hub is served only under `bearer_required` or `oauth`: `run_http` refuses to start on a hub under `loopback_only` or `public` (`server::start_refusal`), and `rein doctor` fails `hub_server` for such a config. Behind a proxy on the same host every caller connects from loopback.
  - Removing a derived row scans no table: `clean_derived_memory_refs` leaves out the passes over `memories` because no writer of `related_ids` or `superseded_by` runs on a hub, and the `memories_au` / `memories_ad` triggers find the full-text rows through the index (schema 8). `an_edit_costs_no_more_on_a_hub_that_holds_5000_memories` pins it by counting SQLite's work. A new writer of either column on a hub breaks the first half.
  - No embedding runs in the request path. Vectors come from `backfill_missing_vec_rows` at server start and after `rein gc` on a hub (`server/vectors.rs`); it must never change a memory row.
  - No trigger on `memories` names a hub server table, and nothing recreates a missing one: ordinary memory writes must work without them.
  - `rein hub server verify` must stay clean after any sequence of pushes, operator commands, `rein gc` and backfills.
  - INFO/WARN logs of the hub code and errors returned to callers carry no memory id, device token, agent label, memory text or path. Of the code a hub shares with every database, three places were brought under that rule and write a fixed sentence at WARN and the id, path or error text at DEBUG: `backfill_missing_vec_rows` in `search/warmup.rs`, the migration lock in `store/schema.rs` and the pool fallback in `ReinConfig::open_store`. Not under it: the side-index rebuilds and the staging cleanup in `search/warmup.rs` (`populate_tantivy`, `populate_hnsw`, `cleanup_*_staging`), which a hub's server start runs too and which still put an error's text at WARN and a staging file's path at INFO.
  - An operator command that refuses changes nothing; the scrub setup, which writes the full-text index's delete mode into the database, runs inside the command's transaction once every check that can refuse has passed.
  - What a device supplied is printed through `server::printable` in text output (`rein hub origin`, `rein hub device list`); nothing is rejected at ingest for it.
- Single-memory deletion (`SqliteStore::delete`, `rein_forget`, CLI delete) wraps row delete + JSON-array ref cleanup (`concept.source_memory_ids`, `memory.related_ids`, `episodes.memory_ids`) in one `BEGIN IMMEDIATE` so partial failure rolls back atomically
- CJK lexical dedup uses `jieba-rs` word segmentation plus character bigrams
- Vector dimensions: configurable (default 3072)
- FTS5 tokenizer: unicode61 (CJK support)
- Per-request connection model: each MCP request opens its own `SqliteStore` with `SQLITE_OPEN_FULL_MUTEX`
- `store_with_dedup` uses `BEGIN IMMEDIATE` to prevent concurrent dedup races
- `store_with_dedup` may infer cluster hints from local embedding cache, but must never trigger remote embedding calls on cache miss
- HNSW and Tantivy side indexes are updated on every store/update/delete (fire-and-forget)
- Warmup always rebuilds HNSW and Tantivy indexes before processing new embeddings
- LLM extraction falls back to rule-based patterns when provider is unavailable
- Tantivy writer lock failure → graceful skip (side index, not critical)
- Tantivy/HNSW rebuild uses flock to prevent concurrent corruption
- Proxy is record-only (no request modification); extraction via async queue
- Tantivy topic filtering uses BooleanQuery at index level (not post-filter)
- Auto-link creates bidirectional related_ids on store
- `max_input_chars=0` only allowed for known 1M-token Gemini models (safety fallback to 16K)
- Beta values read from `MemoryLayer::beta()`, not hardcoded
- Codex hooks use official stdout JSON only: SessionStart/UserPromptSubmit context injection is opt-in via `[hooks.codex]`, PreToolUse/PermissionRequest guardrails are deny-only, and diagnostic logs must go to stderr.
- MCP `inputSchema` is the portable subset only (`ops::mcp_schema`): every `#[op]` params type goes through `mcp_schema_for` — subschemas inlined, no `$ref`/`$defs`, no root `oneOf`/`anyOf`/`allOf`, no `const`, no `format`, no `not`/`if`/`dependentSchemas`; `type` arrays only as `[x, "null"]` (the one form every client handles — Gemini CLI rewrites it to `nullable: true`), so optional fields keep admitting an explicit null. Clients (Claude Code, Claude Desktop, Cursor, Gemini, Codex) each re-encode the schema for their LLM and flatten anything outside that subset to "undeclared" (then stringify the values). A manual `JsonSchema` impl with variants must be a FLAT object with a selector field (see `FeedbackParams`). `mcp_tool_schemas_are_portable_across_clients` enforces this for all tools. On the receive side `call_tool` first invokes the op with the payload as sent; only when the op rejects it at deserialization does it decode string- or float-encoded typed params against the advertised schema (`coerce_args`, recursive) and retry once, logging a WARN that names the client-side bug — a payload the op accepts is never rewritten. Not covered: recursive params types (lint rejects them) and OpenAI strict-mode function schemas.
- Log lines never carry memory or prompt content at INFO/WARN — log lengths or ids (`query_len`, `summary_len`, memory id). Hot paths such as the A12 holdout pass issue tens of thousands of recalls per tick; one `%query` field turned the launchd stderr log into ~1 GB of memory text.
- Post-store processing (auto_link, evolve) only runs on newly created memories, not merges
- postprocess enriches keywords only — caller-supplied topic/importance are authoritative
- `/api/memories/:id` is backward-compatible: top-level memory fields remain, plus nested `memory` and `evidence`
- Recall is canonical-first: default result objects are canonicals, while evidence is previewed in recall and expanded on demand
- STM→LTM promotion uses survival-curve-derived thresholds when cluster curves exist, with a fixed fallback otherwise
- Large `cluster_id=None` dedup buckets use ANN candidate generation before pairwise comparison
- Summary display is layered: canonical summaries may be longer, while APIs/UI can expose `summary_short` for list views
- Adaptive status now exposes cluster-level dedup/admission/promotion decisions for the GUI
- Adaptive status now exposes `cluster_profiles` for per-cluster dedup/admission/promotion inspection
- M2 per-cluster alpha keys use format `"<query_type>:<cluster_id>"` (e.g. `"semantic:5"`); these are cleared on recluster via `retain(|k, _| !k.contains(':'))`
- M3 global prior survival curve stored as `"survival_curve:global"` in adaptive snapshot; `recall.rs` must skip `parse::<u32>()` for this key and branch on string `"global"` first
- AdaptiveState `save_snapshot` uses CAS retry (max 3 attempts): read-merge-write with version predicate; fails with `ReinError::Config` after exhaustion — do not swallow this error

## Common Pitfalls

- Don't add async to MemoryStore trait methods (they're intentionally sync)
- Don't use reqwest::blocking inside tokio — use tokio::task::block_in_place
- String slicing: always use .chars() for CJK-safe truncation, never byte indexing
- DOT export: use escape_dot() for all user-provided strings
- Cross-memoir links are forbidden (validated in add_link)
- LLM JSON output may be wrapped in code fences — use `strip_code_fences()` before parsing
- Some local models don't support `response_format: {"type": "json_object"}`
- BFS traversal must filter expired links (valid_from/valid_until)
- KG search seeds by concept ID, not name (avoids cross-memoir collision)

## Environment Variables

GEMINI_API_KEY, SUPERMEMORY_CC_API_KEY, REIN_HTTP_TOKEN, REIN_DB, REIN_LOG, REIN_SSE_BIND, REIN_SSE_PORT, REIN_PROXY_BIND, REIN_PROXY_PORT, REIN_PROXY_TOKEN, REIN_PROXY_ACTIVE
