# Changelog

All notable changes to **rein** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The full release notes (with audit-round breakdowns and operator-visible
schema changes) live on the [GitHub Releases page](https://github.com/lyr1cs/rein/releases).
This file is a condensed index intended for quick scanning.

## [Unreleased]

## [1.6.0] — 2026-12-13

Hub sync: a device uploads its long-term memories to a
hub you run yourself, and a rein database can be that hub. **Database schema
8, one-way**: a
database opened by 1.6.0 is migrated on first open and can then no longer be
opened by 1.5.x. Keep a copy from before, and **restart every rein process
that has the database open** (the HTTP server, the GUI, every stdio `rein
serve` an agent host started, the proxy) after installing: an older process
left running cannot open the upgraded database.
Config schema unchanged.

### Added

- **Hub sync, device side** (off until `rein hub enable --hub <url>`):
  `rein hub enable | disable | status | push`, the token in `REIN_HUB_TOKEN`
  (`rein keys set`), a push after `rein gc` on the command line. Long-term
  memories are uploaded with their contributors; an edit, a replacement, a
  deletion and a forget follow. The device keeps a queue and a record of
  what the hub holds, sends requests of at most 512 KiB and 500 items (a
  larger item alone), and after a request that got no answer in time sends
  smaller ones. `rein doctor` has a `hub_sync` check.
- **Running a hub**: `rein hub server enable | disable [--purge] | status |
  verify`, `rein hub device add | list | revoke | purge`, `rein hub upload
  forget`, `rein hub origin`. A hub database is dedicated to the role: its
  memories are derived from what devices upload (one memory per text, with
  every uploader as an origin), and ordinary writes are refused on it.
  Devices push to `POST /api/sync/push` with a per-device token. A forget
  removes the text from the database file, the full-text index, the
  write-ahead log and the Tantivy segments; what it cannot remove is listed
  in the manual. `rein doctor` has a `hub_server` check.
- Manual: "Hub Sync" and "Running A Hub" in `docs/manual/06-operations.md`,
  "Hub Device Tokens" in `docs/manual/07-security.md`, the route in
  `docs/reference/rest-api.md`.

### Changed

- **Schema 4 to 8** (`memory_provenance`, the hub outbox tables, the hub
  server tables, new full-text triggers). One-way, see above.
- **A hub is not served under `[server].auth = "loopback_only"` or
  `"public"`**: the HTTP server refuses to start on a hub database under
  either, and `rein doctor` fails `hub_server`.
- **Under `[server].auth = "loopback_only"` or `"public"` the HTTP server
  does not start when the database cannot be opened or read** (it waits up
  to five seconds for a database another process holds; one that cannot be
  opened fails at once), whether it is a hub or not: it has to see that it
  is none. Start it again once no other process holds the database (a `rein
  gc`, a migration), or once `rein doctor` can open it.
  Under `"bearer_required"` and `"oauth"` nothing is asked.
- **HTTP server timeouts**, for every rein HTTP server (MCP, REST, GUI,
  hub): a connection without a complete request head 30 seconds after the
  connect is closed, an idle HTTP/1 connection after 100 seconds, an HTTP/2
  connection whose peer does not answer a ping within 30 seconds, and a
  request body that has not arrived after 60 seconds is answered 408. A
  reverse proxy in front needs an upstream idle timeout below 100 seconds.
- **The HTTP server has a connection limit**, taken from the process's
  open-file limit less what the process itself needs. At start the server
  raises the soft open-file limit of its process to the hard limit (on
  macOS to `kern.maxfilesperproc` at most) and never lowers it, so a
  service started with 256 descriptors (launchd's default) is not held to
  those; if the system refuses, the limit stays. The number of connections
  is logged at start. When every connection is in use, the next 128 clients
  (currently) wait, connected, in the listener's queue, a connect beyond those fails (macOS)
  or waits unanswered (Linux), and one warning per ten minutes says how
  often every connection was in use.
- `rein proxy` waits after a connection could not be accepted (5
  milliseconds, doubling to one second) instead of asking again at once,
  and logs one warning per ten minutes with the number of failures.
- A connection that ends with an error is logged at DEBUG, not WARN, and
  REST failures inside the server log their error text at DEBUG with a fixed
  WARN line.

### Security

- A GUI request whose target has no path (a `CONNECT`, for example) no
  longer stops the HTTP server when the GUI is enabled. The GUI's
  token-free pass now covers only `GET` and `HEAD` of its own pages.
- `serde_json` 1.0.154 -> 1.0.157 (RUSTSEC-2026-0649, -0650, -0659).
- A plain-HTTP Gemini endpoint is accepted only when its host really is
  `localhost`, `127.0.0.1` or `[::1]`; a URL with user information is
  refused.
- `rein gui off` / `rein proxy off` treat a PID file holding 0 or a number
  above `i32::MAX` as stale instead of signalling a process group.

### Fixed

From a whole-codebase review; each fix has a regression test.

- **HTTP and auth**: HTTP/2 requests that carry the host only in
  `:authority` pass the host check (server and proxy) and get the right
  OAuth metadata; a refresh token that simply expired returns
  `invalid_grant` without revoking the client's other grants; the OAuth
  owner and CSRF cookies are read from every `Cookie` header; the request
  body is no longer reserved up front from the advertised length.
- **Config and keys**: the legacy loopback-auth migration sees an owner
  token kept in `~/.rein/secrets.env`; `validate()` rejects NaN and
  infinite values for `cc_alpha`, `base_lambda`, `prune_threshold` and the
  vector-dedup thresholds; `rein providers set` with `none` / `inherit`
  refuses table options such as `--model` instead of ignoring them; a secret that starts and ends with a single quote
  survives a round trip; a blank `api_key` counts as missing.
- **REST and CLI**: `/api/canonicals` and `/api/evidence` cap `limit`;
  `recall` and `timeline` reject an unreadable `from` / `to` (surrounding
  blanks are ignored); `rein_ingest_session` keeps the session's metadata
  and surface label on the content path; `rein export` with an unknown
  format exits non-zero; the key probe reaches loopback endpoints without
  the system proxy and reports a dimension mismatch as one.
- **Proxy**: a path that starts with `//` is refused; the upstream
  WebSocket handshake times out and keeps repeated headers; a failed or
  cancelled WebSocket turn no longer leaves its query for the next turn.
- **Store**: transactions and savepoints roll back on every error path; a
  failed HNSW save is reported as not written, so a hub keeps the forget
  pending until the index is rebuilt; concept pruning keeps a concept when
  the reference count cannot be read; concept refine matches the
  normalised name and concept dedup writes no duplicate ids; malformed A12
  input epochs are repaired with the same rule the trigger applies.
- **Dedup and extraction**: vector dedup skips rows that an earlier merge
  in the same pass superseded, and clears its flag only when the text is
  unchanged; dedup merges mark the loser superseded before rewriting the
  winner, re-read the winner, and do not supersede onto a winner that is
  gone; an LLM dedup verdict without a `relation` is no longer read as
  "distinct"; date keywords need word boundaries; extraction chunking
  counts characters; consolidation counts skipped groups correctly.
- **Adaptive and judge**: reranker weights stay non-negative and finite;
  a future timestamp no longer inflates a memory's recency; the global
  judge drift alert fires in the first window with enough pairs; the
  judge-weight decay rate is kept per surface; cron judge events name the
  configured vendor; a cache TTL above `i64::MAX` no longer expires every
  entry; no LLM call is made for an empty rerank or synthesis input.
- **Resummerize and archive summaries**: a worker whose claim was taken
  over no longer clears the new owner's flag; an archive summary is not
  written for a row that was superseded or edited meanwhile.
- **GUI**: `doctor --fix` results are shown; changing or clearing the
  session token refreshes every page's data; the reveal timer on the AI
  Keys page no longer races; the graph page stops re-fetching on every
  poll and resets after a memoir is deleted; query and mutation errors are
  shown instead of empty pages; the `architecture` doctor category has a
  label.
- `rein_trust_measurement` reports an index check it could not run as
  `unknown`, not consistent.

## [1.5.6] — 2026-12-06

`rein init` asks before it writes. No schema or config change.

### Added

- **Selectable `rein init`** — it detects the installed coding agents
  (config file, config directory, command on `PATH`, macOS app) and, in a
  terminal, asks which to configure. `--list` shows every client and its
  state, `--dry-run` the plan, `--only` / `--skip` choose by id, `--yes`
  takes the defaults, `--json` gives `--list` / `--dry-run` output for
  scripts, `--no-hooks` adds Codex as MCP-only.
- **Antigravity and the Grok Build CLI** as clients. Grok is left alone
  when it already loads rein from Cursor's `mcp.json`.
- **`rein doctor` `mcp_clients` check** — which client configs have a
  `rein` entry, and any entry whose command does not exist.
- **Install guide for coding agents** (`docs/INSTALL_FOR_AGENTS.md`) and a
  troubleshooting section in the installation manual.

### Changed

- **Outside a terminal, plain `rein init` writes nothing**; it prints the
  plan. Pass `--yes` or `--only` in scripts. Clients that already have a
  `rein` entry are not selected by default.
- Desktop apps get the absolute path of `rein` in their entry, because
  apps started from the Dock often lack the shell's `PATH`.
- Codex checks and writes follow `CODEX_HOME`.
- `rein init --proxy` leaves Codex's config alone when Codex is excluded
  with `--skip` or `--only`.

### Fixed

- Adding the `rein` entry no longer drops comments or reorders keys in a
  client's JSON config or in Codex's `config.toml`.
- The `.bak` written by `rein init` is the file as it was before the run;
  Codex's second edit used to replace it.
- An empty or missing MCP-only config file is created without overwriting
  what the client writes at the same moment.

## [1.5.5] — 2026-11-12

Dependency security refresh. No schema or config change. **The minimum
supported Rust version rises from 1.86 to 1.89.**

### Security

- **Every open dependency advisory is closed or documented** — the lockfile
  is refreshed to patched releases of `openssl`, `zstd` / `zstd-safe` /
  `zstd-sys`, `rustls-webpki`, `webpki-roots` and `tokio`, and `rusqlite`
  moves 0.34 -> 0.41 (`libsqlite3-sys` 0.39, a newer bundled SQLite).
  `cargo audit` reports no vulnerabilities.
- RUSTSEC-2026-0462 (rmcp Streamable HTTP clients) is ignored in
  `.cargo/audit.toml` with a written rationale: rein compiles no rmcp
  client transport, and the only patched line is rmcp 3.x.

### Changed

- **MSRV 1.86 -> 1.89** (`rust-version`, the CI `msrv` job, the manual).
  Two dependencies in the 1.5.x lockfile already required 1.88, so a build
  on 1.86 or 1.87 was failing before this release; `rusqlite` 0.41 sets
  the floor at 1.89. Prebuilt binaries are unaffected.

## [1.5.4] — 2026-11-12

Patch for Anthropic as an LLM vendor. No schema or config change.

### Fixed

- **An Anthropic model failed on every LLM surface** — rein sent
  `temperature` on every chat request, tried `response_format =
  json_object` first, and expressed "disable thinking" as a `/no_think`
  prompt line. Anthropic's OpenAI-compatible endpoint rejects a non-default
  `temperature` on its current models and rejects `json_object`, and takes
  "no thinking" as a request field. Chat requests are now built per vendor
  (`vendors::chat_request_body`): `temperature` and `json_object` mode only
  where accepted, and `disable_thinking` as the prompt line or the
  `thinking` field. The extractor, query expander and reranker use it; for a
  vendor without `json_object` mode the plain request is sent first instead
  of a guaranteed failed attempt. Other vendors' requests are unchanged.
- **`rein providers status --probe` reported a valid Anthropic key as
  unauthorized** — its model list answers 400 without an `anthropic-version`
  header; the probe now sends it.
- The startup note for an OpenAI-compatible extract backend named the
  unresolved default endpoint; it names the resolved vendor and endpoint.

### Notes

- With an Anthropic model the reranker runs at the provider's default
  sampling, so its ordering is not guaranteed to repeat between calls.
- OpenAI-compatible LLM tables default to `max_input_chars = 16000`; set it
  explicitly for a hosted vendor with a large context window.

## [1.5.3] — 2026-11-12

Patch for the owner token. No schema or config change.

### Fixed

- **`rein doctor` reported an unresolved auth policy while the server ran
  normally** — `REIN_HTTP_TOKEN` was read straight from the process
  environment, so a server started with the token and a command line without
  it disagreed. The owner token now resolves like provider keys: process
  environment first, then `~/.rein/secrets.env`. Store it once with
  `rein keys set REIN_HTTP_TOKEN` and the server, `rein doctor` and every
  other command read the same value. Every read goes through one accessor:
  auth policy resolution, HTTP server startup, the REST owner and
  protected-read gates, session cookies, OAuth owner approval, proxy startup,
  the dashboard and the doctor checks.
- The token is trimmed everywhere; `/mcp` and REST no longer disagree about a
  token stored with surrounding whitespace.
- The provider reveal route refuses the owner and proxy tokens.

### Notes

- The environment still wins, so deployments that export `REIN_HTTP_TOKEN`
  need no change.
- `REIN_PROXY_TOKEN` and the legacy auth-bool migration read the environment
  only.

## [1.5.2] — 2026-11-12

Maintenance patch for two reported issues ([#5], [#6]) and the defects found
while reviewing the code around them. Config schema and the database schema
version are unchanged; the OAuth tables move to their own version 2 on first
open. Two defaults change (see Changed).

### Fixed

Embedding

- **`rein warmup` never converged when a page held very large memories**
  ([#5]) — warmup, the reindex staging loop and the vector-dedup sweep sent
  one request per page of memories with the full text of each. A page with a
  few very large memories exceeded the provider's per-minute quota or the
  five-second client timeout as a whole, failed as a whole, and was rebuilt
  identically on the next run. Requests are now packed by a character budget,
  a failed request is split down to single texts, a rate limit is waited out
  for the quota window, and document batches get a timeout that grows with
  the request.
- **A memory the provider refuses was re-sent on every run** — a text
  refused on its own (HTTP 400, 413 or 422) is recorded per memory, model and
  text hash and not sent again until the text or the model changes. A refusal
  is only recorded when the provider embedded other texts in the same run and
  still embeds at the end of it, so a revoked key records nothing.
- **One refused memory discarded a whole re-embedding** — `rein migrate
  --reindex` and the automatic model migration publish the new index around
  recorded refusals. Outages, rate limits and caller-side errors still abort
  with the old index intact.
- **The vector-dedup sweep could stall behind memories that fail to embed** —
  pending rows are swept shortest first and failing texts are isolated.
- OpenAI-compatible embedders retry transient failures; a provider
  `Retry-After` is capped; query embedding for recall retries once.

OAuth

- **Client registration failed with a UNIQUE constraint on `client_name`**
  ([#6]) — a database whose `oauth_clients` table carried that constraint
  rejected every second registration under one name (claude.ai registers
  every connector as `Claude`). Opening such a database rebuilds the table
  without the constraint; clients, grants and authorization codes are kept.
- Registration, token and authorize endpoints, and REST handlers, answer
  internal failures with a fixed message and log the detail on the server.
  Validation errors keep their text.
- The registration rate limit no longer puts every caller behind a reverse
  proxy in one bucket, is charged only for well-formed requests, and has a
  ceiling across all callers.

Store and ingest

- Opening an up-to-date database took the write lock and failed with
  `database is locked` behind a long write; it is read-only now.
- `rein_recall` with `limit: 0` aborted the server process.
- Dedup merges and evolution refines grew a memory without bound; they never
  shorten existing content and bound what they append.
- The pattern fallback stored whole documents as one memory when the text
  had no ASCII sentence punctuation; it splits on CJK sentence terminators
  and paragraph breaks and skips oversized blobs.
- Extracted items over the `rein_store` size limit are not admitted;
  `rein_update` applies the same limit to content that grows.
- Auto-memory file matching works for CJK queries and ranks by overlap.
- QMD migration cut CJK text into chunks about three times the budget.

Maintenance passes

- **Consolidation turned a failed LLM call into a lossy merge** — a group
  whose synthesis call fails is left untouched, reported as skipped, and kept
  out of the cleanup dedup scope.
- A judge drift alert never cleared; it clears after a full recovered window.
  An incomplete structural-anchor run is retried on a later pass instead of
  after a full interval.
- Cold-archive summaries retried failing rows first on every pass and marked
  a row done on blank model output; failed rows back off and blank output
  counts against the strike limit.
- `rein doctor` reported a completed pipeline pass as healthy however old it
  was and left the merge-refinement queue out of the queue check.

Proxy

- A streamed response longer than five minutes was cut by a total request
  deadline; the upstream client uses connect and idle timeouts.
- Responses on unrouted paths were buffered and failed with 502 above 1 MiB;
  they are relayed as a stream.
- `Accept-Encoding` is not forwarded upstream, so response bodies stay
  readable for extraction.

### Changed

- `[proxy].max_request_body` defaults to 64 MiB (was 1 MiB).
- A full OAuth client table answers 503 instead of 400.
- Warmup and reindex report memories the provider refuses separately from
  errors.
- `rein consolidate` and `rein cleanup` list groups skipped because the LLM
  call failed.
- `rein doctor` warns when the last completed pipeline pass is overdue and
  names the command that drains a resummerize backlog.

[#5]: https://github.com/lyr1cs/rein/issues/5
[#6]: https://github.com/lyr1cs/rein/issues/6

## [1.5.1] — 2026-10-20

Maintenance patch from a whole-project review of v1.5.0. No schema or
config changes; existing databases and configs load unchanged.

### Fixed

Data integrity

- **Consolidation lost the evidence of earlier merges** — consolidating a
  canonical that was itself the product of a merge (A+B → C, then C+D → E)
  deleted the original texts and provenance C had inherited; they are now
  carried over to the replacement inside the same transaction, and the
  replacement's `related_ids` no longer point at deleted sources. The
  inner savepoint is released on every failure path.
- **Consolidation, `rein upgrade`, merge refinement and the manual
  archive-summary refresh overwrote concurrent edits** — a memory edited
  while the model ran was replaced with a result computed from the old
  text; every one of these paths now verifies the source row (content,
  `updated_at`, supersession) inside the write transaction and skips rows
  that changed. The manual refresh also summarizes the archived original
  instead of an already-compressed body.
- **Merge refinement and group synthesis truncated their input and
  replaced the whole memory** — refinement sent only the first 4,000
  characters of a merged canonical; synthesis rendered only the first 50
  memories of a group while every source was replaced. Both now send the
  whole text when it fits the provider's input budget and otherwise leave
  the memory as merged (refinement) or use the rule-based digest
  (synthesis).
- **Dedup compared vectors across embedding models** — cached vectors of
  the configured model were compared with `vec_memories` rows stamped for
  another model, and a cross-space match could merge or supersede
  unrelated memories; both lookups now require the table stamp to match.
  An `Update` verdict lets the replacement win instead of the longer
  obsolete text; a row merged earlier in the same batch is no longer
  re-inserted into HNSW from its pre-merge vector.
- **Semantic edits dropped out of vector recall** — an edit without a new
  embedding deleted the vector and left the row unflagged until a full
  warmup; the row is re-flagged for the deferred embedding sweep.
- **Concept dedup** advances the canonical's revision, archives the old
  definition and invalidates the living summary like `refine_concept`;
  `episodes.concept_ids` are repointed to the canonical.
- **Session artifacts**: structured session ingest redacts the supplied
  title and summary like the transcript.

Schema and indexes

- A legacy `episodes` table failed every open because the baseline DDL
  created an index on a column the migration had not added yet; the index
  is created by the migration. Grouped column migrations are probed and
  added one column at a time, so an interrupted upgrade no longer leaves
  the rest of a group missing.
- HNSW: an interrupted save (index written, metadata not) is detected by a
  `.usearch.saving` marker and the index rebuilt; an open without the
  writer lock distinguishes a save in progress from an interrupted one.
  The dirty-index rebuild refuses rows stamped for another embedding
  model, and vector search returns no vector hits while the table stamp
  names another model (until `rein migrate --reindex`).

Recall and search

- Topic, time-range, keyword and cold-tier filters are re-applied after
  canonical collapse, so a superseded hit can no longer surface a
  canonical outside the requested filters.
- Convex-combination fusion keeps a channel whose scores tie (a query with
  tied BM25 hits and no vector results returned nothing).
- `recent()` filters deprecated and superseded revisions in SQL before the
  limit; the LLM rerank cache key includes each candidate's `updated_at`.
- English temporal phrases match at word boundaries (`recent_files.rs` no
  longer injects a 30-day window); "N days ago" with an unrepresentable N
  no longer panics; "March 2025" no longer yields a fabricated day keyword.
- Sentences longer than the chunk budget are hard-split before embedding;
  MCP recall output counts every omitted result and stays within budget.

Extraction, hooks, proxy

- The Stop hook ingests the newest turns of a long transcript instead of
  re-submitting the oldest 500; episode concept names carry the full ULID
  (same-minute episodes collided); same-agent duplicate suppression
  fingerprints the tail of long events; the Quick async worker uses the
  `[async_memory]` provider's input budget.
- Proxy extraction accepts Responses `delta` as a string, buffers
  multibyte UTF-8 split across transport chunks, and extracts each
  WebSocket turn against its own query.
- `extract.intelligent_merge` inherits from `[query_expansion]` as
  documented, not from `[extract]`.

Adaptive loop and judge

- The reranker learner joins feedback to its own request, trains only
  answered recalls, and consumes feedback whose recall is already settled,
  so no feedback is consumed before its recall is learned or pins the
  cursor afterwards.
- The adaptive snapshot merge keeps the advancing writer's judge
  calibration pairs and pending halves.
- The activation report applies the online judge veto (`judge_untrusted`).
- Judge parse failures record the reply length only; the nightly cron uses
  the configured `max_input_chars` instead of a fixed 16,384-char ceiling.
- Reindex single-flight is an exclusive `flock` on unix.

Config, CLI, doctor

- `[embedding.google]` with a plain-HTTP non-loopback endpoint disables the
  embedder instead of warning and sending the key in cleartext.
- `rein keys set|unset` serialize concurrent edits with a lock file.
- `rein gui on` / `rein proxy on` report a child that exits during startup
  instead of "Started".
- `rein doctor --fix` leaves a running worker's inflight batch alone and
  rebuilds an HNSW index whose live membership is incomplete.
- `rein init` writes `servers.rein` for VS Code and `mcp.rein` for OpenCode
  (neither reads `mcpServers`).
- Dedup preflight logs and eval judge errors describe values by shape and
  length only.

GUI and packaging

- Concept-summary votes latch only after the server accepts them, with the
  refusal shown and retry enabled; Brain and Graph canvases follow their
  container after a cold load.
- `build-dxt.sh` packages the executable Cargo reports for
  `aarch64-apple-darwin` instead of `target/release/rein`.

## [1.5.0] — 2026-10-19

Feature release: any OpenAI-compatible vendor for embeddings and every LLM
surface, per-surface API keys, rein-managed key storage, and a status surface
that shows the wiring. No schema version change.

### Added

- **Vendor presets** — `provider = "openai" | "perplexity" | "deepseek" |
  "openrouter" | "groq" | "mistral" | "xai" | "together" | "fireworks" |
  "voyage" | "jina" | "cohere" | "anthropic" | "azure" | "nvidia" |
  "cerebras" | "huggingface" | "dashscope" | "zhipu" | "siliconflow" |
  "moonshot" | "volcengine" | "ollama" | "lmstudio" | "vllm" | "omlx"`
  (`rein providers vendors`). Every name maps to one OpenAI-compatible code
  path with per-vendor defaults for endpoint, key environment variable, auth
  header (`bearer` / `x-api-key` / `api-key`), embedding encoding, role and
  dimensions field names, and batch size; vendors without the needed API
  (chat or embeddings) are rejected at config load. Request shapes were
  checked against each vendor's current API reference.
- `api_key_env`, `auth_header` and optional `disable_thinking` on every
  OpenAI-compatible table (`[extract.openai]`, `[query_expansion.openai]`,
  `[intelligent_merge.openai]`, `[llm.openai]`, …); `[embedding.openai]`
  adds `send_dimensions`, `query_input_type`, `document_input_type`,
  `encoding` (`float` | `base64_int8`) and `max_batch`;
  `[embedding.google].api_key_env`. `openai` is an alias of every `omlx`
  table name.
- `[ars.llm_judge].provider` + `[ars.llm_judge.google | openai]` — the judge
  can run on its own vendor; judge ledger fingerprints carry the vendor name.
- **Secrets file** — `~/.rein/secrets.env` (mode 600, `REIN_SECRETS_FILE`
  overrides the path) is read on every config load after the process
  environment; `rein keys list | set | unset | probe`. A file readable by
  group or others is refused and reported by `rein doctor` (`secrets_file`).
- **Status surfaces** — `rein providers status [--probe] [--json]`,
  `rein providers set <surface> --provider … [--model …] [--dimensions …] …`
  (comment-preserving, validated in-place edit of `config.toml`, `--dry-run`),
  `rein providers show <surface>`, `rein status` (alias of `dashboard`) with
  Providers / Keys sections, masked key lines in `rein config`, doctor
  provider checks fed by the same report.
- `GET /api/providers` (read token; `?probe=true`) and owner-only
  `POST /api/providers/reveal` (mutation marker + owner credential,
  `Cache-Control: no-store`, logs only the credential id).
- **GUI AI Keys page** (`/providers`) — a flow diagram of rein's six AI
  roles (vectorize, write, sharpen search, answer, grade, cloud cross-check)
  showing the model and key behind each, role cards with "how to change"
  CLI / TOML snippets, key cards with masked values, an eye toggle that
  reveals for the owner session and hides after 60 s, and a live probe. The
  Dashboard gets an AI Keys summary card; the Settings token field uses the
  same eye toggle. GUI unit tests run under vitest (`npm test`).

### Changed

- `Embedder` trait gains `embed_query` / `embed_query_batch` / `asymmetric`;
  recall embeds queries with the query role and keeps a separate cache key
  for asymmetric models so document and query vectors never share an entry.
- The OpenAI-compatible embedder decodes base64 int8 responses (Perplexity),
  chunks batches to the vendor limit, reorders by index, and reports
  dimension mismatches with the expected and received sizes.
- OpenAI-compatible chat clients send the configured auth header and key on
  every surface (extraction, async memory, expansion, rerank, intelligent
  merge, synthesis, concept summaries, cold archive, resummerize, judge).
- `ResolvedLlmConfig` carries `provider_name`, `auth_header`,
  `disable_thinking`, the resolved key and the config table it came from;
  legacy local endpoints are no longer offered as fallbacks for named
  vendors. `omlx` users see no behaviour change.

### Notes

- Config: all new keys are optional; existing files load unchanged. A file
  that uses the new keys fails to load on v1.4.x.
- MCP tool count unchanged (40). The `providers` operation is REST-only.

## [1.4.2] — 2026-10-17

Maintenance patch on the runway automation line. No schema or config
changes.

### Fixed

- **Streamable HTTP sessions expired after 5 minutes idle and never
  recovered** (GitHub #4) — rmcp drops an idle session after 300 s and
  answers the next request with `404 Session not found`; several MCP
  clients never re-initialize on that 404 (typescript-sdk #1708), so every
  tool call failed until the client process restarted. rein now registers
  an rmcp `SessionStore`: a request carrying an expired or pre-restart
  `Mcp-Session-Id` is served after rmcp re-creates the session under the
  same id from the stored `initialize` parameters. State is mirrored to
  `<db dir>/<db file name>.mcp-sessions-<bind>-<port>-<hash>.json` (mode
  0600; 1024 entries / 16 KiB per entry / 4 MiB total), so sessions also
  survive `rein serve` restarts. `rein doctor` reports the sidecar as
  `mcp_session_store`. A 404 still follows a client `DELETE`, eviction
  past the budget, a deleted / corrupt sidecar, or an entry whose
  protocol version the running rmcp cannot replay (such entries are not
  retained, so a failed replay can never pin a client on 500).
- **MCP tool schemas were not portable across clients** — `rein_feedback`
  advertised a root `oneOf` of `allOf: [$ref]` branches; Claude Code
  flattened it to a single enum and shipped arrays and booleans as JSON
  strings, so access feedback from Claude Code had failed since v0.26.
  Every tool schema now goes through one generator that inlines subschemas
  into the subset all clients accept (no `$ref` / `$defs` / `oneOf` /
  `const` / `format`; nullability kept as `type: [x, "null"]`), and
  `call_tool` repairs string- or float-encoded arguments only after the op
  rejected the payload as sent.
- **Memory and query text in default-level logs** — the recall
  zero-candidate INFO line carried the full query (the A12 holdout pass
  had grown a launchd log to ~950 MB of memory content in three days); it
  and two WARN lines now log lengths only. Provider HTTP error bodies (up
  to 500 chars, which proxies fill with the rejected prompt) and
  unparseable LLM output (up to 200 chars) no longer appear in error
  messages: `provider_status_error` / `unparseable_output_error` keep the
  operation, status and lengths and emit the preview at DEBUG only.

### Changed

- rmcp 1.6.0 → 1.8.0: idle-session expiry is a DEBUG `IdleTimeout`
  instead of an ERROR fatal; tool schemas built by rein bypass rmcp's
  schemars sanitizer, so `list_tools` output is unchanged.
- Dependency advisories closed: h2 0.4.20, quinn-proto 0.11.19, rustls
  0.23.46, chacha20 0.10.2 (yanked release replaced), react-router 7.18.4
  (GUI).

## [1.4.1] — 2026-10-10

Maintenance patch on the runway automation line. No schema or config
changes.

### Fixed

- **Tantivy one-segment-per-memory** — every insert opened a writer,
  committed one document and dropped the writer before the merge policy
  could run, and the staged rebuild reused that path (10,651 segments and
  63,733 files for 10,651 memories; ~28 min per `rein serve` start). The
  rebuild now loads the corpus through one writer with automatic merges
  disabled and compacts to a single segment (15 s on the same database);
  single inserts and deletes wait for their scheduled merges.
- **`rein serve` could not exit during warmup** — the warmup ran on tokio's
  blocking pool, which the runtime joins on shutdown, so SIGINT/SIGTERM
  during a rebuild left a zombie server holding the database and the port
  (stdio and HTTP alike). Warmup now runs on a detached OS thread.
- **GUI synthesis thumbs reported success on refused writes** — under
  `[server] auth = "public"` with a `public_url` configured every REST
  mutation is rejected with 403, but the thumb latched "You rated this
  synthesis helpful" before the POST and swallowed the failure. The vote
  now latches only after the server accepts it and shows the refusal
  reason otherwise; the Connectors page renders the owner-only 401 as
  configuration guidance.
- **Doctor `gui_runtime` false WARN from the GUI's own doctor page** — the
  in-process check HTTP-probed the very server answering `/api/doctor`
  and timed out. Doctor now skips the probe when the pid file names the
  current process; the external probe's read timeout is 2 s.
- **`#[op]` accepted literal REST paths with empty segments** (`/api//foo`);
  validation now runs for every path and the compile-fail snapshot is
  pinned to the macro's own diagnostic instead of rustc crate-resolution
  wording.

## [1.4.0] — 2026-09-04

Runway automation minor: every adaptive pipeline stage is timed and
persisted (`adaptive_pipeline_last_run`), A12 publishes a calibration whose
store moved mid-run instead of discarding it (activation stays fail-closed
on the input epoch), the leave-one-out corpus build uses an exclusion index
with identical semantics (2 h → 8 s), `rein warmup` backfills missing
`vec_memories` rows behind a `vec_rows_provenance` stamp that refuses
mixed-model writes, and `[hooks.claude]` gives Claude Code prompt-time
recall context. Config schema version bumps to 4. 1887 lib tests / 0 fail;
26 adversarial review rounds.

## [1.3.0] — 2026-07-15

Self-supervised activation minor: the #A12 recall-fusion activation
infrastructure lands end-to-end (default fail-closed, shadow until promoted),
the LLM judge gains deterministic structural calibration, and destructive
dedup thresholds get a statistical safety floor. Config schema version bumps
to 3; database schema version bumps to 4 (both forward-migrated
automatically). 1819 lib tests / 0 fail; 27 workspace suites green; 7
adversarial review rounds.

### Added

- **#A12 self-supervised recall-fusion calibration** — a
  leave-one-evidence-out corpus derived from structural families (canonical
  evidence / concept / episode); SHA-256 family-disjoint 5-fold split with a
  permanent activation holdout fold that is never passed to the optimizer;
  side-effect-free `recall_loo_trace` replay (no recall-access / recall-hit /
  tiering writes, dynamic weights disabled); family-equal optimizer + paired
  top-3 McNemar holdout gate; sealed versioned A12 calibration state
  (metadata CAS, immutable revision history); one shared evidence resolver
  feeds policy refresh, release gate, and runtime. LOO exclusion is
  family-level, so supersede-chain relatives cannot leak held-out answers.
- **`a12_input_epoch` coherence** — a schema v4 migration installs 21
  triggers maintaining a durable input-epoch counter over every
  replay-relevant write. Calibration runs bind to the epoch and the final
  seal re-checks it inside `BEGIN IMMEDIATE`; the runtime resolver
  re-verifies epoch, behavior fingerprint, and judge trust on every recall. A
  missing epoch row self-heals at open; a malformed row is repaired only by
  `rein doctor --fix`, which atomically re-baselines the counter and
  invalidates any active A12 calibration.
- **Judge structural calibration** — four deterministic probe kinds
  (`SupportedExactSingle` / `SupportedExactMulti` / `UnsupportedNonce` /
  `QueryMismatch`) with per-surface versioned state; probe payloads cannot
  self-report labels; Ready requires all four kinds in one run; a model or
  rubric change invalidates the run. New `[ars.llm_judge.structural_anchors]`
  config (`off` | `monitor` | `enforce`, default `off`). Zero human pairs
  never fabricates a human κ; anchors hold the configured baseline only and
  never raise judge weight or sample rate; runtime-vs-nightly κ is a
  drift-only signal.
- **#C2 dedup calibration safety** — destructive lexical merges floored at
  the static threshold (the legacy learned `0.40` demoted to a shadow
  suggestion); vector cleanup back on its own cosine threshold; sealed
  versioned dedup calibration policy (train/holdout split by pair-hash +
  canonical family; `Ship` / `Bail` / `NoData`; never auto-lowers the static
  floor). Promotion requires an exact one-sided Clopper-Pearson false-merge
  bound — zero-failure 2% @ 95% needs ≥ 149 sealed negatives; the current
  n = 10 cohort reports `NoData`. Doctor, trust measurement, and the GUI
  expose static vs shadow vs hard-effective thresholds.
- **Observability** — typed `RecallFusionScopeHealthCode` (11 variants)
  drives doctor attention states (no prose matching); benign absence (fresh
  install / shadow-only) is doctor-Ok; per-provenance holdout agreement
  diagnostics with a `provenance_direction_conflict` flag. New doctor checks
  `a12_input_epoch` and `recall_fusion_calibration`.
- **`REIN_EVAL_GATE_ROOT`** environment variable — absolute eval-gate
  artifact root for installed daemons outside a source checkout; relative
  paths fail closed.

### Changed

- **`ars_parameter_policy` payload schema 2 → 3** — schema-2 rows load
  fail-closed and are CAS-upgraded; future-schema rows stay byte-preserved.
  Automatic (non-human) evidence is restricted to `recall_fusion:*` adoption
  keys, steps at most `0.05` per refresh, and counts only while the judge
  structural trust gate holds; judge pair evidence enforces a 7-day TTL at
  read. Tampered calibration state zeroes adoption (never falls back to
  human evidence); stale-specific state degrades to sealed pure-human
  evidence only.
- **Config schema version 2 → 3** — v2 configs migrate automatically at
  load; older binaries refuse newer-stamped configs (existing downgrade
  guard).
- **Compiled default Gemini model id** migrated from the retired
  `gemini-3.1-flash-lite-preview` (retired 2026-05-25) to the stable
  `gemini-3.1-flash-lite`; `rein doctor` warns when an operator config still
  pins the retired id.

## [1.2.0] — 2026-06-12

Algorithm + hardening minor: the #A5 fact-layer reader lands, the hooks
extraction pipeline gets a full-sweep audit remediation (28 confirmed
findings fixed, two of them High), and the proxy moves to an explicit auth
policy. Config schema version bumps to 2; database schema version bumps
to 3 (both additive, forward-migrated automatically).

### Added

- **#A5 dedup-reuse reader** — the dedup gray-zone now reuses persisted
  triples when a new `memory_triple_meta` stamp validates (content hash +
  extractor version; schema v3). Any doubt recomputes and self-heals; a
  corpus equivalence gate pins reuse == recompute.
- **hook_stop content-level dedup** — mid-session flushes record a
  flushed-content hash ledger; stop-time extraction strips only
  byte-provably already-extracted tool output and keeps every
  conversation fact.
- **`[proxy].auth` policy** (`"bearer_required"` / `"public"`) replaces the
  removed `allow_unauthenticated_loopback` bool, with automatic load-time
  migration (config schema v2). Explicit `public` is honored on loopback
  binds only.
- **ARS canary quality blocker** — `shadow_fusion_replay_not_ready` is now
  a canary blocker, so a pure volume ramp can no longer promote the #A12
  simplex without a replay verdict.

### Fixed

- **User turns were dropped from session extraction** (High) — the
  transcript parser accepted only the legacy `"human"` entry type; Claude
  Code emits `"user"`. User-stated facts, preferences, and decisions now
  reach the extractor.
- **Active sessions stopped ingesting after the first Stop capture**
  (High) — prefix-fingerprint suppression treated every longer transcript
  snapshot as a duplicate while re-arming its own window. Growing
  transcripts now replace their pending job in place.
- 26 further audit findings across the store, hooks queue, recall, the
  adaptive engine, and the proxy — including M5 cold-strip CAS, supersede
  chain splicing on delete, HNSW rebuilds sourcing from `vec_memories`
  (fixes >10k-memory truncation and the `migrate --reindex` dirty loop),
  non-idempotent POST retries, and a cross-process single-flight lock for
  the adaptive pipeline. Full details on the GitHub Release.

## [1.0.1] — 2026-06-02

Correctness patch. No schema change, no config change — drop-in over 1.0.0.

### Fixed

- **Transitive canonical resolution in supersede chains** — a recall query
  matching the oldest revision's text in a depth-≥2 supersede chain (A→B→C)
  could surface the stale middle revision B instead of the live tip C.
  `canonical_id_for` now resolves transitively to the live tip (visited-set
  bounded, cycle-safe), so every reader — recall collapse, canonical lookups,
  dedup — lands on the live successor on any database, including ones written
  before this fix. The strong-signal recall fast-path and the canonical
  collapse now share one liveness predicate so the channel-skip optimization
  can never over-count survivors. No data loss in the prior behavior
  (provenance was preserved); the live tip was always independently recallable.

## [1.0.0] — 2026-05-31

The 1.0 freeze. rein commits to a stable surface and ships its durable
fact-layer foundation. (Releases 0.31–0.38 between this and the last
CHANGELOG entry are detailed on the GitHub Releases page.)

### Added

- **#A5 durable triple persistence** — opt-in `[dedup].persist_triples`
  (default off) persists extracted `(subject, predicate, object)` triples
  into a new `memory_triples` table (the schema-versioning framework's first
  forward migration, schema version 2). Default recall/dedup behaviour is
  unchanged when the flag is off.
- **`config_version`** config key + a load-time forward-compatibility guard:
  a config written by a newer rein is refused rather than misread.
- **REST `/v1/*` versioned alias** for `/api/*` (query preserved). `/v1`
  authenticates with a header token (`Authorization: Bearer …` /
  `x-rein-token`); the browser GUI session cookie stays scoped to `/api`.
- Documentation for 96 previously-undocumented configuration fields.

### Changed

- **Minimum Supported Rust Version pinned to 1.86** (declared in `Cargo.toml`,
  enforced by CI). Replaced three `is_multiple_of` (stabilized in Rust 1.87)
  uses with `%` to honour the floor.
- Baseline database schema and the MCP tool argument surface are now frozen
  behind regression tests; all future schema changes go through the
  forward-migration framework.

## [0.30.1] — 2026-05-11

Operator-driven follow-up to v0.30.0 closing two debugging-tax issues
that surfaced during the first end-to-end claude.ai integration cycle.

### Fixed

- Every `/mcp` 4xx response now ships as a JSON-RPC 2.0 error envelope
  (`{"jsonrpc":"2.0","id":<echoed>,"error":{"code":<code>,"message":"..."}}`)
  with `Content-Type: application/json`. Anthropic's MCP client and other
  spec-compliant clients can now surface the actual rejection reason
  (host guard / browser-origin guard / auth policy / public-mutation
  block / OAuth challenge) instead of "An unknown error occurred
  connecting to the MCP server". OAuth 401 still carries the
  `WWW-Authenticate: Bearer resource_metadata="..."` header per RFC 6750
  and RFC 9728. `/api/` REST rejections retain plain-text bodies.
- `rein doctor` `oauth_provider` check emits a `Configuration` WARN when
  `auth_policy = "oauth"` AND `oauth_clients > 0` AND `active_grants = 0`.
  Catches the v0.30.0 release-day `refresh_token_fingerprint` migration
  revoke (and any other state where every grant is revoked) and gives
  the operator a one-line actionable hint to remove + re-add the rein
  connector on claude.ai instead of chasing a generic error message.

### Documented

- `docs/manual/02b-remote-mcp-deployment.md` adds a
  `## Choosing your auth posture` decision tree covering
  `public` / `oauth` / `bearer_required` / `loopback_only`. Calls out
  `auth = "public"` as the simplest path for single-user private
  Tailscale Funnel deployments (mutation gate keeps writes locked) and
  documents the v0.30.0 OAuth grant-revoke trap so anyone upgrading
  along the OAuth path knows the recovery action.

### Security

- Redacts operator-specific Tailscale Funnel FQDN, Quick Tunnel URLs,
  Tailscale CGNAT IPs, claude.ai conversation IDs, internal vault path
  references, and author-perspective phrasings from public docs and
  test fixtures. Doc and fixture string substitutions only — no
  runtime / binary / behavior changes (replacement Tailscale CGNAT
  addresses stay in `100.64.0.0/10` and remain non-loopback for the
  same test assertions).

## [0.28.18] — 2026-05-09

Agent-team audit follow-up to v0.28.17's Cowork/auth diagnostics.

### Fixed

- Public unauthenticated HTTP now blocks mutating MCP/REST calls from
  non-loopback Hosts while preserving read-only Cowork recall.
- HTTPS same-origin browser mutation requests are accepted behind
  TLS-terminating reverse proxies.
- `rein doctor` validates both new and legacy Codex MCP tables, rejects
  non-stdio `rein serve --sse/--gui/--proxy` MCP entries, and warns on
  `REIN_DB`, `REIN_CONFIG`, and `HOME` database-split risks.
- DXT and Claude plugin manifest versions are checked against Cargo.

### Documented

- Install snippets and DXT artifact names now point at the current release.
- Codex config examples prefer `[mcp_servers.rein]` and `[features].hooks`.

## [0.28.17] — 2026-05-09

Cowork/auth diagnostics patch.

### Fixed

- `rein serve --gui` warns when `REIN_HTTP_TOKEN` is set alongside
  `[server].allow_unauthenticated_loopback=true`.
- `rein doctor` reports the same token-vs-loopback auth conflict.
- `rein doctor` warns when Codex's Rein MCP entry points at a non-loopback
  HTTP URL whose database may differ from local CLI recall.

## [0.28.16] — 2026-05-09

Codex 0.129 `[mcp.<name>]` → `[mcp_servers.<name>]` compatibility. `rein init`
writes the new table and preserves legacy customizations.

## [0.28.15] — 2026-05-09

Codex 0.129 `[features].codex_hooks` → `[features].hooks` compatibility.

## [0.28.14] — 2026-05-07

Docs-only polish on top of v0.28.13. Closes the
`cargo install --git --tag` footgun discovered while deploying v0.28.13 to
an aarch64 Linux host.

### Documented

- **`docs/manual/02-installation.md`** — new "Remote Install (Pinned Tag)"
  section that shows the correct `cargo install --git ... --tag X --locked`
  invocation, with a callout explaining why `--locked` is mandatory: without
  it, `cargo install --git` ignores the committed `Cargo.lock` and
  re-resolves transitive deps to the latest semver-compatible versions on
  crates.io, which can pull in newer C/SIMD code (e.g. `usearch 2.25` →
  `numkong 7.6.0`) requiring a host toolchain newer than what the target
  ships (GCC 13+ / clang 17+ on aarch64 Linux). Plus a Troubleshooting row
  pointing at this fix when users hit the
  `inlining failed in call to 'always_inline' 'vdotq_s32'` symptom.
- **`README.md`** — one-line install snippet now shows both the latest-master
  and pinned-tag forms, with a short callout linking to the manual section.
- **GitHub Release notes for v0.28.12 + v0.28.13** retroactively patched to
  add `--locked` to the upgrade command.

### Fixed

- **`AGENTS.md` overview line** — version pin updated from `v0.28.11` to
  `v0.28.14` so `rein doctor`'s `overview_version` check stops warning
  about a stale overview.

### No runtime behavior changes from v0.28.13

Binary is bit-identical with the version field bumped. Same dependency
graph, same `Cargo.lock`, same 1462 / 1462 tests.

## [0.28.13] — 2026-05-07

Second hotfix today. Restores remote MCP access via Tailscale Funnel
(and any other reverse-proxy fronting rein) by bridging rein's
`[server].allowed_hosts` config into rmcp 1.6's own streamable-HTTP host
guard.

### Fixed

- **rmcp host-guard bridge (hotfix)** — rmcp 1.6 added its own
  DNS-rebinding host check inside `StreamableHttpServerConfig` (default
  `["localhost", "127.0.0.1", "::1"]`) which runs **ahead** of rein's
  `validate_http_request_host`. rein already had `[server].allowed_hosts`
  in config and a working guard, but the rmcp config was built with
  `default()` and never told about the operator-supplied allowlist —
  silently rejecting non-loopback Hosts (e.g. Tailscale Funnel hostnames)
  before the request reached rein's middleware. Now `run_http` calls
  `.with_allowed_hosts(...)` or `.disable_allowed_hosts()` based on bind
  shape, preserving documented loopback / specific-bind / token-protected
  wildcard deployment modes. Codex review clean.

### Changed

- `rmcp = "1.2"` → `"1.6"` in `crates/rein/Cargo.toml`. The
  compatible-update was already resolving to 1.3.0 in lockfile; 1.6.0
  adds the `with_allowed_hosts` / `disable_allowed_hosts` builder methods
  without other API breakage.

## [0.28.12] — 2026-05-07

Single-line hotfix on top of v0.28.11. Restores Claude Code MCP client
compatibility for the `rein_feedback` tool.

### Fixed

- **`rein_feedback` MCP `inputSchema` validation (hotfix)** — the manual
  `JsonSchema` impl on `FeedbackParams` (untagged enum, custom
  `Deserialize` for optional `kind` back-compat) emitted a schema with
  `oneOf` but no top-level `"type": "object"`. JSON Schema accepts this,
  but Claude Code's MCP client uses Zod strict-validation that requires
  `type` on every tool input schema, so `tools/list` rejected the entire
  rein tool list with `path: ["tools", 12, "inputSchema", "type"]`. Added
  `"type": "object"` to the hand-written schema. Runtime deserialization
  path unchanged. Codex review clean.

## [0.28.8] — 2026-05-04

Second-pass audit hardening on v0.28.7. **17 codex review rounds (R1–R17)**
saturated at 2-consecutive-clean. **15 P2 + 1 P3** findings closed; **0 P1**
throughout. **1462 tests / 0 fail / 3 ignored / 0 clippy / 0 fmt.**
Default-OFF behavior bit-identical to v0.28.7.

### Fixed

- **M-8 cluster-bucket alignment (R13, structural)** — learn-time
  `top_vec_hit_cluster` now prefers memory-id remap against current
  `memory_clusters`. Closes the M4-then-M2 normal pipeline-order bug where
  `cluster_version_at_recall` was invalidated for every event in the common
  path.
- **L6 fallback bucket preservation (R12)** — `learned_shadow_fusion` LRU
  eviction restricted to cluster-scoped buckets via the new
  `is_cluster_scoped_bucket` predicate; the `global` and per-query-type
  fallback chain stays intact.
- **`ars_parameter_policy` schema robustness** — schema_version peek before
  typed deserialize (R8); CAS predicate uses schema-aware COALESCE default
  (R8); `>` rather than `!=` for future-schema preservation (R15);
  `repair_corrupt_parameter_policy` wraps load+delete in `BEGIN IMMEDIATE`
  (R10).
- **R10 P2 SQL-fallback cluster id atomicity** — split
  `query_cluster_id_from_snapshot` (event payload) from `query_cluster_id`
  (read-time alpha selection).
- **M-5 / M-6 rollback / outer-blend** — anchors `static_threshold` on
  config default when `runtime_adoption_weight ≈ 0`; outer-blends ARS
  simplex against `legacy_score` by adoption weight.
- **L1 / L4 / L5 / L7** — `sanitize_bootstrap_priors` cap; auth-policy
  regression locks for `/api/trust-measurement` + `/api/ars-acceleration-gate`;
  doctor recovery covers Corrupt policy rows; release-gate test coverage.

### Added

- New `RecallEvent.query_top_vec_memory_id_at_recall: Option<String>`
  field for memory-id-remap bucket resolution.
- New 4 per-surface `ars_effective_scalars` keys
  (`judge_sample_rate_{cold_start,warm}_{synthesis,concept_summary}`)
  with `ars_effective_scalar_with_legacy_fallback` helper.
- New `repair_corrupt_parameter_policy(conn) -> RepairCorruptOutcome`
  public helper.
- New `is_cluster_scoped_bucket(key)` predicate.

### Schema

- Snapshot `ars_effective_scalars` blob gains 4 new per-surface keys.
- `learned_shadow_fusion` LRU enforces 4096-entry cap (cluster-scoped only).
- `policy.adoption_weights` warn-cap at 4128 (warn-only, no eviction).

## [0.28.7] — 2026-05-02

Audit-driven hardening on v0.28.6. Closes 4 HIGH + 4 MED items from the
2026-05-02 v0.28 audit. 4 codex review rounds saturated to 0 P1 + 1 deferred
P2; default-OFF behavior bit-identical to v0.28.6. 1419 tests / 0 fail / 3
ignored.

### Fixed

- **H0** — `[ars.llm_judge].enabled` and `[ars.llm_judge.nightly_cron].enabled`
  defaults reverted from `true` (v0.28.6) back to `false` in code AND
  embedded `default.toml` per the v0.28 charter Non-Goal "Do not make LLM
  judge default-on". Routine `cargo install` upgrade no longer triggers
  implicit LLM API spend.
- **H1** — `bootstrap_priors_from_replay` consumer guarded against
  placeholder `signal_hint` producer until v0.29 producer lands.
- **H2** — `apply_local_fixes` performs drift-triggered Canary→Shadow
  rollback via `refresh_ars_parameter_policy` when
  `judge_calibration_state.judge_drift_alert*` is positive.
- **H3** — `route_context` shadow buckets isolated in separate
  `CONCEPT_SUMMARY_BY_CLUSTER_SHADOW_CAP = 4096` LRU.
- M-1 input-side `JudgeSurface` threading; M-2 watermark cutoff; M-9
  `DrainStats` per-reason counters + ledger saturation doctor check.

## [0.28.6] — 2026-05-02

ARS default-on + Trust & Measurement.

### Added

- `[ars.acceleration]`, runtime LLM judge, and nightly calibration
  default-on; runtime adoption fail-closed behind `ars_parameter_policy`.
- Scoped adoption weights for recall fusion/query/cluster and scalar
  surfaces.
- New `rein_trust_measurement` MCP tool, `rein trust-measurement` CLI,
  and `GET /api/trust-measurement` REST route — unified release-gate +
  eval-gates + index-consistency + active-learning report.

## [0.28.5] — 2026-05-01

Gradual ARS runtime adoption.

### Added

- `runtime_adoption_weight` field in `ars_parameter_policy`.
- Recall fusion, synthesis/concept gates, judge sample rates, LLM
  feedback decay, and SignalHint-derived useful-rate priors all gate
  through `runtime_adoption_weight`.

### Changed

- Adoption weight moves by at most `0.05` per durable adaptive snapshot.

## [0.28.4] — 2026-05-01

ARS acceleration full pass + new `rein_ars_acceleration_gate` MCP tool
(39 → 40 tools at v0.28.6).

## [0.28.3] — 2026-05-01

ARS dynamic scalar expansion: policy-gated dynamic adoption extended from
recall fusion to synthesis/concept cold-start and useful-rate thresholds.

## [0.28.2] — 2026-05-01

ARS dynamic parameter policy: `ars_parameter_policy` metadata activation,
trust-weighted static-to-learned fusion adoption, κ/drift-gated LLM judge
`weight_decay_rate`, `/api/adaptive` policy status, `rein doctor` policy
health checks.

## [0.28.1] — 2026-04-30

ARS recall canary activation: persists replay-learned global/query-type/
cluster six-dimensional fusion weights in
`AdaptiveState.learned_shadow_fusion`.

## [0.28.0] — 2026-04-30

ARS acceleration groundwork: default-off, shadow-first acceleration
controller. `/api/adaptive` exposes `ars_acceleration.shadow_fusion_replay`
preview fields.

## [0.27.6] — 2026-04-30

Codex hook parity + deployment hardening: 6 Codex hook events configured
by `rein init`, validated by `rein doctor`. Conservative deny-only shell
guardrails.

## [0.27.5] — 2026-04-29

R10-residual cleanup: cold archive too-large backoff, Cap A 4096-bucket
LRU eviction, cron `cron_claims` pre-LLM dedup.

## [0.27.4] — 2026-04-29

Audit-team remediation: 5-agent fan-out closed 1 CRIT + 8 HIGH + 9 MED +
5 LOW from a v0.27.3 audit. 10 codex rounds drove P1 to 0. 1265 tests.

## [0.27.3] — 2026-04-28

Full-audit remediation. Released to GitHub.

## [0.27.2] — 2026-04-27

Judge ledger / cache reaper: `judge_call_ledger` daily-cap reservation
shared across runtime + cron; judge cache reaper.

## [0.27.1] — 2026-04-27

E direction — runtime LLM judge. Opt-in via `[ars.llm_judge].enabled = false`.
Hooks at synthesis (Cap B) and concept-summary (Cap A) mint time. **7-invariant
judge contract J1-J7**. New MCP tools `rein_judge_synthesis` +
`rein_judge_concept_summary`. `[llm]` config inheritance.

## [0.27.0] — 2026-04-26

Cap A mirror feedback + fact-layer dedup: `rein_feedback_concept_summary`
mirrors Cap B's loop onto concept living-summary. Triple extraction +
N-memory merge + temporal supersede direction.

## [0.26.2] — 2026-04-26

32-bug security + correctness hotfix: 8 HIGH + 8 MEDIUM original audit +
16 audit-cycle additions across 11 follow-up codex rounds. Auth default-deny
via `http_request_needs_auth(method, path, gui_enabled)`. Recall correctness
with status-aware SQL filters. 1002 tests.

## [0.26.1] — 2026-04-25

D direction wiring fix + cold_archive eval. v0.26.0 hardcoded `query_type =
"Semantic"` made the per-cluster gate dead code for 5 of 6 query types;
fixed.

## [0.26.0] — 2026-04-25

ARS Cap C + D direction full vertical. Cap C cold-tier archival summary
(`rein_archive_summary_refresh`). D direction event-sourced loop:
`SynthesisInteraction` → `synthesis_feedback` consumer → per-query gate.

## [0.25.x] — 2026-04-24/25

ARS Cap B + Synthesis Lab. Opt-in recall-time LLM narrative synthesis
(`rein_recall` extended with `synthesize=true`). Synthesis Lab GUI page.
Hybrid hit-checker (Snowball Porter2 stem + Gemini cosine fallback).
LLM-judged hit checker (`REIN_EVAL_JUDGE=llm`).

## [0.24.0] — 2026-04-24

ARS Cap A — concept living-summary. Per-concept rolling LLM summary
refreshed via L3 adaptive policy + L4 concurrent CAS. Cross-cutting
peek+commit refactor across 5 consumer offsets. New MCP tools
`rein_concept_state` + `rein_concept_summary_refresh`. 819 tests.

## [0.23.0] — 2026-04-23

Resummerize + 7-invariant Lossless Compression Contract. LLM-driven
canonical recompression at the 10 KB `MergeInto` cap. Atomic
`apply_resummerize` with 5-way CAS + 3-strike exhaustion fuse + 5-minute
stale-claim takeover. Paired `rein-eval` McNemar non-inferiority test. 750
tests.

## [0.22.0] — 2026-04-22

KG pool + service wiring + try_get fast-path. 675 tests / 7 codex audit
rounds.

## [0.21.0] — 2026-04-20

A1 Operation Registry. `#[op]` proc-macro: each operation authored **once**
in source, dispatched via `inventory` to thin CLI / MCP / REST adapters.
Eliminated three parallel hand-maintained registries. 625 tests.

---

For pre-v0.21 history (v0.4 → v0.20), see git log and the GitHub Releases
page. The `v0.21 → v0.28` arc rebuilt rein around three axes: a unified
operation registry, an adaptive read-side synthesis (ARS) stack with
feedback-driven gates, and end-to-end audit-cycle hardening of every
adaptive surface.

[Unreleased]: https://github.com/lyr1cs/rein/compare/v0.30.1...HEAD
[0.30.1]: https://github.com/lyr1cs/rein/releases/tag/v0.30.1
[0.30.0]: https://github.com/lyr1cs/rein/releases/tag/v0.30.0
[0.28.18]: https://github.com/lyr1cs/rein/releases/tag/v0.28.18
[0.28.17]: https://github.com/lyr1cs/rein/releases/tag/v0.28.17
[0.28.16]: https://github.com/lyr1cs/rein/releases/tag/v0.28.16
[0.28.15]: https://github.com/lyr1cs/rein/releases/tag/v0.28.15
[0.28.14]: https://github.com/lyr1cs/rein/releases/tag/v0.28.14
[0.28.13]: https://github.com/lyr1cs/rein/releases/tag/v0.28.13
[0.28.12]: https://github.com/lyr1cs/rein/releases/tag/v0.28.12
[0.28.11]: https://github.com/lyr1cs/rein/releases/tag/v0.28.11
[0.28.10]: https://github.com/lyr1cs/rein/releases/tag/v0.28.10
[0.28.9]: https://github.com/lyr1cs/rein/releases/tag/v0.28.9
[0.28.8]: https://github.com/lyr1cs/rein/releases/tag/v0.28.8
[0.28.7]: https://github.com/lyr1cs/rein/releases/tag/v0.28.7
[0.28.6]: https://github.com/lyr1cs/rein/releases/tag/v0.28.6
[0.28.5]: https://github.com/lyr1cs/rein/releases/tag/v0.28.5
[0.28.4]: https://github.com/lyr1cs/rein/releases/tag/v0.28.4
[0.28.3]: https://github.com/lyr1cs/rein/releases/tag/v0.28.3
[0.28.2]: https://github.com/lyr1cs/rein/releases/tag/v0.28.2
[0.28.1]: https://github.com/lyr1cs/rein/releases/tag/v0.28.1
[0.28.0]: https://github.com/lyr1cs/rein/releases/tag/v0.28.0
[0.27.6]: https://github.com/lyr1cs/rein/releases/tag/v0.27.6
[0.27.5]: https://github.com/lyr1cs/rein/releases/tag/v0.27.5
[0.27.4]: https://github.com/lyr1cs/rein/releases/tag/v0.27.4
[0.27.3]: https://github.com/lyr1cs/rein/releases/tag/v0.27.3
[0.27.2]: https://github.com/lyr1cs/rein/releases/tag/v0.27.2
[0.27.1]: https://github.com/lyr1cs/rein/releases/tag/v0.27.1
[0.27.0]: https://github.com/lyr1cs/rein/releases/tag/v0.27.0
[0.26.2]: https://github.com/lyr1cs/rein/releases/tag/v0.26.2
[0.26.1]: https://github.com/lyr1cs/rein/releases/tag/v0.26.1
[0.26.0]: https://github.com/lyr1cs/rein/releases/tag/v0.26.0
[0.25.x]: https://github.com/lyr1cs/rein/releases?q=v0.25
[0.24.0]: https://github.com/lyr1cs/rein/releases/tag/v0.24.0
[0.23.0]: https://github.com/lyr1cs/rein/releases/tag/v0.23.0
[0.22.0]: https://github.com/lyr1cs/rein/releases/tag/v0.22.0
[0.21.0]: https://github.com/lyr1cs/rein/releases/tag/v0.21.0
