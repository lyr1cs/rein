# Operations

This chapter is the day-to-day operator guide for a Rein store. Use
`rein --help` for exact flag spelling on the installed version.

## Memory Workflows

Store a memory:

```bash
rein store --topic debugging --content "Connection pool exhaustion was fixed by lowering worker fanout." --importance high --keywords database,pool
```

Recall memories:

```bash
rein recall "connection pool" --topic debugging --limit 10
```

Useful recall filters include `--keyword`, `--from`, `--to`, `--expand`, and
`--synthesize`. Synthesis is opt-in per request and also requires
`[ars].recall_synthesis_enabled = true` plus a configured LLM provider.

Inspect recent and canonical memories:

```bash
rein recent --limit 20
rein canonicals --limit 20
rein evidence <canonical_id> --limit 20
```

Update a memory by ID:

```bash
rein update <memory_id> --content "Updated content" --importance critical
```

Forget a memory by ID:

```bash
rein forget <memory_id>
```

`forget` is destructive. It removes the memory row and related index or graph
references in one operation.

## Cleanup And Maintenance

Preview broad cleanup before changing the store:

```bash
rein cleanup --all --dry-run
```

Run cleanup on an explicit scope:

```bash
rein cleanup debugging
rein cleanup --topics debugging,operations
rein cleanup --pattern "debug*"
rein cleanup --all
```

Destructive cleanup requires an explicit scope such as `--all`, a topic, a topic
list, or a pattern. Cleanup resolves topic groups, consolidates fragmented topic
variants, deduplicates memories, and refreshes adaptive state.

Consolidate topics without the full cleanup pipeline:

```bash
rein consolidate debugging --dry-run
rein consolidate debugging
rein consolidate --pattern "debug*" --merge-variants
rein consolidate --all --merge-variants
```

Run dedup directly:

```bash
rein dedup --dry-run
rein dedup
rein dedup --merge-variants
```

Inspect dedup decisions:

```bash
rein dedup-log --limit 50
rein dedup-log --canonical <canonical_id>
rein dedup-log --operator llm_verdict
```

Run garbage collection:

```bash
rein gc --dry-run
rein gc
rein gc --threshold 0.05
```

`gc` applies decay and prunes weak STM memories below the configured or supplied
threshold.

### Scheduling the adaptive pipeline

Nothing inside rein schedules the adaptive pipeline. It runs at the end of a
non-dry-run `rein gc`, and after `rein consolidate` / `rein dedup` when they
changed something; `rein serve` (stdio, HTTP, GUI) never runs it. Every
slow-channel learner lives inside that pass — the M-steps, the LLM judge
queue drain, the human/judge pair consumer, the `ars_parameter_policy`
refresh, A12 calibration — so a store without a scheduled pass accumulates
events and learns nothing from them.

The no-op trigger is:

```bash
rein gc --threshold 0
```

Prune removes memories whose strength is *below* the threshold, so `0` prunes
nothing, decay self-limits to once per 24 h, and the full pipeline still runs.
Drive it from the host timer. macOS launchd (the cron equivalent on Linux is
`*/15 * * * * rein gc --threshold 0`):

```xml
<key>ProgramArguments</key>
<array>
  <string>/bin/zsh</string>
  <string>-lc</string>
  <string>export REIN_LOG=info; exec /path/to/rein gc --threshold 0</string>
</array>
<key>StartInterval</key>
<integer>900</integer>
<key>RunAtLoad</key>
<true/>
```

- The pass holds a per-database lock; an overlapping tick exits without doing
  anything, so a short interval is safe.
- A12 calibration needs a quiet database for the length of the pass. A write
  that lands meanwhile (a hook store, a GUI vote, a judge verdict) fails
  `a12_refresh` with `A12 local recall snapshot advanced`, and the run is
  recorded as `failed`. Every earlier stage (judge drain, pair consumer,
  policy refresh) has already completed, and the next tick retries; `rein
  doctor` shows such a run as a WARN on `adaptive_pipeline_last_run`.
- Do not start the first tick while a `rein serve` is starting: both open
  the database for writing and the tick can exit with `database is locked`.
- A daemon installed outside a source checkout must also export
  `REIN_EVAL_GATE_ROOT` (see Diagnostics, `release_gate`).
- Watch `rein doctor`: `adaptive_pipeline_last_run` (age and outcome),
  `judge_call_ledger` (calls in 24 h) and `judge_calibration` (`human_pairs`,
  `human_kappa`).

Organize related-memory links:

```bash
rein organize --max-links 5
```

Maintain knowledge graph concept names:

```bash
rein dedup-concepts
```

Refresh optional slow-channel summaries only when the matching feature is
enabled:

```bash
rein resummerize --dry-run
rein resummerize --canonical-id <canonical_id>
rein archive-summary-refresh <memory_id>
```

Capability A concept summaries, Capability B recall synthesis, Capability C
cold archival summaries, intelligent merge, and runtime LLM judge features are
configuration-gated and remain inactive unless enabled.

Concept living-summary refresh is exposed through the `rein_concept_summary_refresh`
MCP tool and `POST /api/concepts/summary_refresh` REST route rather than a CLI
subcommand.

## Vector Durability And Model Migration

Every live memory should have a row in `vec_memories`. The embedding cache is a
bounded, 30-day store, so a cache entry is not durable coverage: after eviction
a memory with no vector row drops out of vector recall entirely.

```bash
rein warmup                          # fill missing vector rows, then rebuild HNSW
rein warmup --trust-existing-vectors # attest legacy rows as the configured model
rein warmup --reembed-all            # re-embed every live row under the current model
```

`warmup` streams the gap in pages: it reads the ids of live memories without a
vector row, then for each page fetches the text, writes rows for cache hits and
embeds the misses. The HNSW index is rebuilt once at the end, over the same live
scope.

A page is a read unit, not a request. Embedding requests are packed by size (a
character budget and a per-request text cap), so a very large memory travels
alone; a failed request is split down to single texts, so one text the provider
cannot embed fails by itself; and a rate-limit response is waited out for the
quota window before the retry. When the provider stops answering, or refuses
every request, the run falls back to one attempt per request until something
succeeds again.

The final line reports three outcomes separately:

- **embedded / restored from cache** — the memory has a vector row now.
- **errors** — transient or unexplained failures (outage, rate limit, timeout,
  storage). The memory is tried again on the next run.
- **refused by the embedding provider** — the provider answered a request
  holding only that text with 400, 413 or 422 while it embedded other texts in
  the same run. The memory is recorded (per memory, model and text hash), stays
  searchable through the lexical index, and is not sent again until its text or
  the embedding model changes. Refusals are not counted as errors.

### The provenance stamp

The vector table carries a `vec_rows_provenance` metadata stamp of the form
`model:dims`. The first vector written to an empty table claims it for that
model. After that, a writer whose configured model differs is refused, so two
processes with different configurations can never mix embedding spaces in one
table.

A table written before v1.4 has no stamp. Until it is attested, checked vector
writes are refused: memories are still stored and still searchable through the
lexical index, but they get no vector and are flagged for a later vector pass.
Resolve it once, right after upgrading:

- the rows were produced by the configured model → `rein warmup --trust-existing-vectors`
- the embedding model changed → `rein warmup` (which migrates) or `rein migrate --reindex`

`rein doctor` reports this as `vector_provenance`, and `vector_store` reports
coverage over live memories together with HNSW membership.

### Model migration

When the configured model differs from the stamp, `warmup` re-embeds the live
scope and replaces the vector table atomically: embeddings stream into a staging
table, each staged row is revalidated against the live text and status at
publish time, and the swap, the provenance stamp and the cluster reset commit
together. Live memories whose vector was written while the migration was
staging, or whose row was skipped at publish, are flagged for re-embedding by
the next adaptive pass.

If the migration cannot complete — no provider, an outage, a rate limit that
does not clear, a storage error — the old vector table is left untouched and the
HNSW index is left marked dirty rather than rebuilt from vectors in the old
embedding space. Memories the provider refuses on their own (see above) do not
stop it: they are recorded, the new index is published without them, and the
report lists how many.

**After upgrading a running deployment**: restart every rein process. A process
still running the previous configuration is refused vector writes once the store
is stamped for the current model.

To change the model on purpose (another vendor, another dimension), follow
[Switching the embedding model](#switching-the-embedding-model) below:
`rein providers set embedding …` edits the configuration, `rein warmup
--reembed-all` performs this migration, and `rein migrate --reindex` remains the
lexical/vector reindex path for a stamped table.

## Workers And Queues

Rein has file-backed queues for work that should not block the hot path.

Drain queued memory extraction jobs:

```bash
rein worker memory
```

Drain store-time gray-zone dedup jobs:

```bash
rein worker dedup-queue
```

Run cleanup inline through the worker entrypoint:

```bash
rein worker cleanup --all --dry-run
rein worker cleanup debugging
rein worker cleanup --pattern "debug*"
```

Drain queued cleanup and merge-refinement work:

```bash
rein worker cleanup-queue
rein worker merge-refinement-queue
```

### LLM judge queue

Judge jobs are file-backed at `<buffer dir>/queue/<db_hash>/judge_queue.jsonl`
and have no `rein worker` subcommand: the queue drains only in the
`judge_drain` stage of the adaptive pipeline (see *Scheduling the adaptive
pipeline* above). Three producers feed it:

- **Runtime sampling** — the rate is `0` while `ars_parameter_policy` is in
  Shadow. It rises only after at least 30 (judge verdict, explicit thumb)
  pairs on the same synthesis within 7 days with κ ≥ 0.6, which the runtime
  path cannot produce by itself. That is the v0.28.7 cost gate, not a fault.
- **Structural anchors** — `[ars.llm_judge.structural_anchors] mode =
  "monitor"` adds a few deterministic probe calls per `interval_secs`. They
  prove the judge path works (`judge_call_ledger` non-zero,
  `structural_status=ready`) and never promote anything.
- **Manual trigger** — the `rein_judge_synthesis` MCP tool enqueues a judge
  for a given `synthesis_id`, bypassing sampling but counting against
  `daily_call_cap`. This is how an MCP-only client (Claude Code, Codex)
  produces verdicts.

At drain time the job must still match a synthesis-cache entry younger than
`[ars.llm_judge].cache_ttl_secs` (default 600; `0` disables the check), or it
is dropped and counted as `dropped_contract`. With a timer-driven pipeline,
`cache_ttl_secs` must exceed the tick interval plus the pass duration — a
15-minute tick wants `cache_ttl_secs = 1800`.

A human pair is a judge verdict plus an explicit thumb on the same
`synthesis_id`. Thumbs come from the GUI synthesis card (which needs a
write-capable auth posture, see `07-security.md`) or from `rein_feedback`
with `synthesis_interaction` / `explicit_thumb`. `rein doctor`'s
`judge_calibration` line reports `human_pairs` and `human_kappa`; the pair
consumer runs before the drain inside a pass, so a verdict is counted on the
following tick.

Use `rein doctor` to inspect queue health, dead letters, provider readiness,
database state, and side-index status.

## Agent Hooks

`rein init` configures the MCP clients you select. For Codex CLI it also
enables the Codex hook engine (skip with `--no-hooks`) and installs
`~/.codex/hooks.json` entries for:

- `SessionStart` -> `REIN_AGENT_LABEL=codex rein hook session-start`
- `PreToolUse` -> `REIN_AGENT_LABEL=codex rein hook pre`
- `PermissionRequest` -> `REIN_AGENT_LABEL=codex rein hook permission`
- `PostToolUse` -> `REIN_AGENT_LABEL=codex rein hook post`
- `UserPromptSubmit` -> `REIN_AGENT_LABEL=codex rein hook prompt`
- `Stop` -> `REIN_AGENT_LABEL=codex rein hook stop`

Codex hook payloads are not identical to Claude Code payloads. Rein maps Codex
fields such as `hook_event_name`, `tool_input`, `tool_response`, `prompt`,
`last_assistant_message`, and `transcript_path`. `PostToolUse` and `Stop` feed
the same extraction queue used by Claude Code hooks. `PreToolUse` and
`PermissionRequest` are deny-only guardrail hooks for obviously destructive
shell commands.

Codex context injection is explicit opt-in:

```toml
[hooks.codex]
inject_prompt_context = true
inject_session_context = true
max_additional_context_chars = 1200
```

When enabled, `SessionStart` emits bounded project context and
`UserPromptSubmit` emits bounded relevant memory context using Codex's official
`hookSpecificOutput.additionalContext` JSON shape. Hook diagnostics are written
to stderr; stdout is kept empty unless Rein emits an official Codex hook JSON
object.

### Claude Code prompt-time context

Claude Code sends the same `hook_event_name` + `prompt` payload to
`UserPromptSubmit` hooks and accepts the same `hookSpecificOutput.additionalContext`
reply, so the hook binary is shared; only the policy table differs:

```toml
[hooks.claude]
inject_prompt_context = true
prompt_context_source = "recall"   # or "working_set"
max_additional_context_chars = 1200
```

`prompt_context_source = "recall"` runs `recall_fast` over the memory database
(local FTS / KG / cached-vector channels; no query expansion, no LLM reranker,
no Supermemory, no remote embedding) and emits a `RecallComplete` event. The
injected context ends with `rein_feedback: request_id=<id> memory_ids=<ids>`
so the agent can call `rein_feedback` with what it actually used; without
that feedback the recall is traffic, not a training sample. Register the hook
in `~/.claude/settings.json` (see [Integrations → Claude Code hooks](integrations.md#claude-code-hooks), `timeout` 10 recommended; Claude Code discards the output and lets
the prompt through if the hook exceeds its timeout). `rein doctor` lists the
installed Claude Code hooks under `claude_hooks`.

## GUI Service Management

The GUI requires a binary installed with `--features gui` and an HTTP token
unless unauthenticated loopback was explicitly configured.

The token is read from the process environment first and then from
`~/.rein/secrets.env`. Storing it once with `rein keys set REIN_HTTP_TOKEN`
(hidden prompt, or `--stdin`) lets the service, `rein doctor` and every other
command read the same value without exporting it into each shell; the examples
below use the environment variable for brevity.

Start and stop the background GUI service:

```bash
export REIN_HTTP_TOKEN="change-this-token"
rein gui on
rein dashboard
rein gui off
```

Run the GUI in the foreground for logs:

```bash
export REIN_HTTP_TOKEN="change-this-token"
rein serve --gui
```

The GUI serves static assets at the HTTP root and uses token-protected API
routes under `/api/*`. If the browser shows a token prompt, use the same token
as `REIN_HTTP_TOKEN`.

Feedback from the GUI (synthesis thumbs, dwell, clicks) is a REST write. Under
`[server].auth = "public"` with `public_url` / `allowed_hosts` configured the
server refuses every REST write with 403, loopback included, so the GUI is
read-only; since v1.4.1 the synthesis card shows that refusal instead of
reporting the vote as recorded. For a GUI that can write, run `oauth` (paste
the owner `REIN_HTTP_TOKEN` once under Settings → Apply Token; the session is
a per-browser cookie) or `bearer_required`.

Since v1.4.1 `rein serve` exits promptly on SIGINT/SIGTERM even while the
side-index warmup is running, and the Tantivy rebuild at startup produces a
single segment (seconds rather than minutes on a 10k-memory store).

Since v1.4.2 the HTTP server keeps a small sidecar next to the database,
`<db dir>/<db file name>.mcp-sessions-<bind>-<port>-<hash>.json` (mode 0600), holding the `initialize`
parameters of every Streamable HTTP session seen (capped at 1024 entries and
4 MiB in total, oldest dropped; a session whose `initialize` exceeds 16 KiB is
not retained). It lets expired and pre-restart sessions resume without the
client re-initializing. It contains session ids and the client-reported
name/version/capabilities only — no tokens, no memory content. It is safe
to delete while the server is stopped; the only effect is that clients
holding a pre-restart session id get one `404 Session not found` and
re-initialize. `rein doctor` shows its state under `mcp_session_store`.

## Proxy Service Management

Start and stop the record-only proxy:

```bash
export REIN_PROXY_TOKEN="change-this-token"
rein proxy on
rein dashboard
rein proxy off
```

Run it in the foreground while validating client routing:

```bash
export REIN_PROXY_TOKEN="change-this-token"
rein serve --proxy
```

Set client base URLs to the local proxy and send `x-rein-token` from
`REIN_PROXY_TOKEN`. For OpenAI-compatible clients, the default proxy port is
`8690`; for Anthropic-compatible clients, set the provider base URL to the same
origin. Codex API-key proxy examples use a custom provider with
`env_http_headers = { "x-rein-token" = "REIN_PROXY_TOKEN" }`.

The proxy is record-only. It forwards upstream requests and responses, mirrors
eligible artifacts, and queues extraction work when enabled; it does not modify
the prompt or inject recalled memories.

## Providers And API Keys

`rein providers status` (also `rein status`) lists every AI surface — embedding,
extraction, async memory, intelligent merge, query expansion, LLM rerank, recall
synthesis, concept summaries, cold archive, resummerize, judge, nightly judge,
Supermemory — with the provider and model it resolves to, the config table that
decided it, and the key it needs. Keys are shown masked (`AIza••••3f2a`).
`--probe` calls each provider once (5 s timeout each) and reports `ok`,
`unauthorized`, `unreachable`, or for embeddings `dimension_mismatch`; `--json`
prints the same report as `GET /api/providers`.

### Changing a surface

```bash
rein providers vendors                                             # names, default endpoints, key env vars
rein providers show judge                                          # what the judge resolves to right now
rein providers set judge --provider openrouter --model anthropic/claude-sonnet-4.5
rein keys set OPENROUTER_API_KEY                                   # hidden prompt; or --stdin / --value
rein providers status --probe
launchctl kickstart -k gui/$(id -u)/com.rein.gui                   # services read config at boot
```

Anthropic directly, for example a small model for the judge, summaries and
extraction while embeddings stay on an embedding vendor:

```bash
rein keys set ANTHROPIC_API_KEY --stdin < key.txt
rein providers set llm --provider anthropic --model claude-haiku-5-5
rein providers set extract --provider anthropic --model claude-haiku-5-5 --disable-thinking true
rein providers status --probe
```

Three things differ from other vendors there. rein sends no `temperature` to
Anthropic (its current models reject a non-default value), so the LLM reranker
is not guaranteed to produce the same ordering twice — keep the reranker on a
vendor that accepts `temperature = 0` if that matters. `disable_thinking` is sent
as a request field rather than a `/no_think` prompt line. And OpenAI-compatible
LLM tables default to `max_input_chars = 16000`; raise it in `[extract.openai]`
and `[llm.openai]` for a model with a large context window.

`rein providers set` edits `config.toml` in place with comments preserved,
validates the result (unknown vendors, vendors without the needed API, invalid
auth headers) and refuses to write on failure; `--dry-run` prints the resulting
TOML. Surfaces: `embedding`, `extract`, `async_memory`, `intelligent_merge`,
`query_expansion`, `reranker`, `resummerize`, `ars` (synthesis + concept
summaries + cold archive), `judge`, `llm` (global default). Vendor-specific
embedding options ride on the same command: `--dimensions`,
`--send-dimensions`, `--encoding float|base64_int8`, `--query-input-type`,
`--document-input-type`, `--max-batch`; chat options are `--auth-header
bearer|x-api-key|api-key`, `--disable-thinking`, `--api-key-env`, `--endpoint`.

### Keys

`rein keys list` shows every key the current wiring needs, where it comes from
(`env`, `secrets_file`, `config_file`) and which surfaces use it. `rein keys set
NAME` writes `~/.rein/secrets.env` (created `600`, directory `700`); `rein keys
unset NAME` removes one; `rein keys probe [NAME]` verifies. Process environment
variables always win over the file, so a launchd plist that sets
`GEMINI_API_KEY` keeps working. A key written as `api_key = "…"` inside
`config.toml` is honoured but flagged — move it with `rein keys set` and delete
the line.

### Switching the embedding model

1. `rein providers set embedding --provider <vendor> --model <model> --dimensions <n>`
   (dimensions must match the model; Perplexity `pplx-embed-v1-4b` = 2560,
   OpenAI `text-embedding-3-large` = 3072, Gemini = 3072).
2. `rein keys set <KEY_ENV>` if the vendor needs one.
3. `rein providers status --probe` — the key must be `ok` and the probe must not
   report `dimension_mismatch`; the `vector index` line now shows ✗.
4. `rein warmup --reembed-all` — re-embeds every live memory, swaps the vector
   table atomically, restamps provenance, rebuilds HNSW.
5. Restart `com.rein.gui` / `com.rein.adaptive-tick` and any host-spawned
   `rein serve`.
6. `rein providers status` shows `vector index … ✓`.

While the stamp and the configuration disagree, vector writes are refused and
new memories stay FTS-only; that is the existing safety behaviour, not a
regression.

## Hub Sync

Hub sync uploads this device's long-term memories to a rein hub you run. It is
off until you enable it, and it is unrelated to `rein sync` and `[sync]`, which
are the Supermemory integration.

```bash
rein keys set REIN_HUB_TOKEN        # the device token the hub gave you
rein hub enable --hub https://hub.example
rein hub status
rein hub push
```

The first subsections are for everyone who uses it. From "How a push works"
on, the section describes the mechanism in the detail a maintainer needs; the
short list of rules that code changes must keep is in `AGENTS.md` ("Key
Invariants").

### Before you enable

- The hub is a rein server on a database that was made a hub; see
  [Running A Hub](#running-a-hub). Device and hub speak protocol version 1
  (`crates/rein/src/hub/protocol.rs`); a hub answers a request in any other
  version with 400.
- No command on the device deletes this device's data from a hub. `rein hub
  disable` and `rein hub enable --reset` both leave at the hub what was
  uploaded. Removing it is done on the hub (`rein hub upload forget`, `rein
  hub device purge`).
- A hub that is not on this machine is reached through the system's or the
  environment's proxy when one is configured. With `--allow-http` to such a
  hub, that proxy sees the token and the memory text.
- A scheduled `rein gc` uploads on every run by default (up to 500 items);
  `--no-push-after-gc` turns that off.
- The hub URL is stored in the database file, so it travels with every copy
  of that file.
- `rein hub enable --hub <url> --reset` is the remedy when the device's record
  of what the hub holds is wrong: it drops the record and uploads everything
  again (see `--reset` below for what the hub is then not told).

### Commands

- `rein hub enable --hub <url> [--allow-http] [--no-push-after-gc] [--moved | --reset]`
  switches it on for the current database, records the settings in the
  database (not in `config.toml`), puts in the queue what has to be looked at
  (see "What enable marks"), and prints how many items are pending. The URL
  must be `https://`; `http://` is accepted only for a loopback host or with
  `--allow-http`. Running it again with the same URL is safe, and is how you
  change the options. It takes the push lock: while a push is running it does
  nothing and says so.
- **Changing the hub URL.** rein cannot tell from a URL whether it is the same
  hub. When the URL differs from the recorded one in scheme, host, port or
  base path (or the recorded one cannot be read), `rein hub enable` changes
  nothing and asks you to choose:
  - `--moved` — the same hub is reachable at a new address. Everything the
    device knows about what the hub holds, and everything waiting to be sent,
    is kept.
  - `--reset` — a different hub, or one whose data is gone. The device forgets
    what it believed the hub holds and uploads everything again; the revision
    counter goes on. The old hub is told nothing more, and the command prints
    how many removals it will therefore never hear about: the memories the
    device believed that hub holds or may hold and that are gone or no longer
    live here, counted as forgets (those you forgot) and withdrawals (the
    rest). Deletions made while hub sync was disabled are included. The old
    hub keeps those memories. `--reset` with an unchanged URL is allowed and
    forces a full upload.

  Neither option touches the token. `REIN_HUB_TOKEN` stays as it was, and the
  next push sends it to the new address, including the push that follows a
  scheduled `rein gc`. When the new address is another hub (`--reset`), or
  the hub gave you a new token with its new address (`--moved`), set that
  token with `rein keys set REIN_HUB_TOKEN` before the next push; otherwise
  the old hub's token is sent to the new host. `rein hub enable` itself sends
  nothing.
- `rein hub disable` switches it off. Nothing is deleted locally, and no push
  starts after it; the hub's copy goes stale until the next `rein hub enable`.
  A push checks the switch once, when it starts: one that is already running
  is not stopped and finishes.
- `rein hub status [--json]` shows the switch, the hub's host name, whether the
  token is set, how many items are pending (and, after a request got no
  answer in time, a `requests:` and a `slow item:` line, `request_limit`,
  and `slow_item_at` in the JSON; see "Push
  results"), how many memories the hub holds or
  may hold (`held`), `tombstones`, the time and result of the last push, and
  the time of the last reconciliation (`reconciled` in the text,
  `last_reconcile_at` in the JSON; `never` or `null` when no time is recorded:
  before the first one, and after an open of the database recreated `hub_sent`
  or `hub_outbox` while hub sync is or was in use, which removes the recorded
  time; see "The daily reconciliation"). Memories waiting for a successor (`deferred`
  in a push report) have no figure of their own here and are among the
  pending items.
  `tombstones` counts the ids the device has on record as taken out of the
  hub again: the hub acknowledged their withdrawal, or the upload of a
  successor that named them. The record is kept while the memory still
  exists locally (so that it is uploaded again if it becomes live again, and
  forgotten at the hub if you forget it), or while a forget for it is
  waiting. After the memory is deleted the record stays until a push has
  dealt with that memory's queue entry (for a memory deleted while hub sync
  was disabled, a push after the next `rein hub enable`). `rein hub enable
  --reset` removes all of them. It never prints the token or the rest of the
  URL.
- `rein hub push [--dry-run] [--limit N]` sends what is pending and prints a
  report. See "Push results" for the results and the exit code. A push
  whose last reconciliation is more than 24 hours back reconciles first (see
  "The daily reconciliation"); `--dry-run` never does, so right before such a
  push it can report less than the push then sends. A dry run passes the same
  checks as a push, draws no revision and writes nothing.
- `rein doctor` has a `hub_sync` check: `disabled` while off; when on, the
  pending count and the last push, with a warning for a missing token, plain
  `http://` to a host that is not loopback, a database other than the enabled
  one, or a last push that did not end `ok`. Whatever the switch says, it
  also warns:
  - when a hub table is missing; it names the table and says what that
    breaks and how it heals. A missing `hub_state` or `hub_outbox` is reported
    on every database. A missing `hub_sent` is reported when hub sync is or
    was in use on the database (see "Whether hub sync was ever enabled"), and
    also when `hub_state` is missing with it, because nothing can then say
    whether it was. On a database that never used hub sync a missing
    `hub_sent` alone is not reported.
  - while the marker `healed_at` exists: an open of the database recreated a
    hub table, empty, and what the device knew about the hub may be gone. The
    warning says to run `rein hub enable` again, with `--reset` if the record
    of what the hub holds was lost; `rein hub enable` removes the marker. (On
    a hub database the `hub_server` check reports the marker instead, and
    `rein hub server enable` removes it.)
  - when `hub_sent` or `hub_outbox` holds rows although neither
    `ever_enabled` nor the switch says hub sync was ever used: the settings
    were lost.
  - when the setting `ever_enabled` holds anything but `1`.

  See "Damaged or missing hub state" and "If the hub tables were damaged".

**The push after `rein gc`.** Unless you pass `--no-push-after-gc`, every
`rein gc` run from the command line (not through MCP or REST, and not a dry
run) is followed by a push of at most 500 items, and the output of that `rein
gc` gains the push's result word: a line `Hub push: <result>` in its text, and
the field `hub_push` in the JSON form of its result (absent when no push ran).
A push that fails there does not change anything else `rein gc` reports, nor
its exit code, and whatever was not sent stays pending. It logs one warning,
`hub push after gc did not complete`, with the result word (see "Warnings in
the log" for the others).

### The token and loopback hosts

The hub identifies the device by the bearer token in `REIN_HUB_TOKEN`. Store
it with `rein keys set REIN_HUB_TOKEN` (or set it in the process environment,
which wins). Once it is set, `rein keys list`, `rein providers status`, the
dashboard and `GET /api/providers` show it masked; the GUI cannot reveal it
(the reveal route refuses it). While it is not set it is not listed anywhere —
`rein hub status` and `rein doctor` say when an enabled hub is missing its
token. `rein hub push --dry-run` checks the setup without sending anything. A
token that cannot be sent as an HTTP header value counts as refused
(`unauthorized`). A push looks the token up once, when it starts. The token and
the hub URL never appear in a log line; status and doctor name the hub by its
host at most.

The client never follows a redirect. The token is never sent through a proxy
when the hub is on this machine: `localhost`, an address in `127.0.0.0/8`,
`::1`, or an IPv4-mapped form such as `::ffff:127.0.0.1` (one trailing dot is
ignored). The test is made on the host as the URL parser gives it, so other
spellings of those addresses (`127.1`, `0x7f.0.0.1`, `2130706433`) count as
the address they are; `foo.localhost` and `localhost.evil.example` are other
machines' names, and an internationalized look-alike of `localhost` is an
`xn--` name and not loopback. An address literal reaches no resolver, and a
hub given as `localhost` (with or without the trailing dot) is always
connected to at `127.0.0.1` or `::1`, whatever the system's name resolution
says. The same test decides where plain `http://` is accepted without
`--allow-http`; `0.0.0.0` is not a loopback address.

### What is uploaded

A memory is eligible for upload when it is live (its row exists, it is not
superseded and not deprecated) and at least one of these holds: it is
long-term; the device has a record of it at the hub (the hub holds it, may
hold it, or held it until the device withdrew it); it replaces other memories
(its successor role was recorded when it superseded, merged or outlived them).
That role is recorded whenever the memory it replaces, or the deleted memory it
outlives, would itself be eligible apart from being live: it is long-term, or
the device has a record of it at the hub (also when that record says
"withdrawn"), or it replaces other memories in turn. So a memory that was at
the hub once, was taken out because it stopped being live, and is live again
goes back, whatever its layer: a memory whose successor you deleted, pruned or
forgot, or a deprecated memory made active again. This rests on the device's
record of that memory, which `rein hub enable --reset` drops.

An eligible memory is sent when the hub does not hold exactly its current
content (a memory that was withdrawn is always sent, whatever its text), or
when it replaces a memory the hub holds or may hold. For each memory sent: the
memory text, topic, summary, keywords, importance, layer, source, and
created/updated times; and for each contributor its agent label, its project
identifier (derived from a git remote or a directory name), and its first-seen
and last-seen times. The text is the full text: for a memory whose row was cut
down to its summary by the cold strip, the text kept in the cold archive is
sent and compared. Short-term memories that replace nothing and of which the
device has no record at the hub, vectors and the internal `agent:` keywords
are not uploaded (the contributors carry what those keywords say, and the
keywords are left out of the comparison too).

When you delete a memory the hub holds or may hold, the next push withdraws it
there, with one exception: a deleted memory that a live memory replaces (the
sources of a consolidation, or a memory you deleted whose predecessor became
live again) sends nothing of its own and is removed at the hub by the upload
of that live memory, for which it waits (see "A replaced memory and its
successor"). When you forget a memory, the next push tells the hub to forget
it; a forget never waits.

### How a push works

One push runs at a time per database: it holds a lock file next to the
database (`<database>.hub_push.lock`; an in-memory database takes none), and a
second push ends as `busy`. Before anything else it checks, in this order, the
switch (`disabled`), that this is the database file hub sync was enabled for
(`wrong_database`), the hub URL (`config`) and the token (`unauthorized`), and
then takes the lock (`busy`, `lock_error`). A setting in the database that is
not text (a damaged value) reads as missing: the push then ends with the
result for the missing setting, and the next `rein hub enable` writes it
again.

The queue (the table `hub_outbox`) lists memory ids to look at, nothing more.
Database triggers put an id there whenever a memory is stored, changed in a
way that matters or deleted, or gains a contributor, while hub sync is on;
they decide nothing. Every decision is made by the push, from the memory as it
is at that moment and from the device's record of the hub (`hub_sent`, see
"May hold"). A push walks the queue once in the order of the entries' sequence
numbers (`seq`, then id), page by page, up to the highest number there was
when it started: an entry that is marked again, or moved to the tail, while
the push runs is left for the next push (with one exception, the entry of a
memory the hub reported as not removed in this push, see the end of the next
paragraph). For each entry it either settles it
without sending anything (nothing to say), leaves it waiting (`deferred`), or
builds an item: an upload (`upsert`), a `withdraw` or a `forget`. Items are
collected into requests; a request ends at 512 KiB and at 500 items, and an
item that is larger than that by itself is sent alone, in a request of its
own that is as large as the item. After a request got no answer in time, a
push holds its requests to less (see "When a request gets no answer in time"
under "Push results").
`--limit` bounds the number of items handed to requests; entries that need no
item do not count.

No database transaction is open while a request is in flight. An item's
revision is drawn in a short transaction of its own, the request is sent, and
each answered item is then settled in a transaction of its own. The entries
of a page (200 entries) that need no item are settled together, in one
transaction for the page, before the next page is read. Settling removes the
queue entry only if it still has the sequence number the push read, so a
memory that changed while its request was in flight keeps its entry and is
looked at again; every real change gives the entry a new number. When the
push has settled at least one entry and was not stopped, it looks once more
at the entries it left waiting, and at those only (see "A replaced memory and
its successor"). Last, it sends an item of its own for every memory the hub
reported as not removed in this push (see "When the hub keeps the old
memory" there).

### "May hold": the device's record of the hub

For each id the device records what the hub holds from it, in one of four
states: nothing recorded (unknown); held, with the hash of the content the hub
acknowledged; *may hold* (stored as `?`); and a tombstone (stored as an empty
hash): the hub took the id out through a withdrawal or through a successor's
upload. A tombstone is kept while the memory row still exists, or while the
id's queue entry is marked as forgotten, so that a later forget is still sent
and so that the memory is sent again when it is live again; otherwise it is
dropped.

A request can reach the hub without the device ever seeing the answer (a
timeout, a broken answer, the process being killed). So before a memory is put
on the wire the device records that the hub may hold it. Until that record is
replaced, a forget, a delete or a replacement of that memory is still sent to
the hub, and an unchanged memory is simply sent again: every rule reads "may
hold" as held with a content that equals nothing.

- *When it is written.* In the same short transaction that draws the item's
  revision, before anything is sent: for the id of an upload (also over a hash
  recorded earlier), for every held id that upload names as replaced (the hub
  may drop it), and for the id of a withdrawal whose memory row still exists
  locally (superseded or deprecated; it can become live again and is then sent
  again). The draw also remembers what each record said before.
- *What leaves the record behind when it was sent and not acknowledged
  (unanswered, rejected or answered with `stale`):* exactly those items. The
  mark of an item that was in a request is not taken back.
- *A replaced memory can therefore be "may hold" without anything having
  been sent for it:* the upload of its successor named it and was rejected or
  went unanswered. It keeps waiting for the successor, whose next upload
  names it again. Once that upload is accepted the device sends a withdrawal
  for the replaced memory itself as well, because only an item for that
  memory can outrank the upload that went astray. If the successor stops
  being live first, the withdrawal is sent right away (or, when the replaced
  memory is live again itself, its own upload).
- *Two more ways into "may hold":* the hub reports that it stored a successor
  without removing the memory it replaces (see "A replaced memory and its
  successor"), and a repaired revision counter (see "Revisions").
- *What does not:* the withdrawal of a memory that is gone locally, and a
  forget. They change nothing in the device's record until they are
  acknowledged, and are simply sent again.
- *How a memory leaves "may hold"*, four ways: (1) a later item for that same
  memory is acknowledged (an upload, a withdrawal or a forget, each with a
  higher revision); (2) the upload of the memory that replaces it is
  acknowledged, unless the memory was already "may hold" before that upload
  was built or the hub reports that it did not remove it (then it stays until
  an item of its own is acknowledged); (3) the item it was recorded for was
  never sent after all, in which case the record is put back to what it was
  (with one exception after a repair of the revision counter, see
  "Revisions"); (4) `rein hub enable --reset`.

So whenever a request that was sent may arrive late or twice, the hub has
been or will be sent an item with a higher revision for the same id, except
for an id that left "may hold" through (2). ("Higher" is by this device's
counter: after a repair of the counter it holds only once the hub's `stale`
answers have raised the counter again.) A dry run writes none of this.

### Before a request leaves

Nothing you forgot or deleted is uploaded if it can still be stopped.

An item is built only for the request that is being filled, never while an
earlier request is still in flight: when an item does not fit into the request
being filled, what its draw recorded is put back, the item is discarded, that
request is sent, and the entry is looked at again afterwards if its sequence
number is unchanged.

Immediately before each request is sent (also before each request of an
item-by-item resend), every item in it is checked against the database once
more, in one short transaction: an item whose queue entry no longer has the
sequence number that was read, or, for an upload, whose memory is no longer
live, is taken out of the request and handled by a later push with the
memory's state as it is then. An edit, a delete and a forget each give the
entry a new number; the liveness check covers a delete made after `rein hub
disable`, when nothing is marked any more. So an edit goes out with the new
text, and a forget is sent if the device has a record that the hub holds, may
hold or once held the memory (a tombstone counts).

A withdrawal that passed this check — its entry is still the one that was read
— is checked once more, with two exceptions (its entry is marked as forgotten,
or it is the withdrawal of a memory the hub reported as not removed in this
push): when, at that moment, a live memory with a queue entry names the
withdrawn one as replaced, the withdrawal is taken out too, and the old memory
waits for that successor's upload instead (see "A replaced memory and its
successor"). The set of named memories is worked out again for this, once for
each request that still holds such a withdrawal, and not at all for other
requests. A forget is never taken out for that reason.

What the draw recorded for an item that never left is taken back: for an item
taken out by this check, discarded because it did not fit, or still queued
when the push stopped or failed locally (best effort in the last case). Only
where the record still says "may hold", not for an id that an item which does
go out touches too, and with the exception after a repair of the counter (see
"Revisions"). An item that went out once in a request the hub refused as a
whole keeps its mark, also when it is then taken out before its single
resend.

The same transaction forces the record to disk, so that a power failure right
after the hub applied a request cannot make the device forget that the hub
may hold something. The store normally runs in WAL mode with
`synchronous=NORMAL`, where a committed write can be lost on power failure;
this one transaction runs under `synchronous=FULL`, always writes (it draws a
revision it does not use), and its commit syncs the log, which holds the
marks committed before it. The setting is put back afterwards, also on error.
This costs one disk sync per request, not per item. It is as strong as the
operating system's `fsync`; on macOS that does not include the drive's own
write cache (`PRAGMA fullfsync` is not set). An in-memory database has nothing
to sync.

What remains is the time from the end of that check until the request has been
sent: the request is put together and the connection to the hub is made after
the check, and a forget, delete or edit committed in that time, not only one
made while the request is already on the wire, does not stop that request. The
hub then receives the upload, and the forget or withdrawal with the next push.
One more case: after `rein hub disable`, a push that is still running notices
deletions but not edits, so it can still send a memory with the text it had
just before such an edit.

### A replaced memory and its successor

A memory that was replaced is removed at the hub by the upload of its
successor, which names it: the old text goes and the new one arrives in one
step. Until then the replaced memory waits. The rule, all of it: an id that is
not live, that the hub holds or may hold, and whose own queue entry is not
marked as forgotten stays deferred, in every push, for as long as a queue
entry other than its own names it and that entry's own memory is live. So it
waits for as long as its successor is live and still has something to upload,
whatever happens to that upload in the meantime: rejected, unanswered,
answered with `stale`, taken out of its request by the check before sending,
not resolvable locally while its list could still be read, or not reached
before the push stopped or hit its item limit. A deleted memory that a live
memory names is no exception: "deleted and held means withdrawn by the next
push" does not hold for it. The rule has one exception: a memory the hub has
just reported as not removed by its successor's upload does not wait (see
"When the hub keeps the old memory" below).

The reason is that the alternative is worse. Withdrawing the old memory while
the new one has not been accepted would leave the hub with neither; an older
statement of the same fact is better than none. The consequence: when the hub
keeps refusing a successor (for example because it is too large), the hub
keeps the older version until the successor is accepted or stops being live.
`rein hub push` and `rein hub push --dry-run` report such memories as
`deferred`; `rein hub status` counts them among the pending items. The two
reports give the same `deferred` only when no successor that something waits
for is settled in that push: a real push looks at the waiting memories once
more after it has settled something and reports only those still waiting,
while a dry run settles nothing and reports all of them.

**When the wait ends.** As soon as no live memory with a queue entry names the
old one. That happens in two ways. The successor's entry is settled: normally
its upload is accepted, and the old memory is gone from the hub in the same
step (or the entry turned out to need no upload). Or the successor stops being
live: a memory that is not live is never uploaded, so nothing waits for it. If
you deleted or forgot the successor, what happens to a memory it had replaced
depends on what is left of that memory. When its row still exists and the
successor was the live end of its chain, the memory is live again: it stays at
the hub in its own right, or is uploaded again when the hub no longer holds
it. The sources of a consolidation are gone, so nothing comes back, and those
the hub holds are withdrawn. And when the deleted memory was in the middle of
a chain, the memories before it are attached to the one after it and stay
replaced. If the successor was deprecated or replaced in turn, the old memory
is withdrawn by an item of its own, unless a newer live successor names it.
In a chain of replacements A, B, C the older memories wait for the live one at
the end only: B's entry may still name A, but B is not live and keeps nothing
waiting.

A memory you forgot never waits: its forget is sent at once, and a successor's
upload does not name it. The same holds for a queue entry that is marked as
forgotten while its memory still exists and is not live (`rein forget` never
leaves that behind; it deletes the memory in the same step): when the hub
holds or may hold it, the hub is sent a withdrawal for it, not a forget, and
that withdrawal is neither made to wait nor taken out of its request because
a live memory names the old one. Settling it leaves a tombstone and removes
the entry with its mark.

**What is worked out when.** Which memories are named by a live successor is
worked out at most once while a push walks the queue (the first time it
matters), once more when the push looks at the waiting ones again, once for a
dry run, and in the check before a request as described above. It is one read
of the queue entries whose memory is live and whose list is not empty (an
entry's own id never counts). What
another rein process changes after that is handled as follows. A memory that
stops being named (its successor was deprecated, deleted or replaced while the
push is running) may still be left waiting by that push; it is picked up when
the push looks at the waiting ones again (which it does only when it settled
something), or by the next push. A memory that comes to be named after the
push worked this out (it was replaced meanwhile) may already have a withdrawal
prepared for it: the check before the request takes such a withdrawal out,
unless its request has already left. A dry run sends nothing and has no such
check; it can count a withdrawal that a real push would not send.

**A damaged list.** A successor's list of replaced memories is read in one
way everywhere, item by item: the text items of the list are the ids, and
anything else in it is ignored, so a list that also holds things that are not
memory ids is read for the ids it holds (`["a", 7]` reads as `["a"]`, and a
note added to it keeps `a`), and the upload goes on as usual. A
value that cannot be read as a list (it is not text, not valid text, not a
list, or a list the reader refuses as a whole, such as one holding a number
out of range, a broken escape or nesting past the reader's limit; the ids in
such a list are not read either) is read as an empty list, everywhere: it is
not an error and is not counted in `errors`, the push (not a dry run) writes
an empty list in its place without moving the entry and logs one warning (it
writes only if the value is still unreadable and the entry is still the one it
read; a note written meanwhile has replaced the value by a valid list itself),
and the successor is handled like any memory that replaces nothing. A long-term
successor is uploaded; a short-term one of which the device has no record at
the hub is not, and its entry is settled. The old memory does not wait for it
and is withdrawn by an item of its own. A reconciliation that has to add an id
to such a list, or to one that held things that are not ids, writes a clean
list and logs the same warning. No value stored as a list can make a page of
the queue, a note or this reading fail, and the database's own JSON functions
are never applied to the list.

**A damaged queue entry.** The other columns of a queue entry are read
tolerantly too, so one damaged row does not make its page unreadable. An
entry whose sequence number or forgotten mark is of the wrong type (text or a
BLOB where a whole number belongs, a fraction), or whose sequence number is
above half the range of a whole number (no queue gets there; the next number
after the largest one is no whole number any more, and every entry marked
after it would be unreadable), is not looked at: the push moves it to the tail
with a new sequence number, counts it in `errors` once and ends as `partial`,
and goes on with the entries around it. The move repairs both values, and the
entry is handled like any other from then on: in the same push when the push
moved it before it started its walk (a value that is text or a BLOB sorts
above every number, so no page reaches it and the push looks for such entries
first), in the next push otherwise. A forgotten mark that cannot be read is
written again from what the database still says: not forgotten while the
memory has a row, forgotten once it has none. For a memory that is gone the
mark only chooses between a withdraw and a forget at the hub, and the forget
removes at least what the withdraw would. An entry whose memory id is not text
identifies nothing; the push deletes it and counts it in `errors`. The push
moves or deletes such a row only while it is still the row it read. A dry run counts such entries in
`errors` and changes nothing. What this does not cover is a value that cannot
be read outside the queue's own columns: an entry whose memory, record at the
hub or contributors cannot be read is skipped as described under "What still
both keeps the old memory waiting" below, and a failure while an answered item
is settled still ends the push with a local error.

**An entry that cannot be settled.** The entries of a page that need no item
are settled in one transaction. If that transaction fails, the push settles
the entries of that page one at a time; one that still fails is moved to the
tail and counted in `errors`, and the rest are settled. So one entry that
cannot be settled does not keep its page, and every page behind it, in the
queue. A database that another connection keeps locked is not such a case:
the push ends with a local error, as it does for any other write that cannot
get the lock.

What still both keeps the old memory waiting and is counted in `errors` is a
successor whose entry is intact and that cannot be resolved locally: its
memory, the device's record of it or its contributors cannot be read from the
database (a damaged row), or drawing its revision fails. It is moved to the
tail and skipped by every push, the push ends as `partial`, and the old memory
waits until the row can be read or the successor stops being live.

**When the hub keeps the old memory.** A hub can accept the successor and
still keep the old memory: it removes a replaced memory only when the
successor's `rev` is above the last one it applied for that memory (see "What
the hub must do"), which can fail after the device's revision counter was
repaired. The hub then says so in its answer (`not_removed`). The device does
not treat the old memory as removed: it records it as "may hold", gives it a
queue entry with a new number, and sends an item for that memory itself
before the same push ends: a withdrawal, or a forget if you forgot the memory
meanwhile, or its own upload if it is live again. This is the one case in
which a memory the hub holds or may hold does not wait for a live successor
that names it: the item goes out also when the successor's entry is still in
the queue and still names the old memory (the successor was changed while its
upload was under way, or a second live memory names the old one too), and the
check before the request does not take it out for that reason. The hub holds
the successor at that moment, so the withdrawal cannot leave it with neither
version. If the hub answers the withdrawal with `stale`, the counter is raised
to the hub's value, the entry moves to the tail, and the withdrawal of the
next push is accepted; until then the hub holds both versions. Without this,
a push that reconciles first would name the old memory on the successor
again, leave it waiting again and get the same answer, without the hub ever
being asked about the old memory itself. A push that has stopped, or has
reached `--limit` (or the 500 items after `rein gc`), sends no such item: the
memory stays "may hold" and in the queue, and a later push sends it — at once
when no live entry names it any more, otherwise after the successor's next
upload, with the same handling if the hub again reports it as not removed.
Ids the hub lists there that the upload did not name are ignored, and the
list is never logged. Every other replaced memory becomes a tombstone or
loses its record.

### Forgetting

`rein forget` (and `rein_forget`, `DELETE /api/memories/{id}`) records the
forget and deletes the memory in one database transaction, so a push running
at the same moment sees both or neither. The record is a mark on the id's
queue entry, written by one statement; a delete that fails takes it back.

Once hub sync has been enabled on the database (now or earlier: the switch
does not matter; see "Damaged or missing hub state" for how that is read), a
forget whose record cannot be written fails as a whole: nothing is deleted,
and you can run it again. (Deleting the memory without the record would tell
the hub only to withdraw it.) That happens when the queue table or the table
of the device's record of the hub cannot be read or written. The error text
is ``config error: nothing was forgotten: the forget could not be recorded in
the hub outbox, and a memory deleted without that record would only be
withdrawn at the hub, not forgotten there. The memory was kept. Hub sync was
enabled on this database; `rein doctor` checks its tables``. It names no
memory. REST answers `409` with it, and `rein_forget` returns it as the tool's
error. On a database that never enabled hub sync there is no record to write,
and the record cannot fail a forget; only a failure to read whether hub sync
was ever enabled (a database error on the one statement that reads the two
settings) still fails it. A table
that is missing altogether is a different matter and fails more than forgets;
it is recreated when rein next opens the database (see "Damaged or missing hub
state").

If an item for that memory has already passed the check before its request at
that moment (its upload, or the withdrawal of a memory that was no longer
live), the hub receives that item first and the forget with the next push (a
removal that is settled meanwhile keeps a tombstone because the entry is
marked). Whenever the device has a record that the hub holds, may hold or once
held the memory, the forget is sent, and it is sent again by every push until
the hub acknowledges it. Forgetting an id whose memory is already gone still
reports "not found", and the hub is still told to forget it under the same
condition.

### Revisions

Every item carries a `rev`: the larger of the last one plus one and the
current time in milliseconds. It never goes down and never restarts, and it is
stored with at most 18 digits, so drawing one cannot fail for its length.

**A counter that cannot be read.** A stored counter that is not a plain
decimal number of at most 18 digits (empty, damaged by hand or by a faulty
disk) repairs itself: the next item takes the current time as its `rev`, the
counter continues from there, and a warning `hub rev counter could not be read
and was set from the clock` is logged. The device then no longer knows how
high the counter had been, so the new values can be below ones the hub has
already applied. Nothing on the device can tell; only the hub's `stale`
answers can, and the hub only answers what it is sent. So the repair also
records every memory the hub holds as "may hold" and puts all of them in the
queue, in the same transaction and with a fixed number of statements however
many there are (tombstones and ids that were "may hold" already are left
alone). Each is then looked at again like anything else in the queue: a live
memory is uploaded; a memory you forgot is forgotten at the hub; a memory that
is no longer live and that no live memory names as replaced is withdrawn; and
one that a live memory names as replaced sends nothing of its own and waits
for that memory's upload, which names it. Wherever the hub is ahead it answers
`stale` with its own `rev`, which raises the counter as described below (an
upload the hub stores although it is behind for a memory the upload replaces
is covered by `not_removed`).

The push in which the repair happens sends nothing of their own for these
memories: they are now behind the point up to which it walks, and an item it
had prepared for one of them is taken out at the check before its request.
(One exception: when an upload of that same push names one of them as
replaced and the hub reports it as not removed, that memory gets its item
before the push ends, see "When the hub keeps the old memory".) The
following pushes do, and an item answered `stale` goes out again in the push
after. A memory that this push had already recorded as "may hold" for an item
of its own is not among them: that item still goes out, and if it is taken out
of its request after all, the record is not put back to what it was (from the
repair until that push ends no real hash is put back; a tombstone or a missing
record is put back as always), the memory stays "may hold", is put in the
queue and is looked at again by a later push.

If the repair cannot queue the memories, it still repairs the counter and logs
another warning, `hub rev counter was repaired, but what the hub holds could
not be marked for another upload`, which is written before the first one.
Nothing retries that marking: `rein hub enable --hub <url> --reset` then
uploads everything again (at the price described for `--reset`: removals
still waiting are dropped). Both lines are written while the repair is being
made. The repair of a draw for an upload, for the withdrawal of a memory whose
row still exists, and of the draw in the check before a request is part of a
larger database write: in the rare case that this write then fails, the repair
is undone with it although the lines are in the log, and the next item repairs
the counter again and logs them again. (The first line can also appear alone,
when the repair's own write fails to complete.) The repair of a draw for a
forget, or for the withdrawal of a memory that is gone, stands on its own.

**A `stale` answer.** Its `rev` is the one the hub already has for the id. The
counter is raised to it, and the item goes out again with a higher `rev` in a
later push. A hub is believed only so far: one answer raises the counter by at
most 2^40 above the larger of the counter and the clock, and never past a
fixed limit below the 18-digit ceiling. A counter that cannot
be read is left alone by this and repaired by the next draw.

**After restoring a backup.** The restored copy keeps drawing above what was
used after the backup was taken, but only as long as the counter had been
following the clock. It does not hold when the original's counter was ahead of
the clock: after a `stale` answer raised it, after the clock stepped
backwards, or after more than one item per millisecond was sent. The restored
copy can then send an item with a `rev` the hub has already applied. The hub
answers such an item with `stale`, which raises the counter, and the next push
sends the item again with a higher `rev`: that answer is what heals the rest.
The restored record of what the hub holds, however, is as old as the backup.
Run `rein hub enable --hub <url> --reset` after restoring a backup, so that
everything is uploaded again; without it a memory the hub dropped since the
backup is not sent again. Even then, the device can only withdraw or forget at
the hub what it has a record of sending: a memory first uploaded after the
backup, and not uploaded again by the reset, stays at the hub when you later
delete or forget it on the restored database. Remove such memories on the hub
itself. For the same reason `--reset` against the hub you were already using
leaves at that hub whatever the device no longer uploads (memories deleted
since, and short-term successors).

### Push results

`rein hub push` exits with 0 for `ok`, `busy` (another push is running) and
`dry_run`. Every other result exits with 1:

| Result | Meaning |
|---|---|
| `ok` | The push ran to its end, and either the hub accepted at least one item or there was nothing to send. Items may still be pending: see the counts. |
| `not_accepted` | The push ran to its end and sent at least one item, and the hub accepted none of them: every item was `stale`, `rejected` or unanswered, in answers that held as many results as the requests held items (an answer with fewer ends the push as `unreachable`). Everything stays pending. A push that sent nothing (nothing pending, or every item taken out by the check before sending) is never `not_accepted`. |
| `partial` | It ran to its end, but some entries could not be read, resolved or settled locally and were skipped (`errors`; an entry without a usable memory id is deleted). What happens to the memories such an entry replaces is described under "A replaced memory and its successor". (If nothing that was sent was accepted either, the result is `not_accepted`; what stopped a push outranks both.) |
| `unauthorized` | The token is missing, cannot be sent as a header, or the hub answered 401. The push stopped. |
| `forbidden` | The request was refused with 403. This is not about the token: a hub answers a token it does not know with 401. Either the host name in the hub URL is not one the hub accepts (on the hub, list it in `[server].allowed_hosts`; `rein doctor` there notes an empty list), or a proxy in front of the hub refused the request. The push stopped. |
| `unreachable` | No connection, a request that got no answer in time, the hub answered 408, 429 or 5xx, or it answered 200 with fewer results than the request held items (it stopped at a busy database, or an item failed inside it; what it did answer is recorded). The push stopped. |
| `protocol` | The URL does not behave like a hub's push endpoint: a redirect, 404 or 405; a success answer that is not a push answer; or a request and its first item alone refused with the same status. The push stopped. |
| `config` | The recorded hub URL is missing or not usable. |
| `wrong_database` | This is not the database file hub sync was enabled for. |
| `lock_error` | The push lock next to the database could not be taken. |
| `disabled` | Hub sync is off. |

`rein hub status` and `rein doctor` can also show `error` as the last result: a
push that failed on the local database (what it had settled before stays
settled). `rein hub push` then prints no report. It exits with 1 and reports
``hub push failed with a local <kind> error before it could finish; what it
had settled stays settled, and the rest is still pending. `rein doctor` checks
the hub tables``, where `<kind>` is a word such as `database`, `io` or
`config` (for an error SQLite reported, also its result code by name, as in
`database (DatabaseBusy)`). The text of the error itself, which can contain
the database path, is logged at debug level only. The last result and its time are recorded by every push that got as
far as the URL check, except `busy`, `lock_error` and a dry run. `rein doctor`
warns on every last result other than `ok`, and the push after `rein gc` logs
its warning for every result other than `ok`; both include `not_accepted`.

The counts in the report: `upserted`, `withdrawn`, `forgotten` and `unchanged`
are what the hub accepted. The others stay pending and are retried by later
pushes, behind everything else that is waiting: `rejected` (the hub refused the
item, or refused a request that held only it), `stale` (the hub says it already
has a newer revision of the item; the device raises its revision counter to the
one the hub reports and sends the item again), `unanswered` (the item was sent
and the answer did not cover it), `errors` (skipped locally; this also counts
a queue entry without a usable memory id, which is deleted) and `deferred`
(a replaced memory waiting for its successor's upload). An item that was
taken out of its request by the check before sending is in none of the
counts; it is still pending. `remaining` is the number of queue entries left.
In a dry run the first three count what would be sent.

**When the hub cannot apply an item.** An item that fails inside the hub
(damage on the hub's side: a row it cannot read or write) gets no result,
and the items after it in the request are still applied and answered. The
device records what was answered, moves the unanswered item to the tail and
ends the push `unreachable`, because the answer was short of an item. The
item is then at the tail of the queue: the next push sends it again after
what was queued before it, and stops at the request that holds it, so items
queued after it wait for the push that follows. So while the damage lasts,
every push ends `unreachable` although the other items arrive, a push or two
later for some, and the pending count stays at the items the hub cannot
apply. Because none of these pushes runs to its end, requests that were
held to a smaller size (next paragraph) do not grow back while this lasts.
The device cannot tell this from a
busy hub; the hub's log can: it has the warning `pushed items could not be
applied and were left unanswered` with a count, once per request. Run `rein
doctor` and `rein hub server verify` on the hub.

**When a request gets no answer in time.** A device gives one request 30
seconds, from its start to the end of the answer; sending the body is part of
that. (Making the connection has 5 seconds of its own; a connection that
cannot be made is `unreachable` and changes nothing of what follows.) When a
request with several items runs out of that time, the push stops, and the
next push holds its requests to half the items and half the bytes of the one
that got no answer. That is repeated down to one item per request. The limit
is kept in the database (`hub_state`, `request_limit`), so it holds across
pushes and processes, and it doubles again after every push that ran to its
end with every request answered and sent at least one item, until it is the
full size. A push that stopped for any reason does not double it, nor does
one that had nothing to send. So after a hub that hung for several pushes,
the first push that gets through sends the backlog in small requests, and
the size is back only some pushes later. A 503, a 429, a 408 or 500 from
the hub, a refusal, a refused connection or an answer that covered only a
part of a request does not change it. `rein hub enable --moved` and `--reset`
remove the limit and the note of the next paragraph: the way to the hub is
another one.

When a request that holds a single item gets no answer in time, that item
cannot be sent in a smaller request. It moves to the tail of the queue
(counted as `unanswered`), the push stops and ends `unreachable`. The next
push goes through the queue in order again: what was queued before the item
was moved, then the item; what is queued after it stands behind it and
waits for the push that follows when the item stops this one again. `rein hub
status` shows a `slow item:` line with the time (`slow_item_at` in the
JSON), and `rein doctor` a warning, until a push went through the whole
queue. The same is recorded when the only pending item gets no answer once
(a hub that hung, say): it was a request of a single item, and the note
stays until the next push that goes through the whole queue. The cause is either a connection too slow for an item of its size (an
item with 256 KiB of content needs about 70 kbit/s of uplink to arrive in 30
seconds) or a hub that takes too long to answer; rein does not delete the
item and does not skip it. `rein hub status` also shows a `requests:` line
while requests are held to less than the full size.

What this costs while the cause lasts: every push sends what stands before
that item in the queue, then spends its 30 seconds on it and ends `unreachable`, so
`rein hub status` shows `unreachable` as the last result although the other
items arrived (the pending count says how many are left: one, when that item
is all that is waiting). Because such a push did not run to its end, the
size of the requests does not grow back either: the other items keep going
out one per request, which is slower and loses nothing. What you can do:
push from a faster connection; run `rein doctor` on the hub if the
connection is not the cause; or change the memory. An edit that shortens it
makes a smaller item, and deleting or forgetting it replaces the upload with
a removal, which is a few hundred bytes.

**How each item's answer is handled.**

| Answer for an item | What the device does |
|---|---|
| `stored` or `unchanged` (upload), `removed` (withdrawal, forget), echoing the `rev` that was sent or none | The item is settled: the record of the hub is updated and the queue entry removed if it is unchanged. |
| `rejected` | The entry moves to the tail and is counted. Its "may hold" mark stays. It is sent again with every later push, and rejected again, until the memory changes or is forgotten: nothing marks an item as refused for good. |
| `stale` | Not success. The counter is raised to the hub's `rev` (within the bound under "Revisions"), the entry moves to the tail and is sent again with a higher `rev`. |
| Left out of the results, a status the item's kind cannot have, contradicting statuses for one id, or an answer for another `rev` | Unanswered: the entry moves to the tail, is counted, and the record of the hub keeps what it said. Results for ids that were not in the request are ignored. |

**How the status of a whole request is handled.**

| HTTP status | What the device does |
|---|---|
| 2xx with an answer of this protocol | Each item as in the table above. |
| 2xx that is not an answer of this protocol | The push stops as `protocol`. |
| 401 | The push stops as `unauthorized`. |
| 403 | The push stops as `forbidden`. |
| A transport failure, 408, 429, 5xx | The push stops as `unreachable`. Nothing is tried again by itself: what is pending goes with the next push, which is the next `rein hub push` or the push after the next `rein gc` on the command line. |
| No answer within 30 seconds of the start of the request | The push stops as `unreachable`, and the next push sends smaller requests; see below. |
| 3xx (never followed), 404, 405 | The URL is no push endpoint: the push stops as `protocol`. Nothing is resent or counted as rejected. |
| Any other status, request with several items | Its items are resent one per request. If the first of those gets the same status, the push stops as `protocol` and that one item moves to the tail (counted as unanswered); otherwise each item is handled by its own answer. |
| Any other status, request with one item | That item is counted as `rejected` and moves to the tail. |

### Warnings in the log

None of these lines contains the URL, the token, a memory id, an agent label,
memory text, or anything the hub sent.

- `hub push after gc did not complete`, with the result word: the push after
  `rein gc` did not end `ok`.
- `hub push stopped`, with the result word (and the HTTP status for a
  redirect, 404, 405 or a repeated refusal): the hub or the network stopped
  the push.
- `hub refused a push request; sending its items one by one`, with the status
  and the number of items.
- `hub push skipped an entry it could not resolve`, `hub push skipped an entry
  it could not settle`, `hub push moved an outbox entry it could not read to
  the tail` and `hub push deleted an outbox entry without a usable memory
  id`: one line for each entry counted in `errors` (see "A damaged queue
  entry").
- `hub outbox entry held an unreadable supersedes list; read as empty and
  reset`: a damaged list of replaced memories was written over, by a push or
  by a reconciliation (see "A damaged list").
- `hub outbox reconciliation failed; the push goes on without it` (see "The
  daily reconciliation").
- `hub push lock could not be taken`, with the kind of the error.
- ``a missing hub table was recreated empty; see `rein doctor` and the Hub Sync
  section of the manual``: written once by the open that recreated it (see
  "Damaged or missing hub state").
- `a missing hub trigger was recreated; what changed while it was missing was
  not marked for the hub`: written once by the open that recreated it.
- `hub rev counter was repaired, but what the hub holds could not be marked
  for another upload` (only when that marking failed), followed by `hub rev
  counter could not be read and was set from the clock` (see "Revisions").
- `hub push could not put the synchronous setting back after a commit` or `…
  after a failed write`: the database connection of that push then stays in
  its slower, fully synced mode. The first says that the write before a
  request was committed all the same, the second that this write failed.

Logged only at debug level: a supersede or resurrection note that could not
be written (see "Known limits"), the database error behind a forget that
could not be recorded, and the error behind a push or another `rein hub`
command that failed locally.

### What the hub must do

The device cannot enforce this; it is a requirement on the hub, and the
guarantees above hold only with a hub that meets it. A request can arrive late
or twice. The hub must therefore ignore every item whose `rev` is not above
the last `rev` it applied for that device and memory id (and answer it
`stale` with the `rev` it has), and it must keep that last `rev` per device
and memory id after it has removed the memory. And when an upload names
memories it replaces, the hub must remove such a memory only if the upload's
`rev` is above the last `rev` it applied for that memory, and then record the
upload's `rev` as the last one applied for it. When it stores an upload
without removing a memory the upload names, for that reason, it must list that
memory in the item's result (`not_removed`): the device takes every named
memory that is not listed there for removed and never mentions it again.
Otherwise a delayed upload of a successor can remove a memory that was
uploaded again in the meantime, or the hub keeps a replaced memory next to its
successor for good.

### What enable marks

Every `rein hub enable` reconciles, that is, it makes sure the queue holds:
every live long-term memory; every memory the hub holds, may hold or was told
to withdraw (this is what finds deletions, replacements and edits made while
hub sync was disabled); and, for every long-term memory that was replaced, the
live memory at the end of its chain of replacements, with the replaced memory
in its list where that matters (see "What it costs" below), so a short-term
successor of a long-term memory is uploaded even when the replacement happened
before hub sync was ever enabled. One thing
cannot be recovered: when memories were merged into a new one by consolidation
before hub sync was ever enabled, the sources are gone and nothing records
which memory replaced them, so a short-term result of such a consolidation is
not uploaded until it becomes long-term.

A reconciliation never reorders what is waiting. An id that already has a
queue entry keeps it exactly as it is: its place, its forgotten mark and its
list. So a forget or a withdrawal that was waiting is not put behind
thousands of older memories, and items the hub keeps rejecting, which were
moved to the tail, stay there. An id without an entry gets one at the tail.
The only change to an existing entry is a replaced memory added to the list of
the live end of its chain, and that entry keeps its place too. (That is safe
because the reconciliation runs under the push lock: no push is in flight that
could settle the entry as it was before.) The device's record of what the hub
holds is not touched. One more thing can change in a list that is added to:
it is written anew from the ids that could be read in it, so a list that
could not be read, or that held things that are not ids, loses those, with a
warning (see "A damaged list").

### The daily reconciliation

The same marking runs by itself, as a safety net: a real push (`rein hub
push`, or the push after `rein gc`; not `--dry-run`) whose last reconciliation
is more than 24 hours back, or that finds none recorded, starts with exactly
what `rein hub enable` does there, and records the time. It does so once it
holds the push lock and before it reads how far the queue goes, so the same
push walks what was added; a push that ends before that (`disabled`,
`wrong_database`, `config`, a missing token, `busy`, `lock_error`) does not
reconcile. `rein hub enable` records the time too, so the first push after it
does not repeat the marking. The interval is fixed (not configuration).
Nothing is reset and the device's record of what the hub holds is not changed.
What `rein hub enable` would find is then found without running it again: by
the first push that runs more than a day after the last reconciliation, while
hub sync is enabled. What an enable would not find is not found this way
either (see "Known limits").

**What it costs.** The reconciliation sends nothing by itself. The marking is
one short database transaction with a fixed number of statements, however
many memories there are: one that reads the number for the tail of the queue,
one that adds an entry for every live long-term memory and every id in the
device's record of the hub that has none, one that finds the live end of the
chain of every replaced long-term memory, and then one statement for each such
live end whose list has to be written. A replaced memory is added to that
list only when it matters: when the hub holds or may hold the replaced memory
(the successor's upload must name it), or when the successor is short-term and
the device has no record of it at the hub (the list is then all that makes it
eligible). So once a successor has been uploaded and the memories it replaced
are gone from the hub, later reconciliations write no list for it, and the
daily run is those three statements and the recorded time. The second of them
does write: every entry that pushes have settled since the last reconciliation
is added again, in that one statement. Other writers wait for this one short
transaction, not for a statement per memory. The push then looks at each added
entry like at anything else in the queue, and settles those that need nothing
in one write transaction for each page of 200 entries, not one for each
memory; a page is read off an index in the order of the walk. A memory
the hub holds with its current content, and that replaces nothing the hub
holds, needs nothing and is taken out of the queue again without a request, as
far as that push gets: one that reaches `--limit` (or the 500 items after
`rein gc`) or is stopped leaves the rest of the added entries pending, and
later pushes go through them. Only the entries that turn out to need an item
are sent, and only they count against `--limit` and against the 500 items of
the push after `rein gc`. For 5,000 memories that are all held with their
current content, the whole push takes well under a second on a development
machine and sends no request (the test
`a_reconciliation_over_five_thousand_held_memories_sends_nothing` prints the
figure).

The marking and the recorded time are one database transaction. If it fails,
nothing is added, the time is not recorded, one warning is logged, the push
goes on with what was already pending, and the next push tries again. A
recorded time that cannot be read (it is not text, or not a time), or that
lies in the future (the clock was set back), counts as none: the push
reconciles and records a time that can be read.

**What `rein hub status` shows.** Right after a reconciliation `pending`
jumps to at least the number of live long-term memories and ids in the
device's record of the hub taken together, each id counted once: every live
long-term memory, plus every recorded id (`held` and `tombstones`) that is
not one of those, plus whatever else was waiting. You see that figure after `rein hub enable`, and after a push that
reconciled and then stopped, or reached its item limit, before it had walked
the whole queue. It is not a backlog of uploads. The entries that need
nothing are taken out again, without a request, by the next real push as far
as it walks the queue, a page at a time. The hub does not have to answer for
that: a push that ends `unreachable` has still settled the entries it walked
before the request that failed (the test
`rows_a_reconciliation_added_settle_although_the_hub_is_unreachable` shows
such a push leaving only the one changed memory pending). They stay pending
for as long as no push walks the queue: while pushes end `disabled`,
`wrong_database`, `config`, `unauthorized` for a missing token, `busy` or
`lock_error`, while only `--dry-run` is used, and behind the point where a
push stopped or reached its limit.

### Known limits

A memory that the hub held and that is live again is uploaded again as long as
the device still has its record of it (see "What is uploaded"). And a memory
hands its place at the hub on when it is replaced or deleted, also while the
device's record of it says "withdrawn". That closes two cases this section
used to list: a short-term memory that was replaced before it was ever
uploaded, by a successor that was uploaded, withdrawn and then deleted, pruned
or forgotten, is now uploaded when it is live again; and a short-term memory
that replaces a withdrawn memory which had become live again and had not been
uploaded again yet is now uploaded.

What is left are live short-term memories of which the device has no record
at the hub and whose queue entry does not say that they replace anything. The
device then holds a live statement of a fact that was once at the hub, and the
hub holds none. These lead there:

- A short-term successor that was deprecated before anything was sent for it.
  Its entry is settled and the record of what it replaced goes with it; the
  memories it had replaced are withdrawn on their own. Made active again, it
  is live but not uploaded. (rein has no command that makes a deprecated
  memory active again. The store can: `SqliteStore::update` writes whatever
  status its caller passes, and the content rewrite in `store/knowledge.rs`
  sets `status = 'updated'` by id without a condition on the old status.
  Whether either is ever handed a deprecated row today was not established.)
- A short-term successor whose list of replaced memories could not be read
  and was read as empty (see "A damaged list").
- A supersede or resurrection note that could not be written. Unlike the
  forget's record, these notes never fail the write they belong to: when one
  cannot be written (a database error at that moment) it is dropped, and only
  a debug-level log line says so. The successor's entry then does not say
  what it replaces. Nothing writes the note again: this heals only through a
  reconciliation, and only in the case described below.
- After `rein hub enable --reset`, which drops the device's record of the hub:
  a short-term memory that was withdrawn before the reset and becomes live
  after it, and a short-term memory that takes the place of a memory whose
  "withdrawn" record the reset dropped.

The daily reconciliation, like `rein hub enable`, finds such a memory in one
way only: as the live end of the chain of replacements of a long-term memory
that was replaced and whose row still exists on this device. Then it is
uploaded by the first push that reconciles: the first one that runs more than
24 hours after the last reconciliation, while hub sync is enabled. When no
such long-term memory exists (the replaced memory was short-term itself, or
the long-term one has since been deleted, pruned or forgotten), neither finds
it, and it stays off the hub until it becomes long-term. The reconciliation
does not follow a chain from a short-term memory, nor from a memory that is
only in the device's record of the hub.

Also not covered: a database restored from a backup has no record of what was
uploaded after the backup was taken, so a later delete or forget of such a
memory sends nothing (see "Revisions").

### Damaged or missing hub state

**Whether hub sync was ever enabled.** The notes rein keeps for the hub (which
memory replaced which, and that you forgot one) are written once `rein hub
enable` has run on the database, whatever the switch says now. That is the
setting `ever_enabled`, and it is read in one way everywhere: no such row
means never enabled; a row means enabled, whatever it holds, except the text
`0`. `rein hub enable` writes `1` and nothing writes `0`, so in practice a row
means enabled. A damaged value (not text, or some other text) therefore reads
as enabled: the notes go on being written, and a forget is recorded as a
forget. The same reading also takes a switch that is on (`enabled` holding
`1`) for "enabled": if the `ever_enabled` row is lost while hub sync is on,
the notes are still written. If it is lost while hub sync is off, nothing says
hub sync was ever used and the notes stop; `rein doctor` then warns as long
as `hub_sent` or the queue still holds rows. (Read as "never enabled", it would silently drop the mark of a
forget, and the hub would only be told to withdraw the memory.) `rein doctor`
warns in its `hub_sync` check whenever the value is anything but `1`, also
while hub sync is disabled; `rein hub enable` writes `1` again.

**A missing hub table.** The three tables exist in every database of this
version, also one that never enabled hub sync. If one goes missing (a damaged
file, a table dropped by hand), this is what happens, as observed in the test
`a_missing_hub_table_fails_writes_to_memories_as_observed`:

- Without `hub_state` or without `hub_outbox`: storing a memory, deleting
  one, and every update that names a memory's text, topic, summary, keywords,
  importance, layer, status or successor (rein's own update of a memory names
  them all, whatever changed) fail with the database error `no such table:
  main.hub_state` (or `main.hub_outbox`). This does not depend on hub sync
  being enabled, or ever having been: the database checks the tables that the
  triggers on `memories` name before it looks at the switch. An update that
  names none of those columns (strength, access counts, tiers) still goes
  through. A forget fails too: with that same database error, or, when
  `hub_outbox` is the missing table and hub sync was ever enabled, with the
  error quoted under "Forgetting".
- Without `hub_sent`: memories are stored, changed and deleted as usual. Once
  hub sync was ever enabled, a forget fails with the error quoted under
  "Forgetting", and nothing is forgotten.

**How it heals.** Every time rein opens a store on the database (every
command does, through `SqliteStore::new`; the extra pooled connections that a
recall reads through do not repeat it) it checks for the three tables, the queue's index and the four triggers, and creates what is
missing in one short transaction; a table comes back empty. It logs one
warning when it recreated a table and one when it recreated a trigger. When
nothing is missing the check only reads. The writes work again on every
connection opened after that. What comes back is an empty table, not its
content:

- Whenever a table was recreated, the same transaction writes the marker
  `healed_at` (the time) into `hub_state`. `rein doctor` warns while the
  marker exists, also on a database that never used hub sync; `rein hub
  enable` removes it, and on a hub database `rein hub server enable` does. No
  other command does.
- A recreated `hub_state` holds no settings, only that marker. Hub sync then
  counts as never enabled and is off, with no hub URL, and the revision
  counter starts again from the clock. Run `rein hub enable --hub <url>` to
  use it again.
- When `hub_sent` or `hub_outbox` was recreated and hub sync is or was in
  use, the recorded time of the last reconciliation is removed in the same
  transaction, so the next push reconciles first.

What is lost in each case, and what to do, is listed under "If the hub tables
were damaged".

A trigger that was dropped is recreated in the same way. The changes made
while it was missing were not put in the queue; the daily reconciliation finds
those that it can find (see "Known limits").

`rein doctor` opens the database like any command, so its `hub_sync` check
normally finds the table already recreated and reports the marker; the
warning about a missing table is what a process reports whose connection was
opened before the table went.

### If the hub tables were damaged

What is lost when rein had to recreate a table, and the remedy. `rein doctor`
says that it happened (the `healed_at` warning), not which table it was.

- **`hub_state` recreated.** Lost: the settings. Hub sync reads as never enabled; forgets made before `rein hub enable` runs again reach the hub as withdrawals; a different hub URL is not detected as a change. Remedy: `rein hub enable --hub <url>`, with `--reset` if the hub changed.
- **`hub_sent` recreated.** Lost: what the hub holds. Everything is uploaded again; memories that are replaced or deprecated on the device, or gone from it, are not withdrawn, so the hub may keep old versions. Remedy: `rein hub enable --hub <url> --reset` on a fresh hub, or removal on the hub side.
- **`hub_outbox` recreated.** Lost: pending forgets, withdrawals and lists of replaced memories. A short-term consolidation result may not be uploaded while its sources are withdrawn; the daily reconciliation restores what it can. Remedy: `rein hub enable --hub <url>`, which reconciles at once.

### If you never enable it

Nothing is recorded for upload: the outbox stays empty, no key is listed and
no file is created. The hub tables still have to exist (see "Damaged or
missing hub state"). If rein has to recreate one on such a database, `rein
doctor` warns about it like on any other (the `healed_at` marker) until `rein
hub enable` is run; on a database that does not use hub sync nothing was lost
by it, and the warning can be left standing. Once `rein hub enable` has run, supersedes, merges,
resurrections and forgets are noted even while hub sync is disabled, so the
next enable can tell the hub about them.

### Before you upgrade

This version moves the database to schema version 8 on first open, whether or
not you enable hub sync or run a hub. The upgrade is one-way: a database
opened once by this version can no longer be opened by rein 1.5.x, so keep a
copy of `~/.rein/memories.db` from before the upgrade if you may want to go
back. After upgrading, restart every running
rein process (`rein serve`, the GUI and proxy services, every agent's stdio
MCP server, queue workers): an older process left running cannot open the
upgraded database and drops fields from queue lines it rewrites. Hub sync is
enabled per database file: a copy of the database at another path does not
push until `rein hub enable` is run on it.

### Where it lives in the code

For maintainers; the names are those in `crates/rein/src/hub/`.

- **Tables** (schema version 6). `hub_state` is a key/value table, not the
  config file: the switch (`enabled`), `ever_enabled`, the hub URL,
  `allow_http`, `push_after_gc`, the canonical `db_path` the switch was
  enabled for, the last push time and result, `last_reconcile_at`,
  `healed_at` (the marker of a recreated table), the `rev` counter,
  `request_limit` and `slow_item_at` (what a request that got no
  answer in time left, see "Push results"; a `slow_item` row, which nothing
  reads, is removed by the next push), and on a hub database `role` and the
  records of index and scrub work that is still to do (`reindex:<memory id>`,
  `scrub_pending`; see "Running A Hub"). A
  value that is not text reads as missing (`state::get`); the counter has its
  own test for what can be read, and whether hub sync was ever used is decided
  by `state::ever_enabled` alone (an `ever_enabled` row with any value but the
  text `0`, or an `enabled` row holding `1`; `state::ever_enabled_is_damaged`
  reads the row only to report a damaged value). `hub_outbox(memory_id, seq, forgotten, supersedes)` is the
  queue, with the index `idx_hub_outbox_seq_id` on `(seq, memory_id)`, the
  order of the walk; `hub_sent` is the device's record of the hub.
  `heal_hub_tables` in `store/schema.rs` recreates a missing table, index or
  trigger, and drops the index `idx_hub_outbox_seq` of earlier development
  builds, on every open that initialises the schema (`SqliteStore::new`,
  `in_memory` and `from_conn_checked`; not a pool connection from
  `pool::open_conn`, nor `SqliteStore::from_conn`). With nothing missing it
  runs two reads (`PRAGMA user_version`, one query of `sqlite_master`) and no
  write; inside a caller's transaction it runs the same two reads and writes
  nothing, whatever is missing.
- **Triggers.** The four `hub_outbox_*` triggers only mark an id as dirty in
  `hub_outbox`. They are gated on `hub_state.enabled = '1'` through a lookup
  that yields NULL when the row is missing, and use no conflict clause, so a
  missing row never aborts the user's write. A missing table does: SQLite
  resolves `hub_state` and `hub_outbox` when the statement that fires a
  trigger is prepared, whatever the gate says (the test
  `a_missing_hub_table_fails_writes_to_memories_as_observed` records what
  fails). A future rebuild of `memories` must recreate the triggers, and a
  migration that renames or drops a hub table must change `heal_hub_tables`
  with it.
- **Notes from code.** Facts a later enable could not reconstruct are noted
  from code and are therefore not gated on the switch, only on
  `hub_state.ever_enabled` (`state::ever_enabled`: a row with any value but
  the text `0`), which `rein hub enable` sets to `1` and nothing clears: `mark_superseded`, consolidation and the resurrection in
  `clean_memory_refs` (`outbox::note_superseded`, `note_resurrected`,
  `note_resurrections`) record on the survivor's queue entry which ids it
  replaces, and the `forget` op marks the id (`note_forgotten`, through
  `SqliteStore::delete_forgetting`). A note is recorded when the superseded
  or deleted id is long-term, or `hub_sent` has a row for it, or its own
  entry lists ids (`carries`: the same three things that make a live memory
  eligible). On a database that never enabled the hub each of these paths
  runs one statement on `hub_state` and nothing else (the forget note first
  asks whether the table exists). A note takes a fresh `seq`.
- **Decisions.** `push::run_push_with` is the push. `outbox::resolve_to_send`
  (for a dry run `resolve_listed`) is the decision table; a draw returns what
  it changed in `hub_sent` (`outbox::Mark`) and whether it repaired the
  counter (`Drawn::repaired`); `outbox::settle_with` records an answer
  (`PushResult::not_removed` included) and returns the ids it re-marked for
  that reason, which `push::Pusher::withdraw_unremoved` resolves without the
  defer rule (`outbox::resolve_undeferred`) before the push ends;
  `outbox::settle_nothing` settles a page's entries that need no item in one
  transaction, and one by one when that fails;
  `outbox::pending_after` hands out a page as `PendingRow`s (`Entry`, or
  `Damaged` for a row whose id, `seq` or flag is of the wrong type),
  `outbox::unpaged` finds the rows whose `seq` no page reaches, and
  `outbox::set_aside` moves or deletes a damaged row by `rowid`;
  `outbox::Listed` / `listed_by_live_rows` is the set of ids live entries
  name; `outbox::read_supersedes` is the one reader of the list column
  (`Pending::supersedes_unreadable` says when it read nothing, and
  `outbox::repair_supersedes` writes the empty list);
  `outbox::restore_marks` takes marks back. `push::Pusher::last_look` is the
  check before a request and runs under `state::with_full_sync`.
  `outbox::in_transaction` and `with_full_sync` roll back, and put the
  `synchronous` setting back, also when their body panics.
- **Revisions.** `state::next_rev_noting_repair` draws (`next_rev` and
  `next_rev_at` are the same draw and compiled for tests only);
  `state::raise_rev` follows a `stale` answer (`RAISE_HEADROOM`,
  `RAISE_LIMIT`, `REV_CEILING`). The draw, the repair and the raise all use
  one test for a readable counter, on `CAST(value AS TEXT)`.
  `outbox::mark_held_as_maybe` is the sweep after a repair: four statements
  whatever the number of ids, every swept id getting the same new `seq`, one
  above the largest there was. Nothing needs two entries to differ in `seq`:
  the walk orders and pages by `(seq, memory_id)`, and everything else
  compares one entry's `seq` with what was read for that entry. The
  reconciliation gives the entries it adds one shared `seq` for the same
  reason.
- **Reconciliation.** `outbox::reconcile` (the marking,
  `mark_for_reconciliation`, plus the time) is called by `admin::enable` and
  by `push::reconcile_if_due`, both with the push lock held;
  `state::reconcile_due` and `RECONCILE_INTERVAL_SECS` decide when.
- **Token.** All hub code asks `push::TokenSource` for the token (`Config` is
  `ReinConfig::secret`, environment first; tests pin `Fixed`, so a variable
  exported in a developer's shell neither reaches a stub nor decides a test).
  `client::is_loopback_host` and `client::loopback_pin` implement the
  loopback rules. `GcOutput::hub_push` carries the result word of the push
  after `rein gc`.
- **Tests** talk only to a loopback stub started inside the test, through a
  client built without proxies; in the crate's unit tests
  `HubClient::push_body` refuses any other host.
- **The hub side** is `crates/rein/src/hub/server/` (the tables of schema
  version 7:
  `hub_devices`, `hub_uploads`, `hub_upload_contributors`, `hub_groups`,
  `hub_audit`): `mod.rs` (the role, `is_hub`, enable / disable / status /
  verify / diagnose), `devices.rs` (tokens), `derive.rs` (the pure function
  from a group of uploads to a memory), `ingest.rs` (applying a push, one
  transaction per item, and the scrub steps), `operate.rs` (the operator's
  removals), `origin.rs`, `vectors.rs`. `store/derived.rs` is the one path
  that writes a hub's memories, and `mcp/device_push.rs` the authentication of
  a push. See [Running A Hub](#running-a-hub).

## Running A Hub

A hub is a rein server whose database receives what devices push. It keeps
every upload as a record of the device that sent it, and derives one ordinary
memory per group of uploads with the same text. This section is for the
person who runs one. The device's side is [Hub Sync](#hub-sync).

```bash
# on the hub machine, with a new, empty database
rein hub server enable
# before the server starts, in ~/.rein/config.toml:
#   [server]
#   auth = "bearer_required"            # or "oauth"; a hub starts under no other
#   allowed_hosts = ["hub.example"]     # the host name the devices use
rein keys set REIN_HTTP_TOKEN       # the owner token `bearer_required` asks for
rein hub device add laptop          # prints the device's token, once
rein serve --sse                    # behind TLS; see "Network and tokens"

# on the device
rein keys set REIN_HUB_TOKEN        # paste the token
rein hub enable --hub https://hub.example
```

### What a hub database is

- **Dedicated.** A hub database holds nothing but what devices uploaded. `rein
  hub server enable` is refused on a database that holds memories, unfinished
  merge jobs or queued hook jobs, and on one where `rein hub enable` is or was
  used. A database is a device or a hub, never both: `rein hub enable` is
  refused on a hub.
- **Derived.** The memories of a hub are computed from the upload records. On a
  hub every ordinary write of a memory is refused with one fixed message:
  storing, updating, deleting and forgetting a memory, consolidation, dedup,
  upgrade, resummerize, session ingest and the hook queue. The adaptive
  pipeline and the background workers do nothing. Recall and every other read
  work, feedback that only counts an access is accepted, and `rein gc` runs
  (it decays strength, and prunes nothing a hub holds: derived memories are
  long-term).
- **"The same fact" means identical text.** Two uploads belong to one memory
  exactly when their content is identical after leading and trailing
  whitespace is trimmed. There is no similarity threshold on a hub and no
  merging of near-duplicates. The memory takes topic, summary, source and
  creation time from the upload of the group with the earliest creation time,
  as the device states it (the hub cannot check it), the union of the
  keywords, the highest importance and the union of the contributors. So any
  enrolled device that holds a text can make its own upload the one a memory
  takes these from, by stating an earlier time. All devices of a hub are
  enrolled by its operator; a hub is not a place for devices that do not
  trust each other.
- **Whether a database is a hub** is decided by the role setting `rein hub
  server enable` writes, or by any row in the device, upload or group tables.
  So a hub that loses its settings table still refuses ordinary writes while
  it holds a device or an upload; `rein doctor` reports the lost setting and
  `rein hub server enable` writes it again.

### Hub server commands

All of these work on the database the configuration names, and print fixed
sentences for a refusal. They exit with 0 on success and 1 on a refusal or
failure.

- `rein hub server enable` makes the database a hub. Running it again is safe
  and restores a lost role setting.
- `rein hub server status [--json]` shows whether the database is a hub, the
  counts of devices, uploads and groups, and what index or scrub work is
  still recorded (`Still to do:`, `pending` in the JSON).
- `rein hub server verify [--json]` derives every group of uploads again and
  compares the result with the stored memory (topic, summary, content,
  keywords, importance, source, layer, creation time and contributors). It
  changes nothing. It prints counts; `--json` also names the groups and
  memories. It exits with 1 when anything differs or when a memory has no
  group of uploads behind it. There is no repair command: a difference means
  the database was changed outside rein or is damaged, and the remedy is a
  backup. It compares rows of the database only and says nothing about the
  files of the side indexes (see "What it does not remove" under
  "Forgetting on a hub").
- `rein hub server disable` takes the role off. It is refused while the hub
  holds a device, an upload record or a group. `rein hub server disable
  --purge` first removes all of them and every derived memory, in one
  transaction, and is refused while any device is not revoked. That includes
  the records of withdrawn and forgotten uploads, so nothing is left that
  would recognise a late upload as stale. It asks for no confirmation and
  cannot be undone; the only way back is a backup. The audit rows are kept. A memory that no group of uploads stood behind is left in place
  and counted in the output; after the disable it is an ordinary memory.
- `rein hub device add <name>` adds a device and prints its token. The name is
  1 to 32 characters out of `a-z`, `0-9` and `-`.
- `rein hub device list [--json]` lists the devices, revoked ones included.
  In the text output, here and in `rein hub origin`, a control character or a
  character that hides or reorders text in something a device supplied (an
  upload id, an agent, a project) is printed as an escape (`\u{1b}`), and a
  backslash as two; `--json` carries the values as they are stored.
- `rein hub device revoke <name>` makes the hub refuse the device's token from
  the next request on, and from the next item of a request that is being
  applied: each item is applied only while its device has a row that is not
  revoked, asked inside the item's transaction. What the device uploaded
  stays, and from then on no forget or edit reaches it; the command names
  `rein hub device purge` as the next step.
- `rein hub device purge <name>` deletes every upload record of a revoked
  device, with and without text, and derives the affected memories again: a
  memory another device also uploaded stays, attributed to the remaining
  devices; the others are removed. It is refused for a device that is not
  revoked. It works in transactions of 200 uploads, so a purge that is
  interrupted has removed part of the uploads and can be run again. The
  device's row and name stay. A push of that device that was still being
  applied when it was revoked stores nothing after the revoke, so a purge
  that follows the revoke is not undone by it: the request stops at its next
  item and is answered 401, and what it had stored before is removed by the
  purge like every other upload.
- `rein hub upload forget <device> <origin_id>` is the operator's forget of
  one upload; see "Forgetting on a hub".
- `rein hub origin <memory_id> [--json]` shows who uploaded a memory; see the
  next subsection.

### Who uploaded a memory

`rein hub origin <memory_id>` lists every upload the memory stands for, read
from the upload records. Per device it prints the name, the device id and
whether the device is active or revoked. Per upload it prints the upload's id
(the memory's id on that device), its revision, when the hub received it, and
when the device wrote and last changed the memory. Per upload it then lists
the contributors that device recorded: the agent, the project, and in brackets
how the device knows them (`hook`, `local`, `client`, `claimed` or
`backfill`, as described for `memory_provenance`), with the first and last
time seen. An unknown agent or project is shown as `(unknown)`, and an upload
with no contributor is still listed.

When two devices uploaded the same text there is one memory and the command
lists both devices, each with its own contributors. The provenance rows of the
memory itself are the union over all devices and do not say which device a
contributor came from; this command does. The device name and upload id it
prints are the two arguments of `rein hub upload forget`.

### Network and tokens

- A device pushes with `POST /api/sync/push` (also `/v1/sync/push`) and its
  token in the `Authorization: Bearer` header. The token is not accepted from
  a cookie or from `x-rein-token`.
- A device token is static. It is made by `rein hub device add`, printed
  once, and only its SHA-256 is stored; it cannot be shown again. It opens the
  push endpoint and nothing else: not the other `/api/*` routes, not `/mcp`,
  not the GUI. Nothing in a request's body can name the device; the token
  alone does.
- The owner token and an OAuth bearer do not open the push endpoint; a valid
  device token does, from any peer.
- **A hub is served under `[server].auth = "bearer_required"` (with
  `REIN_HTTP_TOKEN`) or `"oauth"`, and under nothing else.** On a hub database
  the HTTP server refuses to start under `"loopback_only"` or `"public"`, with
  a sentence that says so, and `rein doctor` reports the same as a failure of
  `hub_server`. Both policies trust a caller by where it connects from, and a
  hub is reached through a TLS proxy or a tunnel on the same host: to the
  server every caller behind it connects from loopback, so under either
  policy every remote caller would have had the rights of a local one, and
  read every memory of the hub. The check runs when the server
  starts, through a read-only connection that waits up to five seconds for
  a database another process holds. When the database cannot be opened or
  read (at once, for a file that cannot be opened; after the five seconds,
  for one that stays held), the server does not start under either of the
  two policies, whether the database is a hub or not: it cannot tell, and
  says so. Wait for the other process (a `rein gc`, a migration after an
  upgrade) and start it again; `rein doctor` says whether the database
  opens. Under `"bearer_required"` and `"oauth"` nothing is asked. If you make a database a hub while a server under one of the two
  policies is running on it, that server keeps running until you restart it;
  set the policy first.
- Put TLS in front of the hub (a reverse proxy or a tunnel). The token and
  the memory text travel in the request. Use
  [Recipe F: a reverse proxy in front of a hub](02b-remote-mcp-deployment.md#recipe-f-a-reverse-proxy-in-front-of-a-hub).
  Several other recipes of that page do not serve a hub as they stand: the
  ones that run rein under `auth = "public"`, under which a hub does not
  start; the proxy configurations that write their own `Authorization`
  header, which replaces the device's token, so that every push is answered
  401; and the nginx ones, which pass only `/mcp` on. Recipe F says which.
  List the host name devices use in
  `[server].allowed_hosts`: without it the server answers only requests
  addressed to the host it listens on, and `rein doctor` notes it.
- Revocation takes effect at the next request, and at the next item of a
  request that is being applied, also in a server that is already running: no
  lookup is cached.
- A token is looked up through a read-only connection, off the threads that
  serve requests, at most eight at a time. A push that arrives while all eight
  are busy is answered 503; a push without something of a token's form is
  refused without the database being opened.
- One push per device is applied at a time, and over all devices at most as
  many as the machine has cores, and two at least. A push beyond either is
  answered 503 and applies nothing. A device sends one request at a time, so
  its own pushes meet the first bound in one case only: a request it gave up
  on after its timeout is still being applied when its next push arrives.
  That push ends as unreachable and the one after it goes through.
- A device that is answered 503 stops that push. So does one whose request
  was answered 200 with fewer results than it held items (the hub stopped
  at an item that found the database busy, or an item failed inside it):
  it records what was answered and ends the push as `unreachable`. Nothing
  retries on a timer: what is pending goes with the device's next push,
  which is its next `rein hub push` or the push after its next `rein gc` on
  the command line.
- A device ends a request at 512 KiB and at 500 items, and sends an item that
  is larger than that by itself alone, in a request as large as the item. So
  do not set `REIN_REST_MAX_BODY_BYTES` below 524288 on a hub: every full
  request of a device would be answered 413, and the device would fall back
  to sending its items one by one.
- An item can be valid and still not fit into the body limit (1 MiB unless
  `REIN_REST_MAX_BODY_BYTES` says otherwise). The hub's limits count the
  bytes of the text; in the request a control character takes six bytes and a
  quote or a backslash two, and an item may carry any number of keywords,
  contributors and replaced ids. A request with such an item is answered 413.
  The device counts the item as `rejected`, moves it to the tail and sends it
  again with every push. You see it on the device: `rejected` in the report
  of every push, a `pending` count in `rein hub status` that does not reach
  zero, and `not_accepted` as the result of a push that had nothing else to
  send. The hub logs nothing for a 413. The remedy is a higher
  `REIN_REST_MAX_BODY_BYTES` on the hub, or a change to that memory on the
  device. A reverse proxy in front has a body limit of its own (nginx:
  `client_max_body_size`, 1 MiB unless set); raise it together with
  `REIN_REST_MAX_BODY_BYTES`, or the proxy answers the 413 before the
  request reaches rein.
- The timeouts of the HTTP server and the number of connections it serves at
  a time are those of every rein HTTP server: see
  [HTTP timeouts and the connection limit](02b-remote-mcp-deployment.md#http-timeouts-and-the-connection-limit).
- There is no lockout. A token is 256 random bits; refused pushes are counted
  and logged as one warning per peer and ten minutes, without the token.
- A revoked device's name is not free again. A device that was revoked and is
  added again gets a new name, a new device id and a new token, and is a new
  device to the hub. This is also how a token is replaced; there is no
  rotation. In this order:
  1. On the hub: `rein hub device revoke <old name>`.
  2. On the hub: `rein hub device add <new name>`; note the token.
  3. On the device: `rein keys set REIN_HUB_TOKEN` with the new token.
  4. On the device: `rein hub enable --hub <url> --reset`. After a plain
     `rein hub enable` a memory that was uploaded before is sent again only
     once it changes, because the device still believes the hub holds it;
     the pending count it prints names every long-term memory all the same.
  5. On the device: `rein hub push`, again until `rein hub status` shows
     `pending: 0`. The pending count is what says the queue is drained, not
     the result of the push: a push that delivered everything it could can
     still end `unreachable` or `not_accepted` (an item the hub rejects or
     cannot apply, an item that gets no answer in time; see "Push
     results"). If the count stops falling above zero, look there before
     you go on. (Purging before everything is uploaded again removes,
     until it is, the memories only this device had uploaded.)
  6. On the hub: `rein hub device purge <old name>`.

  Until step 6 the uploads of the old device id stay at the hub and stay
  behind their memories, and **a forget or an edit on the device does not
  remove the old copy**: forget and withdraw are per device, and the device
  now speaks as the new one. A memory you forget on the device in that time
  is still found on the hub, with its old text, as the old device's upload.
  `rein doctor` on the hub warns in `hub_server` while a revoked device still
  has upload records, and `rein hub device revoke` names the purge as the
  next step. Leave the purge out only when the hub is to keep what a device
  that is gone had uploaded.
- **A device that lost its database** (a failed disk, a reinstall without a
  backup) is added again in the same way, under a new name, and the old name
  is purged once the new database has uploaded: steps 1 to 6 above as they
  are written, `--reset` included. Do not enable the new
  database with the old token. The hub would take it for the same device,
  and every upload of the lost database would stay held under ids the new
  database does not know: the device can then neither withdraw nor forget
  them, and a memory it stores later with the same text and then forgets
  stays on the hub as the old upload. If that has happened, `rein hub origin`
  shows a memory's uploads and `rein hub upload forget` removes one, or do
  steps 1 to 6 now. The `--reset` in step 4 matters then: the new database has pushed
  under the old name, after a plain `rein hub enable` it would send again
  only what changes later, and the purge in step 6 would remove from the hub
  everything else this device had sent. A database restored from a backup is a different case: it
  knows its ids, and `rein hub enable --hub <url> --reset` sends everything
  again.
- **Moving a hub to another host.** Stop the server first, then copy the
  database together with its `-wal` and `-shm` files; a copy of the database
  file alone from a running hub lacks the uploads still in the write-ahead
  log, and the devices do not send them again without `--reset`. The side
  indexes are rebuilt at a server start
  (`[warmup].always_rebuild_side_indexes`, on by default). Bring `[server].allowed_hosts` up
  to date, and on each device run `rein hub enable --hub <new url> --moved`.
  The files left on the old host keep what they held, forgotten text
  included, until they are wiped.

A push is answered with 200 and one result per item. Other answers: 401 for a
missing, malformed, unknown or revoked token, with one fixed JSON body under
every policy and from any peer, and also for a request whose device was
revoked or removed while it was applied (the items before that stay applied);
403 without `x-rein-action: 1`, and from the server's host guard when the
request is addressed to a host name that is not in `[server].allowed_hosts`
(a device reports that as `forbidden`, and its hint names the list); 413 for a body over the REST body limit (1 MiB
unless `REIN_REST_MAX_BODY_BYTES` says otherwise); 408 for a body that did not
arrive within 60 seconds; 400 for a body that is not a push request, names
another protocol version, or holds more than 16384 items (a device sends at
most 500); 503 when the token could not be looked up, eight lookups were
already running, the device has a push in flight or the hub is applying as
many pushes as it takes at a time, or a hub table is missing. (A database
that is not a hub has no device, so every token gets 401 there. The 503 for
"not a hub" is only met when the role goes between the token lookup and the
handler. A database without the `hub_devices` table answers 503 to every
token of the right form, since the lookup cannot run.)

A 200 does not always answer every item. An item that failed inside the hub
has no result. And when an item finds the database held by another connection
(a `rein gc`, a purge, another large request), the hub stops there instead of
letting every further item wait as long again: it answers with the results up
to that item, and the device records those, stops that push (its result is
`unreachable`) and sends the rest with its next one. How many keywords, contributors or replaced ids one item carries is not
limited, only the size of the body is: a device's memory can have any number
of them. An item the hub
rejects (`invalid` or `too_large`) changes nothing on the hub, and the device
sends it again with every push until the memory changes: the limits are 256
KiB of content, 64 KiB each of topic and summary, 256 bytes per keyword and
per contributor field, and 128 bytes for the upload id. A memory whose
content is empty or only white space is `invalid` too.

### Forgetting on a hub

Withdraw and forget are per device. When a device withdraws or forgets an
upload, the hub keeps a record of it with the device, the upload id, the last
revision and the state (`withdrawn` or `forgotten`), and no text. If no other
upload has the same text, the memory is removed. If another device uploaded
identical text, that upload keeps the memory, which is then attributed to that
device only.

A forget, unlike a withdraw, writes an audit row (device, upload id, revision,
time; never text) and runs the scrub steps below. The audit logs requests: a
forget whose answer was lost is sent again by the device with a higher
revision, and leaves two `forget` rows.

`rein hub upload forget <device> <origin_id>` does the same from the hub's
side, for an active or a revoked device. It keeps the revision the record had
and does not tell the device, which still has its memory. So the upload comes
back, accepted and audited as `reupload_after_forget`, as soon as the device
sends that memory again, and the device does that whenever what it would send
differs from what it last sent: after any change to the memory's text, topic,
summary, keywords, importance or layer, and also when the memory gains a
contributor, which happens without anyone editing it when another agent or
another project on that device records the same fact. `rein hub enable
--reset` sends everything again, and so does a device that restores a backup
from before a forget and resets. An operator's forget is therefore a removal
for now, not a block. To keep a memory gone, forget it on the device.

Records of removed uploads are kept so that a late or repeated upload is
recognised as stale. Nothing removes them but `rein hub device purge` and
`rein hub server disable --purge`.

**What a forget removes.** After a forget (from a device, `rein hub upload
forget`, `rein hub device purge`, or `rein hub server disable --purge`):

- the text columns of the upload record and its contributor rows;
- the derived memory with its evidence, provenance and vector rows, unless
  another upload has the same text;
- the freed pages in the database file: every connection to a hub database
  runs with `secure_delete`, so deleted content is overwritten with zeros;
- the entries in the SQLite full-text index (FTS5 runs in its secure-delete
  mode on a hub);
- the write-ahead log, which is checkpointed and truncated;
- the document in the Tantivy index: the segments that held it are rewritten.
  This is what a forget costs; it grows with the index.

The first four are done when the push is answered, with one qualification:
the overwritten pages are in the write-ahead log at that point, and the
database file itself still holds the old pages until the log is checkpointed,
which the scrub does. The last two (the scrub)
run after the answer on the server, on a thread of their own, because
rewriting index segments can take seconds; `rein hub upload forget`, `device
purge` and `disable --purge` run them before they return, and while
something keeps them from finishing (someone is reading the database: a
recall, the GUI, `rein hub server verify`) they try again for up to five
seconds before they say what is left. Their last try can take longer than
that: it waits for the lock of the vector index for as long as a running
server's rebuild of that index holds it, and each try waits about ten
seconds while another process holds the writer of the Tantivy index. The scrub runs for
a forget that was applied to an upload that held text or had been withdrawn,
not for one that was stale or rejected, of an id the hub never saw, or of an
upload that was forgotten already.

**What is still to do is recorded in the database.** The transaction that
changes a memory also records that its entries in Tantivy and HNSW are still
to be brought up to date, and the transaction of a removal on request records
that the scrub is still to run (rows in `hub_state`, `reindex:<memory id>` and
`scrub_pending`; they hold no text). A record goes when its work is done, and
only then:

- The index work is done at the end of the request, before the answer, for
  everything that is recorded, however much that is. Tantivy and HNSW are
  recorded as done separately, so a failure of one does not repeat the other.
  If another request's scrub is at work on the indexes at that moment, the
  answer does not wait for it: the records stay and the thread below does the
  work. Nor does the answer wait for another process that is at work on an
  index (a removal command, a rebuild): it waits a quarter of a second for
  the Tantivy writer and not at all for the lock of the vector index, and
  leaves the records.
- The scrub runs only once the Tantivy index holds no live document of a
  removed memory any more, that is, after the index work for every record
  succeeded. A scrub that ran before that would rewrite the segments while
  the document is still in them.
- After the answer, whenever anything is left recorded, the server has one
  thread per database do the work. While work is left (a reader kept the
  write-ahead log, another process held the index writer, the index is being
  rebuilt) it tries again by itself, after a quarter of a second at first and
  then twice as long each time, up to once a minute, until nothing is
  recorded or the server stops. This also holds for a request that was
  answered 401 or stopped at a busy database.
- If the server is killed in between, the records stay, and the next push of
  any device, the next `rein hub upload forget` or `rein hub device purge`,
  and the next server start do the work. A start does it before the
  background warmup (which can take minutes) and again after it, and hands
  what it cannot finish to the same thread.
- A running server also looks once a minute whether work is recorded that
  none of its threads is doing, and starts that thread for it. This is what
  finishes the work a removal command on the command line left behind: such
  a command cannot wake the server, and after the last device was purged no
  push may ever come.
- After `rein hub server disable --purge` the database is no hub: no device
  pushes to it and no upload is left to remove. What that command left
  recorded is finished by a server that is running on the database (the
  same look, once a minute), by the next server start on it, or by running
  the command again.

Until a record is gone a removed memory can still be found by a search of the
side indexes, and its text is still in their files. `rein hub server status`
shows what is recorded (`pending` in its JSON), `rein doctor` warns about it
in `hub_server`, and a removal command that returns with something left
prints a `Still to do:` line. A removal command run from the command line
while a server is running does not wake that server's thread; the server
finds what it left within a minute, and without a running server the next
push, removal command or server start does it.

**What it does not remove.**

- The HNSW file (`<database name>.usearch`) keeps the bytes of the vector
  until the index is rebuilt. The entry is gone and no search finds it.
- `embed_cache` keeps the vector under a hash of the text. It holds no text.
  A record that the provider refused to embed a text
  (`unembeddable:<memory id>`, a hash of the text) stays until the next vector
  backfill removes the records of deleted memories.
- Identical text that another device uploaded stays, as that device's upload.
- With `[ars.llm_judge] enabled` together with `[ars] recall_synthesis_enabled`
  or `[ars] concept_summary_enabled` (all off by default), the text those
  features were given is written to `synthesis_cache.jsonl`,
  `concept_summary_cache.jsonl` and `judge_queue.jsonl`, and with
  `[ars.llm_judge.nightly_cron] enabled` (off by default) also to
  `synthesis_cron_archive_<date>_0.jsonl`, all in `queue/<a hash of the
  database path>/` under the hook buffer directory. A forget does not touch
  these files, and on a hub nothing else empties them either: the worker
  that drains the queue and drops old cache entries runs in the adaptive
  pipeline, which does not run on a hub, and nothing removes an archive
  file. Leave these settings off on a hub; if they were on, delete these
  files.
- A recall on the hub records the first 200 characters of its query
  (`feedback_events`) and caches the query's vector (`embed_cache`). A query
  that quotes a memory's text keeps that quote after the memory is forgotten.
- Backups, file system snapshots, and whatever the storage keeps of
  overwritten or truncated blocks are outside rein's reach.
- If another connection is reading the database when the scrub runs, the
  write-ahead log cannot be truncated then (the scrub waits a quarter of a
  second for it). The scrub stays recorded and is tried again as described
  above until the log was emptied.
- If the Tantivy index is being rebuilt, or its writer stays locked by another
  process for ten seconds, the document is not taken out and the segments are
  not rewritten. The records stay (the index is not marked for a rebuild for
  a locked writer), and the text stays in the index's files until a later
  try finishes the recorded work.
- Files of the Tantivy index that hold a forgotten document can outlive a
  crash or an interrupted rebuild of that index although nothing is recorded
  as left. It takes one of three things: the process is killed between the
  two renames that put a rebuilt index in place; a hub write that found no
  rebuild running is held up for the whole of a rebuild and opens the index
  between those renames; or another process holds the index writer for as
  long as a whole rebuild takes while a hub write waits for it. No search
  reads such files, and a search result whose memory is gone from the
  database is dropped. What removes them:
  - The directory a rebuild was building or had moved aside is removed, or
    moved back and rebuilt, at the next warmup start or `rein doctor --fix`.
    Keep `[server].background_warmup` on (the default) on a hub: with it off
    such a directory stays until a server start finds hub work recorded,
    a recall finds the index marked for a rebuild, or `rein doctor --fix`
    runs.
  - Segment files a write left unnamed inside the live index go with the
    next rebuild that succeeds: a server start (with
    `[warmup].always_rebuild_side_indexes` at its default) or
    `rein doctor --fix`.

  `rein hub server verify` does not look at these files.

### Vectors on a hub

A push runs no embedding. A derived memory gets its vector later, from the
same backfill `rein warmup` uses: when a server starts with
`[server].background_warmup` on (the default; with it off a start embeds
nothing), and after `rein gc` on a hub (the `Hub vectors:` line of its
output, `hub_vectors` in JSON).

**This sends the text of every new or changed hub memory to the embedding
provider the hub's configuration names**: topic, summary and content, at
server start and at `rein gc`. The default is `[embedding] provider =
"google"`, which is used as soon as a Gemini key is configured; any other
vendor named there gets the text instead. To keep the memory text from
going to an embedding provider, set `[embedding] provider = "none"` (or point
it at a local OpenAI-compatible endpoint): the hub then has no vectors and
its memories are found by full-text search only. Until a backfill ran, a new
memory is found by full-text search only.

The embedder is also used when someone recalls from the hub (`rein recall`,
the `rein_recall` tool, the REST and GUI searches): the text of the
**query** goes to the embedding provider, to be compared with the stored
vectors, unless a vector for that query is already in the local cache. `[embedding]
provider = "none"` stops that too.

`[embedding] provider = "none"` switches off the embedder and nothing else.
With the default configuration a hub still sends, at a recall:

- the text of the **query**, to the query-expansion provider (`[query_expansion]
  provider = "google"` by default, used when a Gemini key is configured;
  skipped for an exact-keyword query and when full-text search already gave a
  strong result). Set `[query_expansion] provider = "none"`.
- the text of the **query**, to Supermemory, when `SUPERMEMORY_CC_API_KEY` is
  set (`[sync] supermemory_enabled = true` by default). Set it to `false`.

No memory text goes out with either. Memory text is sent only by what is off
by default (`[search] llm_reranker`, `[ars] recall_synthesis_enabled`, `[ars]
concept_summary_enabled`, `[ars.llm_judge] enabled`) and by one operator
command, `rein intelligent-merge-try`, which sends the text of the two
memories it is given to the provider `[intelligent_merge]` or, by default,
`[query_expansion]` names. The stages that rewrite memories with a model
(consolidation, resummerize, the adaptive pipeline, the hook workers) do not
run on a hub. The backfill writes
vector rows and changes no memory. When an upload changes a memory's topic,
summary or content, the old vector is dropped and the next backfill writes a
new one.

### Hub diagnostics

`rein doctor` has a `hub_server` check. On an ordinary database it says `not a
hub`. On a hub it shows the counts of devices, held uploads and groups, and
warns about: a missing hub server table (rein does not recreate one, because
an empty table would say the devices uploaded nothing; a push is answered 503
until the database is restored; ordinary memory writes do not depend on
these tables); a lost role setting; the marker of
a hub table that was recreated empty; memories that no group of uploads
stands behind; groups without their memory or without uploads; upload
records of a device that has no row; a revoked device that still has upload
records (see the re-add procedure under "Network and tokens"); and index or
scrub work that is still recorded (also on a database that was a hub until
`rein hub server disable --purge`). It fails, rather than warns, when the
configuration resolves to `[server].auth = "loopback_only"` or `"public"` on a
hub (see "Network and tokens"). It adds a note when
`[server].allowed_hosts` names no host. The check counts; `rein hub server
verify` compares content.

Other checks on a hub's host, and what they mean there:

- `adaptive_pipeline_last_run` is OK: the pipeline does not run on a hub.
- `claude_hooks` and `codex_hooks` warn when a coding agent on the host has
  no rein hooks. Do not follow their hint on a hub's host unless
  those hooks write to another database: a hub drains no hook queue, so jobs
  queued against a hub database stay, with their text, and `queues` then
  warns for as long as they are there.
- `extract_provider` warns without a key although a hub extracts nothing;
  `[extract] provider = "none"` clears it.
- `vector_store` and `hnsw` warn while uploads wait for their vectors, which
  are written at a server start and by `rein gc` (see "Vectors on a hub").
  With `[embedding] provider = "none"` they warn for as long as that is set.

### Upgrading a hub

As for every database of this version: the schema upgrade happens on first
open and is one-way, so keep a copy from before, and restart every rein
process that has the database open.

## Diagnostics

Run a normal diagnostic:

```bash
rein doctor
```

Include network/provider probes:

```bash
rein doctor --network
```

Apply supported repairs:

```bash
rein doctor --fix
```

`rein doctor --fix` covers (non-exhaustive list):

- **Side-index rebuilds** — Tantivy and HNSW are rebuildable accelerators;
  doctor refreshes them when they drift from SQLite.
- **`ars_parameter_policy` corruption recovery (v0.28.8)** — when
  `load_parameter_policy` returns `Corrupt`, doctor calls
  `repair_corrupt_parameter_policy`, which re-checks the row's status under
  `BEGIN IMMEDIATE` and DELETEs only if it is still `Corrupt`. This closes
  a TOCTOU window where a peer `refresh_ars_parameter_policy` tick could
  rewrite the row to a healthy canary in the gap between the doctor's
  earlier read and the recovery call. `UnsupportedSchema` (future-schema)
  rows and `StorageError` (transient busy/lock) reads are LEFT IN PLACE
  rather than deleted.
- **Drift-triggered Canary→Shadow rollback (v0.28.7 H2)** — if
  `judge_calibration_state.judge_drift_alert*` is positive while the policy
  is in Canary mode, doctor refreshes `ars_parameter_policy` so the next
  `refresh_ars_parameter_policy` tick demotes the policy back to Shadow
  with `runtime_adoption_weight = 0`.
- **A12 input-epoch re-baseline (v1.3.0)** — a *missing* `a12_input_epoch`
  row self-heals at every store open without `--fix` (re-creation cannot
  reset a live counter). A *malformed* row is repaired only here: `--fix`
  atomically re-baselines the counter AND invalidates any active A12
  recall-fusion calibration bound to it, because a calibration sealed
  against an epoch that can no longer be verified must not stay live.
- **Corrupt A12 calibration pointer repair (v1.3.0)** — when the active
  `a12_calibration` pointer fails to load as the current schema, `--fix`
  deletes only the corrupt active pointer. Future-schema payloads are left
  byte-preserved and the immutable revision history is never touched, so a
  downgrade cannot destroy state written by a newer binary.

`rein doctor` (read-only) also surfaces:

- **`judge_call_ledger` saturation (v0.28.7 M-9)** — warns when the rolling
  24h LLM-judge call ledger is approaching `daily_call_cap`. The ledger
  is shared between the runtime judge and the nightly cron, so saturation
  on one path affects the other.
- **`learned_shadow_fusion` cap pressure** — warns when the LRU is at or
  near `LEARNED_SHADOW_FUSION_CAP = 4096`; eviction is restricted to
  cluster-scoped buckets (`{query_type}:{cluster_id}` shape) so the
  `global` and per-query-type fallback chain is preserved.
- **`policy.adoption_weights` cap pressure** — warns when the map exceeds
  `ADOPTION_WEIGHTS_CAP = 4128`; this is warn-only with no eviction (every
  `adoption_weights` key maps to a runtime trust gate scope identifier;
  silently dropping one would mute a canary scope).
- **`a12_input_epoch` (v1.3.0)** — verifies the durable A12 input-epoch row
  exists and is well-formed. A missing row is reported as self-healing (it
  is re-created at the next open); a malformed row is a WARN with a repair
  hint pointing at `rein doctor --fix` (see above — the fix invalidates any
  active A12 calibration).
- **`recall_fusion_calibration` (v1.3.0)** — reports A12 recall-fusion
  calibration health as typed scope-health codes
  (`RecallFusionScopeHealthCode`), not prose matching. Benign absence —
  fresh install, shadow-only operation — is Ok, not a warning; genuinely
  blocked scopes carry a repair hint. Installed daemons running outside a
  source checkout must set `REIN_EVAL_GATE_ROOT` to an **absolute**
  eval-gate artifact root (relative values fail closed); development runs
  may discover a checkout ancestor from the working directory. This check
  is read-only.
- **`gui_runtime`** — whether the GUI pid file names a live listener. When
  doctor runs inside the GUI process itself (the GUI's doctor page) the HTTP
  self-probe is skipped and the check reports *served by this process*
  (v1.4.1); a separate listener is still probed, with a 2 s read timeout.
- **`adaptive_pipeline_last_run` (v1.4.0)** — the last adaptive pipeline
  run (trigger, per-stage durations and outcomes, error). WARN when the
  pipeline has never run, the last run failed, or a run has been `running`
  for more than six hours (a killed process). The same record is printed by
  `rein gc` and exposed as `pipeline_last_run` in `rein adaptive-status`.
- **`vector_store`** — vector coverage of *live* memories (`status` active /
  updated; deprecated rows intentionally carry no vector after a model
  migration). WARN below 90 % coverage, and WARN when the HNSW side index
  holds fewer entries than the live vector rows (missed side-index updates;
  `rein doctor --fix` rebuilds it).
- **`vector_provenance` (v1.4.0)** — whether the vector table's
  `vec_rows_provenance` stamp admits writes for the configured embedding
  model. Rows without a stamp (a database from before v1.4) or a stamp for
  another model mean every new memory is kept **without** a vector (flagged
  for a later vector pass) until the operator runs
  `rein warmup --trust-existing-vectors` (same model) or re-embeds
  (`rein warmup` after a model change, or `rein migrate --reindex`). Run the
  attestation right after upgrading.

Get machine-readable output:

```bash
rein doctor --json
```

Inspect the local configuration snapshot without secrets:

```bash
rein config
```

Check service status, ports, proxy metrics, and memory statistics:

```bash
rein dashboard
```

Increase logs while debugging:

```bash
REIN_LOG=debug rein serve --sse
REIN_LOG=debug rein serve --proxy
```

Common repair flow:

1. Run `rein doctor`.
2. If the issue is provider-specific, rerun with `--network`.
3. If the issue is an index or queue repair supported by doctor, run
   `rein doctor --fix`.
4. Recheck `rein dashboard`.
5. Drain relevant workers if queues remain pending.

## Config And Schema Versions

v1.3.0 stamps `config_version = 3` (v1.2.0 wrote `2`; the bump covers the
`[ars.llm_judge.structural_anchors]` migration) and migrates the SQLite
database to schema version 4 (the A12 input-epoch triggers). Both migrations
run automatically and forward-only on first load/open.

The operational note is the downgrade guard: a binary older than the one that
stamped the config refuses to load a newer-stamped `config.toml` rather than
misreading it, and the database downgrade guard behaves the same way for
schema version 4. If you roll the binary back to v1.2.x, roll back the config
file with it and keep a pre-upgrade database copy — the newer-stamped
artifacts are intentionally not readable by older binaries.

v1.6.0 moves the database to schema version 8 (version 5 adds the
`memory_provenance` table, version 6 the hub outbox tables, version 7 the hub
server tables, and version 8 replaces the two triggers that take an edited or
deleted memory out of the SQLite full-text table, so that they find its rows
through the full-text index instead of reading the whole table; no row
changes); the config schema version is unchanged. The same guard
applies: rein 1.5.x refuses such a database. See [Hub Sync](#hub-sync) and
[Running A Hub](#running-a-hub).
