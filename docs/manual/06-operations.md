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

**Before you enable.**

- The wire protocol is provisional, and rein does not yet ship the receiving
  side. Enabling is only useful against a hub built from the matching version.
- No command deletes this device's data from a hub. `rein hub disable` and
  `rein hub enable --reset` both leave at the hub what was uploaded.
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

- `rein hub enable --hub <url> [--allow-http] [--no-push-after-gc] [--moved | --reset]`
  switches it on for the current database, records the settings in the
  database (not in `config.toml`), marks what has to be looked at (see
  "What enable marks" below), and prints how many items are pending. The URL
  must be `https://`; `http://` is accepted only for a loopback host or with
  `--allow-http`. Running it again with the same URL is safe, and is how you
  change the options. It does nothing while a push is running and says so.
- **Changing the hub URL.** rein cannot tell from a URL whether it is the same
  hub. When the URL differs from the recorded one in scheme, host, port or
  base path, `rein hub enable` changes nothing and asks you to choose:
  - `--moved` — the same hub is reachable at a new address. Everything the
    device knows about what the hub holds, and everything waiting to be sent,
    is kept.
  - `--reset` — a different hub, or one whose data is gone. The device forgets
    what it believed the hub holds and uploads everything again. The old hub
    is told nothing more, and the command prints how many removals it will
    therefore never hear about: the memories the device believed that hub
    holds or may hold and that are gone or no longer live here, counted as
    forgets (those you forgot) and withdrawals (the rest). Deletions made
    while hub sync was disabled are included. The old hub keeps those
    memories. `--reset` with an unchanged URL is allowed and forces a full
    upload.
- `rein hub disable` switches it off. Nothing is deleted locally, and no push
  starts after it; the hub's copy goes stale until the next `rein hub enable`.
  A push that is already running is not stopped: it finishes.
- `rein hub status [--json]` shows the switch, the hub's host name, whether the
  token is set, how many items are pending, how many memories the hub holds or
  may hold (`held`), `tombstones`, the time and result of the last push, and
  the time of the last reconciliation (`reconciled` in the text,
  `last_reconcile_at` in the JSON; `never` or `null` before the first one; see
  "The daily reconciliation").
  `tombstones` counts the ids the device has on record as taken out of the
  hub again: the hub acknowledged their withdrawal, or the upload of a
  successor that named them. The record is kept while the memory still
  exists locally (so that it is uploaded again if it becomes live again, and
  forgotten at the hub if you forget it), or while a forget for it is
  waiting. After the memory is deleted the record stays until a push has
  dealt with that memory's queue entry (for a memory deleted while hub sync
  was disabled, a push after the next `rein hub enable`). `rein hub enable
  --reset` removes all of them. It never prints
  the token or the rest of the URL.
- `rein hub push [--dry-run] [--limit N]` sends what is pending and prints a
  report. See "Push results" below for the results and the exit code. A push
  whose last reconciliation is more than 24 hours back reconciles first (see
  "The daily reconciliation"); `--dry-run` never does, so right before such a
  push it can report less than the push then sends.

Unless you pass `--no-push-after-gc`, every `rein gc` run from the command line
is followed by a push of at most 500 items, and the output of that `rein gc`
gains the push's result word: a line `Hub push: <result>` in its text, and
the field `hub_push` in the JSON form of its result. A push that fails there does not change anything
else `rein gc` reports, nor its exit code, and whatever was not sent stays
pending. It logs one warning, `hub push after gc did not complete`, with the
result word; when the hub or the network stopped the push there is a second
warning from the push itself, `hub push stopped`, with the same word. A request
the hub refused and that is resent item by item, an entry skipped because
it could not be read locally, a queue entry whose list of replaced memories
could not be read (`hub outbox entry held an unreadable supersedes list; read
as empty and reset`), and a revision counter that had to be repaired
each log a warning of their own, and so does a daily reconciliation that
failed (`hub outbox reconciliation failed; the push goes on without it`). A
repair that could not mark what the hub
holds for another upload logs one more, `hub rev counter was repaired, but
what the hub holds could not be marked for another upload`, and that line
comes before the repair's own (see "Revisions"). A push may also log `hub push
could not put the synchronous setting back after a commit` or `hub push could
not put the synchronous setting back after a failed write`: the database
connection of that push then stays in its slower, fully synced mode. The
first says that the write before a request was committed all the same, the
second that this write failed. None of them
contains the URL, the token, a memory id or memory text. `rein doctor` has a `hub_sync`
check.

**The token.** The hub identifies the device by the bearer token in
`REIN_HUB_TOKEN`. Store it with `rein keys set REIN_HUB_TOKEN` (or set it in
the process environment, which wins). Once it is set, `rein keys list` and
`rein providers status` show it masked; the GUI cannot reveal it. While it is
not set it is not listed anywhere — `rein hub status` and `rein doctor` say
when an enabled hub is missing its token. `rein hub push --dry-run` checks the
setup without sending anything. The token is never sent through a proxy when
the hub is on this machine: `localhost`, an address in `127.0.0.0/8`, `::1`, or
an IPv4-mapped form such as `::ffff:127.0.0.1` (one trailing dot is ignored).
Other spellings of those addresses (`127.1`, `0x7f.0.0.1`, `2130706433`) count
as the address they are; `foo.localhost` and `localhost.evil.example` are
other machines' names. A hub given as `localhost` is always connected to at
`127.0.0.1` or `::1`, whatever the system's name resolution says.
The same test decides where plain `http://` is accepted without
`--allow-http`; `0.0.0.0` is not a loopback address.

**What is uploaded.** A memory is eligible for upload when it is live (not
superseded, not deprecated) and at least one of these holds: it is long-term;
the device has a record of it at the hub (the hub holds it, may hold it, or
held it until the device withdrew it); it replaces other memories (its
successor role was recorded when it superseded, merged or outlived them). That
role is recorded whenever the memory it replaces, or the deleted memory it
outlives, would itself be eligible apart from being live: it is long-term, or
the device has a record of it at the hub (also when that record says
"withdrawn"), or it replaces other memories in turn. So
a memory that was at the hub once, was taken out because it stopped being
live, and is live again goes back, whatever its layer: a memory whose
successor you deleted or forgot, or a deprecated memory made active again.
This rests on the device's record of that memory, which `rein hub enable
--reset` drops.
An eligible memory is sent when the hub does not hold exactly its current
content (a memory that was withdrawn is always sent), or when it replaces a
memory the hub holds or may hold. For each memory sent: the memory
text, topic, summary, keywords, importance, layer, source, and created/updated
times; and for each contributor its agent label, its project identifier
(derived from a git remote or a directory name), and its first-seen and
last-seen times. Short-term memories that replace nothing and of which the
device has no record at the hub, vectors and the internal `agent:` keywords
are not uploaded. When
you delete a memory the hub holds or may hold, the next push withdraws it
there, with one exception: a deleted memory that a live memory replaces (the
sources of a consolidation, or a memory you deleted whose predecessor became
live again) sends nothing of its own and is removed at the hub by the upload
of that live memory, for which it waits (see "A replaced memory and its
successor"). When you forget a memory, the next push tells the hub to forget
it; a forget never waits.

**"May hold".** A request can reach the hub without the device ever seeing the
answer (a timeout, a broken answer, the process being killed). So before a
memory is put on the wire the device records that the hub may hold it. Until
that record is replaced, a forget, a delete or a replacement of that memory is
still sent to the hub, and an unchanged memory is simply sent again.

- *What leaves the record behind when it was sent and not acknowledged
  (unanswered, rejected or answered with `stale`):* an upload (for the
  memory itself and for every memory it replaces that the hub held), and the
  withdrawal of a memory whose row still exists locally (superseded or
  deprecated; it can become live again and is then sent again).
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
- *How a memory leaves "may hold":* a later item for that same memory is
  acknowledged (an upload, a withdrawal or a forget); or the upload of the
  memory that replaces it is acknowledged (unless the memory was already
  "may hold" before that upload was built, or the hub reports that it did not
  remove it: then it stays until an item of its own is acknowledged); or the
  item it was recorded for was never sent after all, in
  which case the record is put back to what it was (with one exception after
  a repair of the revision counter, see "Revisions"); or `rein hub enable
  --reset`.

The record is forced to disk before each request leaves, so that a power
failure right after the hub applied a request cannot make the device forget
that the hub may hold something. This costs one disk sync per request. It is
as strong as the operating system's `fsync`; on macOS that does not include the
drive's own write cache.

**Before a request leaves.** Nothing you forgot or deleted is uploaded if it
can still be stopped. An item is built only for the request that is being
filled, never while an earlier request is still in flight. And immediately
before each request is sent, every item in it is checked against the database
once more: an item whose memory was edited, deleted, forgotten or replaced
since it was built is taken out of the request and handled by a later push
with the memory's state as it is then (so an edit goes out with the new text,
and a forget is sent only if the hub holds or may hold the memory). A
withdrawal is also taken out when, at that moment, a live memory names the
withdrawn one as replaced: the old memory then waits for that successor's
upload instead (see "A replaced memory and its successor"). A forget is never
taken out for that reason. What
remains is the time from the end of that check until the request has been
sent: the request is put together and the connection to the hub is made after
the check, and a forget or delete committed in that time, not only one made
while the request is already on the wire, does not stop that request. The hub
then receives the upload, and the forget or withdrawal with the next push. One more case: after `rein
hub disable`, a push that is still running notices deletions but not edits, so
it can still send a memory with the text it had just before such an edit.

**A replaced memory and its successor.** A memory that was replaced is removed
at the hub by the upload of its successor, which names it: the old text goes
and the new one arrives in one step. Until then the replaced memory waits. It
waits for as long as its successor is live and still has something to upload,
whatever happens to that upload in the meantime: rejected, unanswered,
answered with `stale`, taken out of its request by the check before sending,
or not reached before the push stopped or hit its item limit.

A damaged queue entry of the successor: its list of replaced memories is read
item by item, so a list that also holds things that are not memory ids is read
for the ids it holds, and the upload goes on as usual. A value that cannot be
read as a list (it is not text, not valid text, not a list, or a list the
reader refuses as a whole, such as one holding a number out of range) is read
as an empty list, everywhere: it is not an error and is not counted in
`errors`, the push writes an empty list in its place and logs one warning,
and the successor is handled like any memory that replaces nothing. A
long-term successor is uploaded; a short-term one of which the device has no
record at the hub is not. The old memory does not wait for it and is
withdrawn by an item of its own. What still both keeps the old memory waiting
and is counted in `errors` is a successor whose entry is intact and whose
memory cannot be read from the database (a damaged row): it is skipped by
every push, and the old memory waits until the row can be read or the
successor stops being live.

The reason is that the alternative is worse. Withdrawing the old memory while
the new one has not been accepted would leave the hub with neither; an older
statement of the same fact is better than none. The consequence: when the hub
keeps refusing a successor (for example because it is too large), the hub
keeps the older version until the successor is accepted or stops being live. `rein hub push` and `rein hub push
--dry-run` report such memories as `deferred`; `rein hub status` counts them
among the pending items. The two reports give the same `deferred` only when
no successor that something waits for is accepted in that push: a real push
looks at the waiting memories once more after it has settled something and
reports only those still waiting, while a dry run settles nothing and reports
all of them.

The wait ends as soon as no live memory with something still to upload names
the old one. That happens in two ways. The successor's upload is settled:
normally it is accepted, and the old memory is gone from the hub in the same
step. Or the successor stops being live: a
memory that is not live is never uploaded, so nothing waits for it. If you
deleted or forgot the successor, what happens to a memory it had replaced
depends on what is left of that memory. When its row still exists and the
successor was the live end of its chain, the memory is live again: it stays
at the hub in its own right, or is uploaded again when the hub no longer
holds it. The sources of a consolidation are gone, so nothing comes back, and
those the hub holds are withdrawn. And when the deleted memory was in the
middle of a chain, the memories before it are attached to the one after it
and stay replaced. If the successor was deprecated or replaced
in turn, the old memory is withdrawn by an item of its own, unless a newer
live successor names it.
In a chain of replacements the older memories wait for the live one at the
end only. A memory you forgot never waits: its forget is sent at once. The
same holds for a queue entry that is marked as forgotten while its memory
still exists and is not live (`rein forget` never leaves that behind; it
deletes the memory in the same step): when the hub holds or may hold it, the
hub is sent a withdrawal for it, not a forget, and that withdrawal is neither made to wait nor taken out of
its request because a live memory names the old one.

Which memories are named by a live successor is worked out at most once
while a push walks the queue (the first time it matters) and once more when
the push looks at the waiting ones again. What another rein process changes
after that is handled as follows. A memory that stops being named (its
successor was deprecated, deleted or replaced while the push is running) may
still be left waiting by that push; it is picked up when the push looks at
the waiting ones again, or by the next push. A memory that comes to be named
after the push worked this out (it was replaced meanwhile) may already have a
withdrawal prepared for it: the check before each request works out the named
memories once more for every request that holds a withdrawal it could take
out (one whose queue entry is not marked as forgotten), and takes such
a withdrawal out. A dry run sends nothing and has no such check; it can count
a withdrawal that a real push would not send.

A hub can accept the successor and still keep the old memory: it removes a
replaced memory only when the successor's `rev` is above the last one it
applied for that memory (see "What the hub must do"), which can fail after
the device's revision counter was repaired. The hub then says so in its
answer. The device does not treat the old memory as removed: it records it
as "may hold" and sends a withdrawal for that memory itself with the next
push (if the successor was changed again while its upload was under way, the
old memory first waits for the successor's next upload, as before). If the
hub answers the withdrawal with `stale`, the counter is raised to the
hub's value and the withdrawal after that is accepted. Until then the hub
holds both versions.

**Forgetting.** `rein forget` (and `rein_forget`, `DELETE /api/memories/{id}`)
records the forget and deletes the memory in one database transaction, so a
push running at the same moment sees both or neither. Once hub sync has been
enabled on the database, a forget whose record cannot be written fails as a
whole: the command reports the error, nothing is deleted, and you can run it
again. (Deleting the memory without the record would tell the hub only to
withdraw it.) On a database that never enabled hub sync there is no record to
write and nothing of this can fail a forget. If an item for that
memory has already passed the check before its request at that moment (its
upload, or the withdrawal of a memory that was no longer live), the hub
receives that item first and the forget with the next push. Whenever the device has a record that the hub
holds, may hold or once held the memory, the forget is sent, and it is sent
again by every push until the hub acknowledges it. Forgetting an id whose
memory is already gone still reports "not found", and the hub is still told to
forget it under the same condition.

**Revisions.** Every item carries a `rev`: the larger of the last one plus one
and the current time in milliseconds. It never goes down and never restarts.
A stored counter that cannot be read (damaged by hand or by a faulty disk)
repairs itself: the next item takes the current time as its `rev`, the counter
continues from there, and a warning `hub rev counter could not be read and was
set from the clock` is logged. The device then no longer knows how high the
counter had been, so the new values can be below ones the hub has already
applied. Nothing on the device can tell; only the hub's `stale` answers can,
and the hub only answers what it is sent. So the repair also records every
memory the hub holds as "may hold" and puts all of them in the queue. Each is
then looked at again like anything else in the queue: a live memory is
uploaded; a memory you forgot is forgotten at the hub; a memory that is no
longer live and that no live memory names as replaced is withdrawn; and one
that a live memory names as replaced sends nothing of its own and waits for
that memory's upload, which names it. Wherever the hub is ahead it answers
`stale` with its own `rev`, which raises the counter as described below. The
push in which the repair happens sends nothing of their own for these
memories; the following pushes do, and an item answered `stale` goes out
again in the push after. A memory that this push had already recorded as "may
hold" for an item of its own is not among them: that item still goes out,
and if it is taken out of its request after all, the record is not put back
to what it was, the memory stays "may hold" and is looked at again by a later
push. If the repair cannot queue the memories, it still
repairs the counter and logs another warning, `hub rev counter was repaired,
but what the hub holds could not be marked for another upload`, which is
written before the first one. (Both lines are written while the repair is
being made. In the rare case that the surrounding database write then fails,
the repair is undone with it although the lines are in the log; the next
item repairs the counter again and logs them again.) `rein hub
enable --hub <url> --reset` then uploads everything again (at the price
described for `--reset` above: removals still waiting are dropped). If
you restore the database from a backup, the restored copy keeps drawing above
what was used after the backup was taken, but only as long as the counter had
been following the clock. It does not hold when the original's counter was
ahead of the clock: after a `stale` answer raised it, after the clock stepped
backwards, or after more than one item per millisecond was sent. The restored
copy can then send an item with a `rev` the hub has already applied. The hub
answers such an item with `stale`, which raises the counter, and the next push
sends the item again with a higher `rev`: that answer is what heals the rest.
(A hub's `stale` answer is believed only so far: one answer raises the counter
by at most 2^40 above the larger of the counter and the clock.) The restored
record of what the hub holds, however, is as old as the backup. Run `rein hub enable
--hub <url> --reset` after restoring a backup, so that everything is uploaded
again; without it a memory the hub dropped since the backup is not sent again.
Even then, the device can only withdraw or forget at the hub what it has a
record of sending: a memory first uploaded after the backup, and not uploaded
again by the reset, stays at the hub when you later delete or forget it on the
restored database. Remove such memories on the hub itself. For the same reason
`--reset` against the hub you were already using leaves at that hub whatever
the device no longer uploads (memories deleted since, and short-term
successors).

**Push results.** `rein hub push` exits with 0 for `ok`, `busy` (another push
is running) and `dry_run`. Every other result exits with 1:

| Result | Meaning |
|---|---|
| `ok` | The push ran to its end, and either the hub accepted at least one item or there was nothing to send. Items may still be pending: see the counts. |
| `not_accepted` | The push ran to its end and sent at least one item, and the hub accepted none of them: it answered with an empty result list, or every item was `stale`, `rejected` or unanswered. Everything stays pending. |
| `partial` | It ran to its end, but some entries could not be read locally and were skipped (`errors`). What happens to the memories such an entry replaces is described under "A replaced memory and its successor". (If nothing that was sent was accepted either, the result is `not_accepted`.) |
| `unauthorized` | The token is missing, cannot be sent as a header, or the hub answered 401 / 403. The push stopped. |
| `unreachable` | No connection, a timeout, or the hub answered 408, 429 or 5xx. The push stopped. |
| `protocol` | The URL does not behave like a hub's push endpoint: a redirect, 404 or 405; a success answer that is not a push answer; or a request and its first item alone refused with the same status. The push stopped. |
| `config` | The recorded hub URL is not usable. |
| `wrong_database` | This is not the database file hub sync was enabled for. |
| `lock_error` | The push lock next to the database could not be taken. |
| `disabled` | Hub sync is off. |

`rein hub status` and `rein doctor` can also show `error` as the last result: a
push that failed on the local database. `rein doctor` warns on every last
result other than `ok`, and the push after `rein gc` logs its warning for
every result other than `ok`; both include `not_accepted`.

The counts in the report: `upserted`, `withdrawn`, `forgotten` and `unchanged`
are what the hub accepted. The others stay pending and are retried by later
pushes, behind everything else that is waiting: `rejected` (the hub refused the
item, or refused a request that held only it), `stale` (the hub says it already
has a newer revision of the item; the device raises its revision counter to the
one the hub reports and sends the item again), `unanswered` (the item was sent
and the answer did not cover it), `errors` (skipped locally) and `deferred`
(a replaced memory waiting for its successor's upload). An item that was
taken out of its request by the check before sending is in none of the
counts; it is still pending.

**What the hub must do.** The device cannot enforce this; it is a requirement
on the hub, and the guarantees above hold only with a hub that meets it. A
request can arrive late or twice. The hub must therefore ignore every item
whose `rev` is not above the last `rev` it applied for that device and memory
id, and it must keep that last `rev` per device and memory id after it has
removed the memory. And when an upload names memories it replaces, the hub
must remove such a memory only if the upload's `rev` is above the last `rev`
it applied for that memory, and then record the upload's `rev` as the last one
applied for it. When it stores an upload without removing a memory the upload
names, for that reason, it must list that memory in the item's result
(`not_removed`): the device takes every named memory that is not listed there
for removed and never mentions it again. Otherwise a delayed upload of a
successor can remove a memory that was uploaded again in the meantime, or the
hub keeps a replaced memory next to its successor for good.

**What enable marks.** Every `rein hub enable` reconciles, that is, it marks
for another look: every
live long-term memory; every memory the hub holds, may hold or was told to
withdraw (this is what finds deletions, replacements and edits made while hub
sync was disabled); and, for every long-term memory that was replaced, the
live memory at the end of its chain of replacements, so a short-term successor
of a long-term memory is uploaded even when the replacement happened before
hub sync was ever enabled. One thing cannot be recovered: when memories were
merged into a new one by consolidation before hub sync was ever enabled, the
sources are gone and nothing records which memory replaced them, so a
short-term result of such a consolidation is not uploaded until it becomes
long-term.

**The daily reconciliation.** The same marking runs by itself, as a safety
net: a real push (`rein hub push`, or the push after `rein gc`; not
`--dry-run`) whose last reconciliation is more than 24 hours back, or that
finds none recorded, starts by marking exactly what `rein hub enable` marks,
and records the time. It does so once it holds the push lock, so a push that
ends before that (`disabled`, `wrong_database`, `config`, a missing token,
`busy`, `lock_error`) does not reconcile. `rein hub enable` records the time too, so the first
push after it does not repeat the marking. The interval is fixed. Nothing is
reset and the device's record of what the hub holds is not changed. What
`rein hub enable` would find is then found without running it again: by the
first push that runs more than a day after the last reconciliation, while hub
sync is enabled. What an enable would not find is not found this way either
(see "Known limits").

The reconciliation sends nothing by itself. It costs one pass over the
long-term memories and over the device's record of the hub: each is put in the
queue, and the push then looks at each like at anything else in the queue. A
memory the hub holds with its current content, and that replaces nothing the
hub holds, needs nothing and is taken out of the queue again without a
request, as far as that push gets: one that reaches `--limit` (or the 500
items after `rein gc`) or is stopped leaves the rest of the marked memories
pending, and later pushes go through them. Only the marked memories that turn
out to need an item are sent,
and only they count against `--limit` and against the 500 items of the push
after `rein gc`. The marking and the recorded time are one database
transaction. If it fails, nothing is marked, the time is not recorded, one
warning is logged, the push goes on with what was already pending, and the
next push tries again. A recorded time that cannot be read, or that lies in
the future (the clock was set back), counts as none.

**Known limits.** A memory that the hub held and that is live again is
uploaded again as long as the device still has its record of it (see "What is
uploaded"). And a memory hands its place at the hub on when it is replaced or
deleted, also while the device's record of it says "withdrawn". That closes
two cases this section used to list: a short-term memory that was replaced
before it was ever uploaded, by a successor that was uploaded, withdrawn and
then deleted or forgotten, is now uploaded when it is live again; and a
short-term memory that replaces a withdrawn memory which had become live again
and had not been uploaded again yet is now uploaded.

What is left are live short-term memories of which the device has no record
at the hub and whose queue entry does not say that they replace anything. The
device then holds a live statement of a fact that was once at the hub, and the
hub holds none. These lead there:

- A short-term successor that was deprecated before anything was sent for it.
  Its entry is settled and the record of what it replaced goes with it; the
  memories it had replaced are withdrawn on their own. Made active again, it
  is live but not uploaded. (rein has no command that makes a deprecated
  memory active again; whether one of its internal rewrites can do so was not
  established.)
- A short-term successor whose list of replaced memories could not be read
  (see "A replaced memory and its successor").
- After `rein hub enable --reset`, which drops the device's record of the hub:
  a short-term memory that was withdrawn before the reset and becomes live
  after it, and a short-term memory that takes the place of a memory whose
  "withdrawn" record the reset dropped.

The daily reconciliation, like `rein hub enable`, finds such a memory in one
way only: as the live end of the chain of replacements of a long-term memory
that was replaced and whose row still exists on this device. Then it is
uploaded by the first push that reconciles: the first one that runs more than
24 hours after the last reconciliation. When no such long-term memory exists (the replaced memory
was short-term itself, or the long-term one has since been deleted, pruned or
forgotten), neither finds it, and it stays off the hub until it becomes
long-term. The reconciliation does not follow a chain from a short-term
memory, nor from a memory that is only in the device's record of the hub.

**If you never enable it.** Nothing is recorded for upload: the outbox stays
empty, no key is listed and no file is created. Once `rein hub enable` has run,
supersedes, merges and forgets are noted even while hub sync is disabled, so
the next enable can tell the hub about them.

**Before you upgrade.** This version moves the database to schema version 6
on first open, whether or not you enable hub sync. A database opened once by
this version can no longer be opened by rein 1.5.x, so keep a copy of
`~/.rein/memories.db` from before the upgrade if you may want to go back.
After upgrading, restart every running rein process (`rein serve`, the GUI and
proxy services, every agent's stdio MCP server, queue workers): an older
process left running cannot open the upgraded database and drops fields from
queue lines it rewrites. Hub sync is enabled per database file: a copy of the
database at another path does not push until `rein hub enable` is run on it.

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

v1.6.0 moves the database to schema version 6 (version 5 adds the
`memory_provenance` table, version 6 the hub outbox tables); the config schema
version is unchanged. The same guard applies: rein 1.5.x refuses a version-6
database. See [Hub Sync](#hub-sync).
