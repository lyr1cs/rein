# Security

Rein is designed as a local-first memory system. It can expose HTTP, GUI, and
proxy surfaces when operators choose to run them, but the storage and security
model assume a single-user local deployment by default.

## Local-First Boundary

The primary data boundary is the local SQLite store and its side indexes. Rein
does not require a hosted Rein service, multi-tenant cloud account, or sync
backend to operate.

Remote providers are optional and feature-specific:

- Google Gemini can be used for embeddings and LLM tasks when `GEMINI_API_KEY`
  is configured.
- OMLX-compatible local endpoints can replace remote LLM or embedding calls for
  supported paths.
- Supermemory is only used when configured with `SUPERMEMORY_CC_API_KEY`.

If no remote provider is configured for a feature, Rein either falls back to
local rules where implemented or reports that the feature is unavailable.

## Auth And Sessions

Stdio MCP runs over a local process transport and does not use bearer tokens.
HTTP/SSE, GUI API routes, and Docker deployments use `REIN_HTTP_TOKEN`.

HTTP clients authenticate with:

```http
Authorization: Bearer <token>
```

The GUI can serve its static shell so a browser can bootstrap and show a token
input flow. API routes remain token-protected. The session clear route is
narrowly exempted so a browser can recover from a stale token cookie.

Under `[server].auth = "oauth"` the same `REIN_HTTP_TOKEN` is the **owner
approval credential**, not a client token: `POST /api/session` with
`Authorization: Bearer <token>` (the GUI's Settings → Apply Token) sets the
`rein_oauth_owner` cookie, and owner-only routes — the Connectors page,
approving or revoking connector grants — require that cookie or bearer. The
static token is rejected on `/mcp` under `oauth`; connectors authenticate
with the OAuth grants issued after the owner approves them. Startup refuses
`oauth` and `bearer_required` without `REIN_HTTP_TOKEN` set.

Under `[server].auth = "public"` with `public_url` / `allowed_hosts`
configured, the loopback exemption applies to no request, so every REST write
(`POST` / `PUT` / `DELETE` under `/api/*`, GUI feedback included) is refused
with 403 while reads stay open. That is the intended read-only posture for a
tunnel; choose `oauth` or `bearer_required` when the GUI must write.

Proxy clients authenticate with:

```http
x-rein-token: <token>
```

Use `REIN_PROXY_TOKEN` for proxy clients. Proxy startup also accepts
`REIN_HTTP_TOKEN` as a fallback, but separate tokens are easier to rotate and
audit.

## Default-Deny Loopback

Unauthenticated loopback access is disabled by default for both the HTTP server
and proxy. To run without tokens on loopback, an operator must explicitly set
one of these local-only options:

```toml
[server]
auth = "loopback_only"   # strict local-only HTTP/SSE
# OR auth = "public"     # if non-discoverable tunnel hostname will route
                         # claude.ai connector reads through the bind

[proxy]
auth = "public"          # unauthenticated proxy; honored on loopback binds only
```

The `[server].auth` policy values are `"loopback_only"`, `"public"`,
`"bearer_required"`, and `"oauth"`. **v0.35.0 removed the legacy
`[server].allow_unauthenticated_loopback` bool.** Configs that still carry
it are handled by a load-time migration:

- bool true + loopback bind + no token → translated to `auth = "public"`.
- bool true + any bind + `REIN_HTTP_TOKEN` set → translated to
  `auth = "bearer_required"` (token auth always won over the bool at
  runtime; the migration preserves that).
- bool true + non-loopback bind + no token → the bool is stripped and a
  deprecation WARN is logged; `[server].auth` stays unset so stdio / CLI /
  `rein doctor` keep working. HTTP/SSE startup (`rein serve --sse`) then
  refuses with an explicit error pointing at `[server].auth` so the
  operator picks a policy.
- bool false (the old default) → silently stripped.

In every migration branch a one-time WARN is logged so the operator removes
the legacy key from their config.

**v1.2.0 applied the same treatment to the proxy surface**: the legacy
`[proxy].allow_unauthenticated_loopback` bool was removed in favor of an
explicit `[proxy].auth` policy (`"bearer_required"` or `"public"`). The
load-time migration mirrors the server mapping (token set →
`"bearer_required"`; loopback bind + no token → `"public"`; non-loopback +
no token → stripped with a WARN, and `rein proxy on` refuses to start until
a token or policy is set). `"public"` is honored only on loopback binds —
the proxy fronts provider credentials, so an unauthenticated non-loopback
listener is never inferred.

This opt-in only applies to loopback binds such as `127.0.0.1`, `localhost`, or
`::1`. Wildcard HTTP binds require a token or explicit host allowlist. Docker's
default command refuses to start without `REIN_HTTP_TOKEN`.

## Host And Origin Guard

The HTTP server and proxy validate Host and browser mutation context to reduce
DNS-rebinding and cross-origin mutation risk.

For HTTP/SSE:

- Specific binds derive their allowed host from the bind address.
- Wildcard binds require `REIN_HTTP_TOKEN` or `[server].allowed_hosts`.
- Browser-originating mutation requests are checked against Host/Origin rules.

For the proxy:

- Token-protected listeners accept authenticated clients.
- Unauthenticated loopback mode relies on Host/Origin guarding as the local
  DNS-rebinding defense.
- Path traversal segments are rejected before provider routing.

Tokens should be high entropy, kept out of shell history where practical, and
rotated when shared with another process or host.

## Record-Only Proxy

The proxy is a transparent recording surface. It forwards LLM API traffic to
the configured upstream and records eligible artifacts or text for later memory
extraction. It does not rewrite prompts, inject recalled memories, alter model
selection, or change upstream responses.

Extraction is policy-gated by route and configuration. First-party helper or
artifact routes can be mirrored without structured extraction. Queued extraction
work is handled by the same local worker and store model as hook ingestion.

## LLM Opt-In And Prompt Caps

LLM-backed features are explicit configuration choices. Examples include query
expansion, LLM reranking, intelligent merge verdicts, recall synthesis, concept
summary refresh, cold archival summaries, runtime LLM judge, and nightly judge
calibration.

Important defaults and controls:

- ARS synthesis and summary capabilities are gated by `[ars]` flags.
- Runtime judge behavior is gated by `[ars.llm_judge].enabled` and per-surface
  flags.
- Intelligent merge is gated by `[intelligent_merge].enabled`.
- Existing-memory injection into extraction prompts is opt-in through
  `[extract].inject_existing_context`.
- LLM consumers resolve provider, model, endpoint, API-key env var, and prompt
  cap through their own section, inherited `[llm]` defaults, or legacy section
  defaults.
- Prompt builders apply `max_input_chars` caps and route-specific truncation so
  large stores or long queries do not become unbounded LLM inputs.

Set providers to `none`, omit API keys, or keep feature flags disabled when a
deployment must avoid remote LLM calls.

### Key storage and the reveal endpoint

- `~/.rein/secrets.env` must be mode `600`; rein refuses to load a key file
  readable by group or others and `rein doctor` reports it as `secrets_file`
  FAIL.
- No CLI, REST or GUI surface prints a key unmasked except
  `POST /api/providers/reveal`, which requires the mutation marker **and** the
  owner credential (`REIN_HTTP_TOKEN` as header, bearer or the `/api` session
  cookie), answers with `Cache-Control: no-store`, and logs only the credential
  id. Under `[server].auth = "public"` there is no owner credential, so reveal
  is unavailable. The GUI keeps a revealed value in memory only and hides it
  again after 60 seconds or when the page is left.
- Probe requests carry the configured key to the configured endpoint only;
  error strings never include response bodies.

## Hub Device Tokens

A database made a hub (`rein hub server enable`) receives pushes from devices
at `POST /api/sync/push`. See "Running A Hub" in
[Operations](06-operations.md#running-a-hub).

- Each device has one static token, made by `rein hub device add` from 32
  random bytes and printed once, in this form (an invented example):
  `rhd_EXAMPLE-not-a-real-token-000000000000000000`. The hub stores only its
  SHA-256 and compares hashes in constant time; the token is in no table, log
  line or error.
- The token is accepted only in the `Authorization: Bearer` header, and only
  for the push route. It does not open any other `/api/*` route, `/mcp` or the
  GUI. Conversely the owner token, an OAuth bearer, a loopback peer and the
  `public` policy do not open the push route. The device is the one the token
  names; nothing in the request body can change it.
- A hub is served only under `[server].auth = "bearer_required"` or
  `"oauth"`. On a hub database the HTTP server refuses to start under
  `"loopback_only"` or `"public"`, and `rein doctor` reports such a
  configuration as a failure: both trust a caller by where it connects from,
  and behind a TLS proxy or tunnel on the same host every remote caller
  connects from loopback. The check runs at server start; a database that is
  made a hub while a server under one of the two policies is running stays
  served by it until that server is restarted.
- A request is applied item by item, and each item only while its device has
  a row that is not revoked. A revoke therefore counts from the next item of a
  request that is already being applied, and a purge after it is not undone by
  that request.
- There is no token rotation and no expiry. To replace a token: revoke the
  device on the hub, add a new one (a new name and a new device id), set the
  new token on the device, run `rein hub enable --hub <url> --reset` there
  and push, then `rein hub device purge <old name>` on the hub. Until the
  purge the old device id's uploads stay behind their memories and no forget
  or edit from the device reaches them (the ordered steps are under "Network
  and tokens" in the manual section above). Revocation counts from the next
  request; nothing is cached.
- Failed pushes are not locked out or rate limited; the 256-bit token is the
  defence. They are logged as one warning per peer and ten minutes, with a
  count and no token; refusals from more peers than are counted one by one
  (4096) are counted together and reported once per ten minutes.
- What an anonymous caller can make the hub do is bounded:
  - a push without something of a token's form is refused without the
    database being opened; a token is looked up through a read-only
    connection off the serving threads, at most eight at once, and further
    pushes are answered 503 meanwhile;
  - the server has a bounded number of connections open at a time, taken from
    the process's open-file limit after the server has raised the soft limit
    to the hard one (on macOS to `kern.maxfilesperproc` at most). The first
    128 further clients (currently) wait, connected, in the listener's queue (fewer
    where the system's own bound is lower); a connect beyond that fails on
    macOS (the connection is reset) and waits unanswered on Linux; the
    server logs one warning per ten minutes with how often every connection
    was in use; a connection
    that sends no complete request head within 30 seconds is closed, an idle
    HTTP/1 connection after 100 seconds, an HTTP/2 connection whose peer does
    not answer a ping within 30 seconds, and a body that does not arrive
    within 60 seconds is answered 408 (`DELETE /api/session`, the one `/api`
    route every policy lets anyone reach, reads no body);
  - an HTTP/2 client that keeps answering pings keeps its connection, and an
    open connection is a slot of that bound: a caller who can reach the port
    can hold slots for as long as it stays connected. The bound keeps
    connections that have one request in flight each from using up the
    process's descriptors (what it does not count is in the next items); it
    does not keep such a caller from crowding others out. Put the hub
    behind a proxy that limits connections per client if that matters;
  - the bound counts one database connection per connection, and an HTTP/2
    connection (rein speaks HTTP/2 only to a client that starts with it in
    cleartext) can have many requests in flight. A device token cannot use
    that: a device has one push applied at a time, and the token lookups
    are the eight above. Under `"bearer_required"` a caller without the
    owner token opens nothing beyond such a lookup, on any route. Under
    `"oauth"` the OAuth endpoints (`/oauth/register`, `/oauth/authorize`,
    `/oauth/token`, `/oauth/revoke`) open a database connection for any
    caller, and so does the check of every bearer that is not among those
    the server verified in the last 30 seconds (one that is not valid is
    looked up each time it is sent), each for the length of one
    synchronous call, so at most one per worker thread of the server at a
    time whatever the number of requests in flight. That call opens four
    files (the database, its write-ahead log, its shared-memory file and
    `<database>.migrate.lock`) and waits for the lock on the last one,
    which another open holds while it checks or migrates the schema; it
    waits for nothing else. These opens are bounded by the number of
    worker threads only: they are not part of what the connection bound
    reserves. Beyond that, the callers who can have more database
    connections open than the bound counted, by many requests at once on
    one HTTP/2 connection, are the owner and a client the owner approved.
    When the process does run out of file descriptors, requests are
    answered with errors until others end, and a request with a valid
    OAuth bearer can be answered 401, because the bearer could not be
    looked up;
  - under `"oauth"` with rein's port reachable directly (no proxy that
    speaks HTTP/1.1 to rein in front of it), memory is not bounded by
    rein either. A caller without any credential can start HTTP/2 in
    cleartext and open many streams on one connection (rein sets no
    stream limit of its own; the default of the HTTP library applies),
    and each request in flight to `/oauth/register`, `/oauth/token` or
    `/oauth/revoke` may hold a body of up to 1 MiB (the default;
    `REIN_REST_MAX_BODY_BYTES` changes it) for up to the 60 seconds a body
    is given. The connection bound counts connections, not streams. The
    remedy is a reverse proxy in front that speaks HTTP/1.1 to rein
    ([Recipe F](02b-remote-mcp-deployment.md#recipe-f-a-reverse-proxy-in-front-of-a-hub)),
    or `"bearer_required"`, under which those endpoints do not exist. The table of all limits is under
    [HTTP timeouts and the connection limit](02b-remote-mcp-deployment.md#http-timeouts-and-the-connection-limit).
- What an enrolled device can make the hub do: one push per device is applied
  at a time, and at most as many as the machine has cores (two at least) over
  all devices; a request holds at most 16384 items and 1 MiB. Within that a
  device can write any number of upload records and removal records: every
  id an upload names in `supersedes`, and every id it withdraws or forgets,
  leaves a record even when the hub never held that id, and only the size of
  the body bounds how many one request names. The hub does not limit them.
  The remedy for a device that does this is `rein hub device revoke` and
  `rein hub device purge`, which removes its records of both kinds.
- The hub's vector backfill sends the text of its memories to the embedding
  provider its configuration names (Gemini by default once a key is set), at
  server start and at `rein gc`. `[embedding] provider = "none"` stops that
  and nothing else: a recall on the hub still sends the text of the query to
  the query-expansion provider (Gemini by default once a key is set; `[query_expansion]
  provider = "none"` stops it) and, when `SUPERMEMORY_CC_API_KEY` is set, to
  Supermemory (`[sync] supermemory_enabled = false` stops it). Memory text
  goes to a model only through what is off by default (the LLM reranker,
  recall synthesis, concept summaries, the judge) and through the operator
  command `rein intelligent-merge-try`.
- The memory of a group of uploads takes topic, summary, source and creation
  time from the upload with the earliest creation time, which the device
  states and the hub cannot check. Any enrolled device that holds a text can
  therefore make its upload the one these come from. A hub's devices are all
  its operator's.
- `rein hub server disable --purge` removes every upload record, removal
  records included, and every derived memory, without asking and without a
  way back.
- The text output of `rein hub origin` and `rein hub device list` escapes
  control characters and characters that hide or reorder text in what a
  device supplied. The general commands do not: `rein recall`, `rein recent`,
  `rein topics`, `rein timeline`, `rein concept-history`, `rein canonicals`,
  `rein evidence`, `rein intelligent-merge-try` and `rein export` to the
  terminal print a memory's topic, summary, content, keywords and agent
  labels as they are stored, and on a hub those came from a device. Text
  with terminal control sequences in it acts on the terminal that shows it.
  Use `--json` where a command has it, or the GUI, to look at a hub's
  memories from a device you do not trust.
- Run the hub behind TLS and list its public host name in
  `[server].allowed_hosts`. Without TLS the token and all memory text are
  readable on the path.
- A hub database is dedicated to the hub: ordinary writes of memories are
  refused on it, so nothing but device uploads can put text there.
- What a forget removes from a hub and what it cannot remove (the vector's
  bytes in the HNSW file until a rebuild, a cached vector keyed by a text
  hash, identical text from another device, backups and file system remnants,
  and the text in the write-ahead log and the Tantivy files while the scrub
  is still recorded as to do) is listed in the manual section above. Forget is per device. An operator's
  `rein hub upload forget` does not tell the device: the upload comes back
  with the device's next change to the memory, including a new contributor.

## AGPL Network-Use Notice

Rein is licensed under AGPL-3.0-or-later. If you modify Rein and let users
interact with the modified program over a network, the AGPL network-use clause
requires you to offer those users the corresponding source code for your
modified version. This is a license compliance note, not legal advice.
