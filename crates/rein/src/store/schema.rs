// ============================================================================
// v0.31 candidate — pending Codex audit before commit (Agent F4 / A-H2).
// Audit finding: `migrate_oauth_tables` ran a serial CREATE / probe / ALTER /
// UPDATE / COUNT on every `open_store()` call, scaling per-open work linearly
// with grant table size.  Compounded with A-H3 (`verify_bearer` opening a
// fresh store per request) this produced a perf cliff under claude.ai polling
// load.  This patch routes the OAuth migration through `oauth_schema_version`
// (stored in the `schema_migrations` table) so steady-state opens skip the
// migration after the first run.  See `reviews/fix-20260511-F4-oauth.md`.
// ============================================================================
use crate::types::{ReinError, ReinResult};
use rusqlite::{Connection, OptionalExtension};
use std::sync::Once;

/// v0.31 candidate (Agent F4 / A-H2): current OAuth migration schema version.
/// Bump when adding a new ALTER / column / index for the OAuth tables.
/// Stored in `schema_migrations(name='oauth', version=N)` so we don't collide
/// with SQLite's single global `PRAGMA user_version` slot.
const OAUTH_SCHEMA_VERSION: i64 = 2;

static SQLITE_VEC_INIT: Once = Once::new();

/// The condition, on the `old` row of a `memories` trigger, under which the
/// full-text rows of an id cannot be found through the full-text index
/// and are looked for row by row instead ([`MEMORIES_TRIGGERS_SQL`]): the
/// id is not text, holds no ASCII letter or digit (so it may tokenize to
/// nothing), or holds a NUL byte (where a full-text query string ends).
/// No id rein draws is one of these.
macro_rules! fts_id_not_matchable {
    () => {
        "(typeof(old.id) != 'text' \
          OR old.id NOT GLOB '*[0-9A-Za-z]*' \
          OR instr(CAST(old.id AS BLOB), X'00') > 0)"
    };
}

/// Removes from `memories_fts` every row whose `id` is `old.id`, inside a
/// `memories` trigger. Two statements that together delete exactly the
/// rows `DELETE FROM memories_fts WHERE id = old.id` deletes, which is
/// what the triggers ran up to schema version 7:
///
/// 1. The rows the full-text index finds for the id as a phrase in the
///    `id` column, of which only those whose `id` equals `old.id` go. An
///    id that is text, has a letter or digit and no NUL tokenizes to at
///    least one token, and every row with the same id has the same tokens
///    in that column, so the index finds all of them. For any other id the
///    phrase is a fixed one (`x`): the statement stays valid and, with the
///    equality, deletes nothing it should not.
/// 2. For exactly those other ids, the old statement: every row is looked
///    at. The condition names no column of the table, so SQLite decides it
///    once and does not start the scan when it is false.
///
/// `id = ?` on an FTS5 table is not an index lookup: the old statement
/// read every row of the full-text table for each deleted or edited
/// memory.
macro_rules! fts_delete_old_id {
    () => {
        concat!(
            "DELETE FROM memories_fts \
              WHERE memories_fts MATCH ('id : \"' || replace(CASE WHEN ",
            fts_id_not_matchable!(),
            " THEN 'x' ELSE old.id END, '\"', '\"\"') || '\"') \
                AND id = old.id; \
             DELETE FROM memories_fts WHERE id = old.id AND ",
            fts_id_not_matchable!(),
            "; "
        )
    };
}

/// DDL for every trigger that hangs off the `memories` table, in the form
/// of schema version 8 (`replace_memories_fts_triggers`).
///
/// Any migration that renames/drops `memories` MUST re-run this block —
/// SQLite tears down all triggers when the owning table is dropped, and
/// if any trigger is missing after the migration, its side-effects
/// (FTS population, `memory_canonical_state` backfill) silently stop
/// firing for every row inserted afterward.
///
/// The baseline bring-up creates `memories_au` and `memories_ad` in their
/// first form (one `DELETE ... WHERE id = old.id`); migration 8 drops the
/// two and creates them from this block.
const MEMORIES_TRIGGERS_SQL: &str = concat!(
    "CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN \
        INSERT INTO memories_fts(id, topic, summary, content, keywords) \
        VALUES (new.id, new.topic, new.summary, new.content, new.keywords); \
    END; \
    CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories \
        WHEN old.content != new.content OR old.topic != new.topic \
          OR old.summary != new.summary OR old.keywords != new.keywords \
    BEGIN ",
    fts_delete_old_id!(),
    "INSERT INTO memories_fts(id, topic, summary, content, keywords) \
        VALUES (new.id, new.topic, new.summary, new.content, new.keywords); \
    END; \
    CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN ",
    fts_delete_old_id!(),
    "END; \
    CREATE TRIGGER IF NOT EXISTS memories_canonical_ai AFTER INSERT ON memories BEGIN \
        INSERT OR IGNORE INTO memory_canonical_state(memory_id, canonical_id) \
        VALUES (new.id, new.id); \
    END;"
);

/// Initialize sqlite-vec extension. Must be called before creating any connection.
///
/// # Safety
/// `sqlite3_vec_init` has the signature expected by `sqlite3_auto_extension`:
///   `fn(*mut sqlite3, *mut *mut c_char, *const sqlite3_api_routines) -> c_int`
/// The transmute converts the typed function pointer to the `Option<unsafe extern "C" fn()>`
/// that `sqlite3_auto_extension` accepts. This is the standard pattern for loading
/// SQLite extensions and is used by the sqlite-vec and ICM projects.
pub fn init_sqlite_vec() {
    SQLITE_VEC_INIT.call_once(|| unsafe {
        rusqlite::ffi::sqlite3_auto_extension(Some(std::mem::transmute(
            sqlite_vec::sqlite3_vec_init as *const (),
        )));
    });
}

/// Single global schema version, stored in SQLite's `PRAGMA user_version`
/// (an otherwise-unused header slot — this is the first thing to claim it).
///
/// `BASELINE_SCHEMA_VERSION` marks the de-facto schema produced by the
/// idempotent legacy bring-up (`bring_up_to_baseline`) as of v0.38.0. Forward
/// migrations in `MIGRATIONS` use versions strictly greater than this.
///
/// INVARIANT (resurrection-safety): the legacy bring-up — every probe-then-ALTER
/// and every `migrate_*` fn — runs ONLY when `user_version < BASELINE`. Once a DB
/// is stamped at baseline, only the forward migration runner mutates DDL, so a
/// forward `DROP COLUMN` is never silently re-added by a re-probe on the next
/// open. This is the central correctness property of the framework; it is
/// pinned by `migration_drop_column_is_not_resurrected` in `migration_tests`.
///
/// NOTE: this is distinct from the per-row `schema_version` columns on
/// `session_artifacts` / `ars_parameter_policy` — those version individual row
/// *payloads* for forward-compatible deserialization and are intentionally left
/// untouched here (the ars R8 peek-before-deserialize path depends on them).
const BASELINE_SCHEMA_VERSION: i64 = 1;

/// A single forward, version-gated schema migration.
///
/// `up` runs inside a transaction that also bumps `PRAGMA user_version` to
/// `version`; the DDL and the version bump commit (or roll back) together, so a
/// failed migration leaves both the schema and the recorded version unchanged
/// (fail-loud + atomic). Use `up` for rename / type-change / drop via SQLite's
/// 12-step table-rebuild — reuse `MEMORIES_TRIGGERS_SQL` when rebuilding
/// `memories`, since dropping the table tears its triggers down.
///
/// CONTRACT: `up` already runs inside `apply_migrations`' `BEGIN IMMEDIATE`, so
/// it must NOT open its own transaction or toggle connection-level pragmas
/// (`PRAGMA foreign_keys` is a no-op inside a transaction); use a `SAVEPOINT`
/// if nested rollback scope is needed. It is therefore NOT a drop-in copy of
/// `migrate_source_check`, which runs in autocommit during legacy bring-up and
/// opens its own `BEGIN EXCLUSIVE`.
///
/// CONTRACT (hub tables): `heal_hub_tables` runs on every open after the
/// migrations and recreates `hub_state`, `hub_outbox`, `hub_sent`, their
/// index and the `hub_outbox_*` triggers under the names and DDL of
/// migration 6. A future migration that renames or drops one of them must
/// update or remove that heal in the same change, or the next open brings
/// the old object back.
struct Migration {
    version: i64,
    #[allow(dead_code)] // retained for logging / future migration ledger.
    name: &'static str,
    up: fn(&Connection) -> ReinResult<()>,
    /// True when `up` is additive + idempotent — `CREATE ... IF NOT EXISTS`,
    /// `ADD COLUMN`, backfills that re-run cleanly. Such a migration carries no
    /// resurrection hazard (a concurrent/unserialized second run is a no-op via
    /// `IF NOT EXISTS` + the in-lock version recheck + the atomic version
    /// stamp), so it may run on a lock-degraded open path (a non-unix build, or
    /// an flock-create failure on NFS / a read-only dir). A `false` migration
    /// (drop / rename / 12-step rebuild) MUST be serialized and fails closed if
    /// the cross-process lock can't be taken.
    idempotent: bool,
}

/// Forward migrations applied after baseline, in ascending `version` order.
///
/// v2 (`create_memory_triples`) is the first real forward migration: the
/// durable triple/fact table for the #A5 persistence unlock. Additive
/// `CREATE TABLE` / `CREATE INDEX` only, so it is resurrection-safe and runs
/// unconditionally on every open; triple POPULATION and READS are separately
/// gated by `[dedup].persist_triples` (default off → empty table → no behavior
/// change). The synthetic-migration tests in `migration_tests` still cover the
/// drop / rollback / re-apply slices via their own `&[Migration]` lists.
/// Schema version that installs the `a12_input_epoch` row + triggers. The
/// every-open self-heal below keys on this same constant.
const A12_INPUT_EPOCH_SCHEMA_VERSION: i64 = 4;

const MIGRATIONS: &[Migration] = &[
    Migration {
        version: 2,
        name: "create_memory_triples",
        up: create_memory_triples,
        // Additive `CREATE TABLE/INDEX IF NOT EXISTS` — resurrection-safe, so it
        // may run on a lock-degraded open (non-unix build / flock-create failure)
        // without bricking DB open. See the fail-closed gate below.
        idempotent: true,
    },
    Migration {
        version: 3,
        name: "create_memory_triple_meta",
        up: create_memory_triple_meta,
        // Additive `CREATE TABLE IF NOT EXISTS` — same resurrection-safety
        // argument as v2.
        idempotent: true,
    },
    Migration {
        version: A12_INPUT_EPOCH_SCHEMA_VERSION,
        name: "create_a12_input_epoch",
        up: create_a12_input_epoch,
        // Metadata initialization plus CREATE TRIGGER IF NOT EXISTS only.
        // Replaying the migration cannot duplicate trigger programs or reset
        // an already-advanced epoch.
        idempotent: true,
    },
    Migration {
        version: 5,
        name: "create_memory_provenance",
        up: create_memory_provenance,
        // CREATE TABLE / CREATE TRIGGER IF NOT EXISTS plus an
        // INSERT OR IGNORE backfill: a replay adds nothing and overwrites
        // nothing.
        idempotent: true,
    },
    Migration {
        version: HUB_SCHEMA_VERSION,
        name: "create_hub_outbox",
        up: create_hub_outbox,
        // CREATE TABLE / INDEX / TRIGGER IF NOT EXISTS only; writes no data.
        idempotent: true,
    },
    Migration {
        version: HUB_SERVER_SCHEMA_VERSION,
        name: "create_hub_server_tables",
        up: create_hub_server_tables,
        // CREATE TABLE / INDEX IF NOT EXISTS only; writes no data.
        idempotent: true,
    },
    Migration {
        version: MEMORIES_FTS_TRIGGERS_SCHEMA_VERSION,
        name: "replace_memories_fts_triggers",
        up: replace_memories_fts_triggers,
        // DROP TRIGGER IF EXISTS and CREATE TRIGGER of fixed DDL; writes
        // no data. A replay leaves the same two triggers.
        idempotent: true,
    },
];

const MEMORIES_FTS_TRIGGERS_SCHEMA_VERSION: i64 = 8;

/// v8 forward migration: `memories_au` and `memories_ad` find the
/// full-text rows of the memory through the full-text index instead of
/// reading the whole full-text table (`fts_delete_old_id`, which says why
/// the rows removed are exactly the same). On every database: a device
/// pays the scan for each edited or deleted memory, a hub for each derived
/// row it replaces or removes.
///
/// No row is written and no other trigger is touched. The delete itself
/// goes through FTS5 as before, so the table's `secure-delete` setting
/// keeps deciding what a delete leaves in the index.
///
/// Runs inside `apply_migrations`' `BEGIN IMMEDIATE` per the `Migration`
/// CONTRACT (no own transaction, no pragma toggles).
fn replace_memories_fts_triggers(conn: &Connection) -> ReinResult<()> {
    conn.execute_batch("DROP TRIGGER IF EXISTS memories_au; DROP TRIGGER IF EXISTS memories_ad;")?;
    conn.execute_batch(MEMORIES_TRIGGERS_SQL)?;
    Ok(())
}

/// v2 forward migration: durable `(subject, predicate, object)` fact table for
/// #A5 triple persistence.
///
/// Additive only (resurrection-safe). Runs inside `apply_migrations`'
/// `BEGIN IMMEDIATE`, so per the `Migration` CONTRACT it MUST NOT open its own
/// transaction or toggle connection-level pragmas. `memory_id` carries
/// `ON DELETE CASCADE`, so every hard-delete path (forget / gc / by-topic /
/// STM prune) cleans triples automatically under `PRAGMA foreign_keys=ON`.
/// `UNIQUE(memory_id, subject, predicate, object)` makes population idempotent;
/// its left-prefix autoindex already serves per-memory lookups, so only the
/// `subject` index (for future fact-space queries) is created explicitly.
fn create_memory_triples(conn: &Connection) -> ReinResult<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS memory_triples (
            memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
            subject TEXT NOT NULL,
            predicate TEXT NOT NULL,
            object TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(memory_id, subject, predicate, object)
        );
        CREATE INDEX IF NOT EXISTS idx_memory_triples_subject ON memory_triples(subject);",
    )?;
    Ok(())
}

/// v3 forward migration: per-memory extraction stamp enabling the #A5
/// dedup-reuse READER (the v2 table alone cannot express the reader's three
/// correctness prerequisites).
///
/// One row per memory whose triples have been extracted and persisted:
///   * row PRESENCE = cold-start backfill marker — distinguishes "genuinely
///     zero facts" (row, zero `memory_triples` rows) from "never extracted"
///     (no row; pre-v1.2 DBs and OFF→ON config flips). This cannot live as a
///     per-row column on `memory_triples`: both states produce zero rows there.
///   * `content_hash` = SHA-256 of the exact content the triples were
///     extracted from; reader recomputes when it doesn't match the candidate's
///     current content (self-healing — eager-writer gaps become misses, never
///     wrong verdicts).
///   * `extractor_version` = `TRIPLE_EXTRACTOR_VERSION` at write time; reader
///     treats any other value as stale (the dedup new-content side always
///     recomputes under CURRENT semantics — mixed-semantics overlap scoring
///     could flip a verdict).
///
/// Additive only (resurrection-safe). Runs inside `apply_migrations`'
/// `BEGIN IMMEDIATE` per the `Migration` CONTRACT (no own transaction, no
/// pragma toggles). `ON DELETE CASCADE` mirrors `memory_triples` so
/// hard-delete paths clean the stamp automatically.
fn create_memory_triple_meta(conn: &Connection) -> ReinResult<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS memory_triple_meta (
            memory_id TEXT PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
            content_hash TEXT NOT NULL,
            extractor_version INTEGER NOT NULL,
            extracted_at TEXT NOT NULL
        );",
    )?;
    Ok(())
}

/// v4 forward migration: monotonic O(1) invalidation token for online A12.
///
/// Offline calibration still hashes the complete SQLite recall snapshot. Live
/// recall only needs to know whether any input to that snapshot changed since
/// the generation was sealed, so every base-table write increments one durable
/// counter. FTS shadow tables are derived synchronously from `memories` and
/// `concepts`; vec0 writes flow through `embedding_write_seq`, which the
/// metadata trigger below observes. This avoids triggers on virtual/shadow
/// tables and keeps the epoch independent of SQLite extension internals.
fn create_a12_input_epoch(conn: &Connection) -> ReinResult<()> {
    conn.execute(
        "INSERT OR IGNORE INTO metadata(key, value) VALUES ('a12_input_epoch', '0')",
        [],
    )?;

    // Existing adaptive snapshots predate the projection digest. Backfill only
    // when this binary can parse the row, and preserve unknown top-level fields
    // so a mixed-version deployment never loses forward-compatible data. A
    // malformed/future row deliberately stays without a digest; the trigger
    // below will then conservatively advance the epoch on every rewrite.
    let adaptive_raw = conn
        .query_row(
            "SELECT value FROM metadata WHERE key = 'adaptive_state'",
            [],
            |row| row.get::<_, String>(0),
        )
        .optional()?;
    if let Some(raw) = adaptive_raw {
        if let Ok(state) = serde_json::from_str::<crate::store::adaptive::AdaptiveState>(&raw) {
            if let Ok(fingerprint) = state.compute_a12_recall_projection_fingerprint() {
                conn.execute(
                    "UPDATE metadata
                     SET value = json_set(value, '$.a12_recall_projection_fingerprint', ?1)
                     WHERE key = 'adaptive_state'",
                    rusqlite::params![fingerprint],
                )?;
            }
        }
    }

    // One row can legitimately bump more than once (for example a memory
    // INSERT also creates canonical state). Exact deltas are irrelevant; only
    // monotonic change matters. The nested metadata UPDATE cannot recurse:
    // all metadata triggers below exclude `a12_input_epoch` in their WHEN
    // predicates, including when PRAGMA recursive_triggers is enabled.
    const BUMP: &str = "
        UPDATE metadata SET value = CASE
            WHEN typeof(value) = 'text'
             AND value <> ''
             AND value NOT GLOB '*[^0-9]*'
             AND length(value) <= 19
             AND (length(value) < 19 OR value < '9223372036854775807')
            THEN CAST(CAST(value AS INTEGER) + 1 AS TEXT)
            ELSE RAISE(ABORT, 'a12_input_epoch is malformed, negative, or exhausted')
        END WHERE key = 'a12_input_epoch';
        SELECT CASE WHEN changes() = 1 THEN 1
            ELSE RAISE(ABORT, 'a12_input_epoch is missing') END;";
    for table in [
        "memories",
        "memory_canonical_state",
        "memory_evidence",
        "concepts",
        "concept_links",
        "episodes",
    ] {
        for (suffix, operation) in [("ai", "INSERT"), ("au", "UPDATE"), ("ad", "DELETE")] {
            conn.execute_batch(&format!(
                "CREATE TRIGGER IF NOT EXISTS a12_input_epoch_{table}_{suffix} \
                 AFTER {operation} ON {table} BEGIN {BUMP} END;"
            ))?;
        }
    }

    let relevant_new = "NEW.key IN ('adaptive_state', 'rerank_weights', 'embedding_write_seq') \
                        OR NEW.key GLOB 'survival_curve:*'";
    let relevant_old = "OLD.key IN ('adaptive_state', 'rerank_weights', 'embedding_write_seq') \
                        OR OLD.key GLOB 'survival_curve:*'";
    // AdaptiveState is large and its version advances on every cadence. Only
    // three fields affect A12 replay, so current writers persist their shared
    // projection digest. Equality is trusted only for two valid 64-hex text
    // digests. Missing, malformed, or legacy digests always bump (fail closed).
    let same_valid_adaptive_projection = "
        OLD.key = 'adaptive_state'
        AND NEW.key = 'adaptive_state'
        AND CASE
            WHEN json_valid(OLD.value) = 0 OR json_valid(NEW.value) = 0 THEN 0
            WHEN json_type(OLD.value, '$.a12_recall_projection_fingerprint') != 'text'
              OR json_type(NEW.value, '$.a12_recall_projection_fingerprint') != 'text'
            THEN 0
            WHEN length(json_extract(OLD.value, '$.a12_recall_projection_fingerprint')) != 64
              OR length(json_extract(NEW.value, '$.a12_recall_projection_fingerprint')) != 64
            THEN 0
            WHEN json_extract(OLD.value, '$.a12_recall_projection_fingerprint')
                   GLOB '*[^0-9A-Fa-f]*'
              OR json_extract(NEW.value, '$.a12_recall_projection_fingerprint')
                   GLOB '*[^0-9A-Fa-f]*'
            THEN 0
            WHEN json_extract(OLD.value, '$.a12_recall_projection_fingerprint') =
                 json_extract(NEW.value, '$.a12_recall_projection_fingerprint')
            THEN 1
            ELSE 0
        END = 1";
    conn.execute_batch(&format!(
        "CREATE TRIGGER IF NOT EXISTS a12_input_epoch_metadata_ai
             AFTER INSERT ON metadata WHEN {relevant_new} BEGIN {BUMP} END;
         CREATE TRIGGER IF NOT EXISTS a12_input_epoch_metadata_au
             AFTER UPDATE ON metadata
             WHEN ({relevant_old} OR {relevant_new})
              AND (OLD.key IS NOT NEW.key OR OLD.value IS NOT NEW.value)
              AND NOT ({same_valid_adaptive_projection})
             BEGIN {BUMP} END;
         CREATE TRIGGER IF NOT EXISTS a12_input_epoch_metadata_ad
             AFTER DELETE ON metadata WHEN {relevant_old} BEGIN {BUMP} END;"
    ))?;
    Ok(())
}

/// v5 forward migration: `memory_provenance`, the record of which agent and
/// which project contributed to each memory (`store/provenance.rs`).
///
/// No foreign key: rows are removed by the `memory_provenance_memories_ad`
/// trigger instead, so cleanup does not depend on `PRAGMA foreign_keys`. That
/// trigger hangs off `memories`; like the v4 `a12_input_epoch_*` triggers it
/// is NOT part of `MEMORIES_TRIGGERS_SQL` (baseline bring-up runs that block
/// before this table exists), so a future migration that rebuilds `memories`
/// must recreate it.
///
/// Backfill: before this table the agent label existed only as an
/// `agent:<label>` keyword on memories and on their evidence rows. Each such
/// keyword becomes one row (project unknown, origin `backfill`), with the
/// label collapsed by the SQL twin of `collapse_agent_label`. Evidence rows count for the canonical
/// they hang off. Keyword columns that are not a JSON array of strings are
/// skipped rather than failing the open. `INSERT OR IGNORE` makes a re-run
/// leave existing rows untouched. A memory superseded before this migration
/// then hands its rows on to its canonical, found through
/// `memory_canonical_state` or else `memories.superseded_by` (second
/// statement below).
///
/// Runs inside `apply_migrations`' `BEGIN IMMEDIATE` per the `Migration`
/// CONTRACT (no own transaction, no pragma toggles). It only reads `memories`
/// and `memory_evidence`, so no `a12_input_epoch` trigger fires.
fn create_memory_provenance(conn: &Connection) -> ReinResult<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS memory_provenance (
            memory_id  TEXT NOT NULL,
            agent      TEXT NOT NULL DEFAULT '',
            project    TEXT NOT NULL DEFAULT '',
            origin     TEXT NOT NULL DEFAULT '',
            first_seen TEXT NOT NULL,
            last_seen  TEXT NOT NULL,
            PRIMARY KEY (memory_id, agent, project, origin)
        );
        CREATE TRIGGER IF NOT EXISTS memory_provenance_memories_ad AFTER DELETE ON memories BEGIN
            DELETE FROM memory_provenance WHERE memory_id = old.id;
        END;",
    )?;

    // `json_each` raises on malformed JSON and SQL does not promise the order
    // in which sibling WHERE terms run, so the guard sits in the argument
    // itself: anything that is not a JSON array reads as an empty one. CASE
    // is evaluated lazily, which keeps `json_type` away from invalid text.
    fn keyword_array(column: &str) -> String {
        format!(
            "CASE WHEN typeof({column}) = 'text' AND json_valid({column}) \
             THEN CASE WHEN json_type({column}) = 'array' THEN {column} ELSE '[]' END \
             ELSE '[]' END"
        )
    }
    let agent = crate::store::provenance::collapse_agent_label_sql("substr(j.value, 7)");
    let memory_keywords = keyword_array("m.keywords");
    let evidence_keywords = keyword_array("e.keywords");
    let backfill = crate::store::provenance::ProvenanceOrigin::Backfill.as_str();
    conn.execute_batch(&format!(
        "INSERT OR IGNORE INTO memory_provenance
             (memory_id, agent, project, origin, first_seen, last_seen)
         SELECT memory_id, agent, '', '{backfill}', MIN(seen), MAX(seen) FROM (
             SELECT m.id AS memory_id, {agent} AS agent, m.created_at AS seen
               FROM memories m, json_each({memory_keywords}) j
              WHERE j.type = 'text' AND substr(j.value, 1, 6) = 'agent:'
             UNION ALL
             SELECT e.canonical_id AS memory_id, {agent} AS agent, e.created_at AS seen
               FROM memory_evidence e, json_each({evidence_keywords}) j
              WHERE j.type = 'text' AND substr(j.value, 1, 6) = 'agent:'
                AND EXISTS (SELECT 1 FROM memories WHERE id = e.canonical_id)
         )
         WHERE agent IS NOT NULL AND seen IS NOT NULL
         GROUP BY memory_id, agent;"
    ))?;

    // Rows superseded before this table existed: the step above put their
    // labels on the superseded row itself, and the canonical that replaced
    // it never received them. Copy each such row's contributors onto its
    // canonical, as `mark_superseded` does for live writes. The canonical
    // is the `memory_canonical_state` pointer; where a row has no state
    // row, or one that is NULL or names the row itself, the link is
    // `memories.superseded_by` (older releases wrote only that). One pass
    // moves rows one hop, and chains written before supersede chains were
    // flattened point one hop at a time, so repeat until a pass changes
    // nothing. The conflict arm only fires when a timestamp actually moves:
    // every change either adds a row or widens an interval towards a value
    // already in the table, so the loop ends, pointer cycles included, and a
    // re-run finds nothing to do.
    while conn.execute(
        "INSERT INTO memory_provenance
             (memory_id, agent, project, origin, first_seen, last_seen)
         SELECT t.target, p.agent, p.project, p.origin,
                MIN(p.first_seen), MAX(p.last_seen)
           FROM (SELECT m.id AS source,
                        COALESCE(NULLIF(s.canonical_id, m.id), m.superseded_by) AS target
                   FROM memories m
                   LEFT JOIN memory_canonical_state s ON s.memory_id = m.id) t
           JOIN memory_provenance p ON p.memory_id = t.source
          WHERE t.target IS NOT NULL
            AND t.target <> t.source
            AND EXISTS (SELECT 1 FROM memories WHERE id = t.target)
          GROUP BY t.target, p.agent, p.project, p.origin
         ON CONFLICT(memory_id, agent, project, origin) DO UPDATE SET
             first_seen = MIN(first_seen, excluded.first_seen),
             last_seen = MAX(last_seen, excluded.last_seen)
          WHERE excluded.first_seen < first_seen OR excluded.last_seen > last_seen",
        [],
    )? > 0
    {}
    Ok(())
}

/// The schema version that adds the hub tables (`create_hub_outbox`).
const HUB_SCHEMA_VERSION: i64 = 6;

/// v6 forward migration: the hub outbox (`hub/`).
///
/// * `hub_state` — key/value settings: the switch (`enabled`), the hub URL
///   and options, and the `rev` counter.
/// * `hub_outbox` — one row per memory id that changed since it was last
///   settled with the hub. `seq` orders the rows; `forgotten` and
///   `supersedes` are written by code, never by a trigger.
/// * `hub_sent` — what the hub holds from this device (`content_hash = ''`
///   is a tombstone: sent once, since withdrawn).
///
/// The four triggers only mark an id as dirty: insert its outbox row when
/// there is none, then give the row the next `seq`. They never clear
/// `forgotten` or `supersedes` and decide nothing about what is sent.
///
/// Every trigger is gated on `(SELECT value FROM hub_state WHERE key =
/// 'enabled') = '1'`. With no such row the subquery is NULL and the trigger
/// does not run, so a database that never enabled the hub pays one index
/// lookup per write and a trigger can never abort the user's write for want
/// of a row. For want of a table it does, on every database: SQLite
/// resolves `hub_state` and `hub_outbox` when the statement that fires the
/// trigger is prepared, before the `WHEN` is looked at, and the statement
/// fails with "no such table". `heal_hub_tables` recreates a missing table
/// or trigger on the next open. The bodies use no conflict clause and no upsert.
///
/// The update trigger lists the columns the hub mirrors and compares each
/// with `IS NOT`: a statement that names one of them but leaves every value
/// as it was (the store's full-row `UPDATE`) marks nothing, and neither do
/// maintenance writes to `strength`, `access_count`, `last_accessed`,
/// `needs_vec_dedup`, `needs_resummerize`, `tier`, `cluster_id`,
/// `related_ids`, `concept_ids`, the archival columns or `updated_at`.
/// Nothing fires on an update or delete of `memory_provenance`.
///
/// Three of the triggers hang off `memories` and one off
/// `memory_provenance`. Like the v4 `a12_input_epoch_*` triggers and the v5
/// `memory_provenance_memories_ad` trigger they are NOT part of
/// `MEMORIES_TRIGGERS_SQL`, so a future migration that rebuilds `memories`
/// (or `memory_provenance`) must recreate them: run `HUB_OUTBOX_TRIGGERS_SQL`
/// again after the rebuild.
///
/// Additive and idempotent (`IF NOT EXISTS` throughout, no data written).
/// Runs inside `apply_migrations`' `BEGIN IMMEDIATE` per the `Migration`
/// CONTRACT (no own transaction, no pragma toggles).
fn create_hub_outbox(conn: &Connection) -> ReinResult<()> {
    conn.execute_batch(HUB_TABLES_SQL)?;
    conn.execute_batch(HUB_OUTBOX_TRIGGERS_SQL)?;
    Ok(())
}

/// DDL of the three hub tables and the outbox index (see
/// `create_hub_outbox`); also what `heal_hub_tables` runs. The index is on
/// `(seq, memory_id)`, the order a push pages the outbox in.
const HUB_TABLES_SQL: &str = "CREATE TABLE IF NOT EXISTS hub_state (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS hub_outbox (
            memory_id   TEXT PRIMARY KEY,
            seq         INTEGER NOT NULL,
            forgotten   INTEGER NOT NULL DEFAULT 0,
            supersedes  TEXT NOT NULL DEFAULT '[]',
            enqueued_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_hub_outbox_seq_id ON hub_outbox(seq, memory_id);
        CREATE TABLE IF NOT EXISTS hub_sent (
            memory_id    TEXT PRIMARY KEY,
            content_hash TEXT NOT NULL,
            sent_at      TEXT NOT NULL
        );";

/// The schema version that adds the hub server tables
/// (`create_hub_server_tables`).
const HUB_SERVER_SCHEMA_VERSION: i64 = 7;

/// The five tables of [`HUB_SERVER_TABLES_SQL`], in name order.
pub(crate) const HUB_SERVER_TABLES: [&str; 5] = [
    "hub_audit",
    "hub_devices",
    "hub_groups",
    "hub_upload_contributors",
    "hub_uploads",
];

/// v7 forward migration: the tables of a database that acts as a hub
/// (`hub/server/`). Every database gets them; they stay empty unless
/// `rein hub server enable` made the database a hub.
///
/// * `hub_devices` — one row per device that may push: its name and the
///   SHA-256 of its token, never the token.
/// * `hub_uploads` — what each device uploaded, one row per
///   `(device_id, origin_id)`. A row that is not `held` keeps its `rev` and
///   state and no text.
/// * `hub_upload_contributors` — the contributors of a held upload.
/// * `hub_groups` — the memory id derived for each group of uploads with
///   the same text.
/// * `hub_audit` — removals and device changes, without text.
///
/// No foreign key to `memories` and no trigger: nothing here is named by a
/// statement on `memories`, so a missing table breaks no memory write, and
/// no open recreates one (`heal_hub_tables` does not know these tables; a
/// recreated empty `hub_uploads` would say the devices uploaded nothing).
///
/// Additive and idempotent (`IF NOT EXISTS` throughout, no data written).
/// Runs inside `apply_migrations`' `BEGIN IMMEDIATE` per the `Migration`
/// CONTRACT (no own transaction, no pragma toggles).
fn create_hub_server_tables(conn: &Connection) -> ReinResult<()> {
    conn.execute_batch(HUB_SERVER_TABLES_SQL)?;
    Ok(())
}

/// DDL of the hub server tables and their index (see
/// `create_hub_server_tables`).
const HUB_SERVER_TABLES_SQL: &str = "CREATE TABLE IF NOT EXISTS hub_devices (
            device_id    TEXT PRIMARY KEY,
            name         TEXT NOT NULL UNIQUE,
            token_hash   TEXT NOT NULL UNIQUE,
            created_at   TEXT NOT NULL,
            revoked_at   TEXT,
            last_push_at TEXT
        );
        CREATE TABLE IF NOT EXISTS hub_uploads (
            device_id   TEXT NOT NULL,
            origin_id   TEXT NOT NULL,
            rev         INTEGER NOT NULL,
            state       TEXT NOT NULL CHECK (state IN ('held', 'withdrawn', 'forgotten')),
            group_key   TEXT,
            topic       TEXT,
            summary     TEXT,
            content     TEXT,
            keywords    TEXT,
            importance  TEXT,
            source      TEXT,
            created_at  TEXT,
            updated_at  TEXT,
            received_at TEXT NOT NULL,
            removed_at  TEXT,
            PRIMARY KEY (device_id, origin_id),
            CHECK ((state = 'held') = (content IS NOT NULL))
        );
        CREATE INDEX IF NOT EXISTS idx_hub_uploads_group
            ON hub_uploads(group_key) WHERE group_key IS NOT NULL;
        CREATE TABLE IF NOT EXISTS hub_upload_contributors (
            device_id  TEXT NOT NULL,
            origin_id  TEXT NOT NULL,
            agent      TEXT NOT NULL,
            project    TEXT NOT NULL,
            origin     TEXT NOT NULL,
            first_seen TEXT NOT NULL,
            last_seen  TEXT NOT NULL,
            PRIMARY KEY (device_id, origin_id, agent, project, origin)
        );
        CREATE TABLE IF NOT EXISTS hub_groups (
            group_key TEXT PRIMARY KEY,
            memory_id TEXT NOT NULL UNIQUE
        );
        CREATE TABLE IF NOT EXISTS hub_audit (
            seq       INTEGER PRIMARY KEY AUTOINCREMENT,
            at        TEXT NOT NULL,
            device_id TEXT NOT NULL,
            origin_id TEXT,
            action    TEXT NOT NULL,
            rev       INTEGER
        );";

/// DDL of the four hub outbox triggers (see `create_hub_outbox`); also what
/// `heal_hub_tables` runs.
const HUB_OUTBOX_TRIGGERS_SQL: &str =
    "CREATE TRIGGER IF NOT EXISTS hub_outbox_memories_ai AFTER INSERT ON memories
WHEN (SELECT value FROM hub_state WHERE key = 'enabled') = '1'
BEGIN
    INSERT INTO hub_outbox (memory_id, seq, enqueued_at)
    SELECT new.id, 0, strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
     WHERE NOT EXISTS (SELECT 1 FROM hub_outbox WHERE memory_id = new.id);
    UPDATE hub_outbox
       SET seq = COALESCE((SELECT MAX(seq) FROM hub_outbox), 0) + 1
     WHERE memory_id = new.id;
END;
CREATE TRIGGER IF NOT EXISTS hub_outbox_memories_au
AFTER UPDATE OF content, topic, summary, keywords, importance, layer, superseded_by, status
ON memories
WHEN (SELECT value FROM hub_state WHERE key = 'enabled') = '1'
 AND (old.content IS NOT new.content
      OR old.topic IS NOT new.topic
      OR old.summary IS NOT new.summary
      OR old.keywords IS NOT new.keywords
      OR old.importance IS NOT new.importance
      OR old.layer IS NOT new.layer
      OR old.superseded_by IS NOT new.superseded_by
      OR old.status IS NOT new.status)
BEGIN
    INSERT INTO hub_outbox (memory_id, seq, enqueued_at)
    SELECT new.id, 0, strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
     WHERE NOT EXISTS (SELECT 1 FROM hub_outbox WHERE memory_id = new.id);
    UPDATE hub_outbox
       SET seq = COALESCE((SELECT MAX(seq) FROM hub_outbox), 0) + 1
     WHERE memory_id = new.id;
END;
CREATE TRIGGER IF NOT EXISTS hub_outbox_memories_ad AFTER DELETE ON memories
WHEN (SELECT value FROM hub_state WHERE key = 'enabled') = '1'
BEGIN
    INSERT INTO hub_outbox (memory_id, seq, enqueued_at)
    SELECT old.id, 0, strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
     WHERE NOT EXISTS (SELECT 1 FROM hub_outbox WHERE memory_id = old.id);
    UPDATE hub_outbox
       SET seq = COALESCE((SELECT MAX(seq) FROM hub_outbox), 0) + 1
     WHERE memory_id = old.id;
END;
CREATE TRIGGER IF NOT EXISTS hub_outbox_provenance_ai AFTER INSERT ON memory_provenance
WHEN (SELECT value FROM hub_state WHERE key = 'enabled') = '1'
BEGIN
    INSERT INTO hub_outbox (memory_id, seq, enqueued_at)
    SELECT new.memory_id, 0, strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
     WHERE NOT EXISTS (SELECT 1 FROM hub_outbox WHERE memory_id = new.memory_id);
    UPDATE hub_outbox
       SET seq = COALESCE((SELECT MAX(seq) FROM hub_outbox), 0) + 1
     WHERE memory_id = new.memory_id;
END;";

/// Read the global schema version from `PRAGMA user_version` (0 on a DB this
/// framework has never stamped).
fn schema_user_version(conn: &Connection) -> ReinResult<i64> {
    Ok(conn.query_row("PRAGMA user_version", [], |row| row.get(0))?)
}

/// Stamp `PRAGMA user_version`. When called inside an open transaction the
/// write participates in it (the value lives in the database header page).
fn set_schema_user_version(conn: &Connection, version: i64) -> ReinResult<()> {
    conn.pragma_update(None, "user_version", version)?;
    Ok(())
}

/// Highest version this build knows how to reach: the max migration version, or
/// the baseline when no forward migrations exist yet. A DB stamped above this
/// was written by a newer rein and must not be opened (see downgrade guard).
fn max_known_schema_version(migrations: &[Migration]) -> i64 {
    migrations
        .iter()
        .map(|m| m.version)
        .max()
        .unwrap_or(BASELINE_SCHEMA_VERSION)
        .max(BASELINE_SCHEMA_VERSION)
}

/// Idempotent `ALTER TABLE ... ADD COLUMN` that fails loud on every error
/// EXCEPT the benign "duplicate column name" race — i.e. a peer process added
/// the column between our `pragma_table_info` probe and this ALTER. Previously
/// these sites used `.ok()`, which also swallowed disk-full / corruption /
/// lock failures and left a load-bearing column silently missing on old DBs.
fn add_column_idempotent(conn: &Connection, sql: &str) -> ReinResult<()> {
    match conn.execute_batch(sql) {
        Ok(()) => Ok(()),
        // SQLite emits SQLITE_ERROR with the stable message
        // "duplicate column name: <col>" when the column already exists.
        Err(e) if e.to_string().contains("duplicate column name") => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// Probe-then-add for ONE column. Grouped probes ("if the first column is
/// missing, add all N") break when the process dies between two autocommit
/// ALTERs: on retry the probe sees the first column and skips the rest for
/// good, and the baseline stamp then hides the gap from every later open.
fn ensure_table_column(conn: &Connection, table: &str, column: &str, ddl: &str) -> ReinResult<()> {
    let has: bool = conn
        .query_row(
            &format!("SELECT COUNT(*) FROM pragma_table_info('{table}') WHERE name=?1"),
            rusqlite::params![column],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has {
        add_column_idempotent(conn, ddl)?;
    }
    Ok(())
}

/// Cross-process serialization for the open-time bring-up + forward migrations.
///
/// `bring_up_to_baseline` can't be wrapped in a SQL transaction
/// (`migrate_source_check` toggles `PRAGMA foreign_keys` — a no-op inside a txn
/// — and opens its own `BEGIN EXCLUSIVE`; vec0 virtual tables are created there
/// too), so a SQLite lock can't span the sequence. Instead take an OS advisory
/// lock (`flock`) on a sidecar `<db>.migrate.lock`, mirroring `with_hnsw_lock`.
/// The winner runs detect → bring-up → migrate while peers block on the lock,
/// then re-read the stamped `user_version` and skip — so a forward `DROP`/rename
/// is never resurrected by a peer's stale bring-up running over an
/// already-migrated schema.
///
/// `:memory:` and pathless connections are single-process (no shared inode) and
/// need no lock (`NotNeeded`). On a file-backed DB a create/`flock` failure
/// yields `Failed`, and the caller fails closed before any mutating schema work
/// rather than running it unserialized (a degraded lock there could let two
/// concurrent first-opens resurrect a dropped column). Released on drop (and
/// again implicitly when the fd closes).
enum MigrationLock {
    /// Exclusive advisory lock held on `<db>.migrate.lock`.
    Held(std::fs::File),
    /// Single-process connection (`:memory:` / pathless) — migration work may
    /// proceed without a cross-process lock.
    NotNeeded,
    /// File-backed DB whose lock could not be created/acquired — the caller
    /// MUST fail closed before running any mutating schema work.
    Failed,
}

impl MigrationLock {
    fn acquire(conn: &Connection) -> Self {
        let path = match conn.path() {
            Some(p) if p != ":memory:" && !p.is_empty() => p.to_string(),
            _ => return Self::NotNeeded,
        };
        let lock_path = format!("{path}.migrate.lock");
        let file = match std::fs::File::create(&lock_path) {
            Ok(f) => f,
            Err(e) => {
                // The path of the database at DEBUG only.
                tracing::debug!(lock_path, error = %e, "migration lock: create failed");
                tracing::warn!(
                    "migration lock: the lock file next to the database could not be created"
                );
                return Self::Failed;
            }
        };
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
            if rc != 0 {
                tracing::debug!(
                    lock_path,
                    error = %std::io::Error::last_os_error(),
                    "migration flock(LOCK_EX) failed"
                );
                tracing::warn!("migration lock: the lock file could not be locked");
                return Self::Failed;
            }
            Self::Held(file)
        }
        #[cfg(not(unix))]
        {
            // No portable advisory file lock without an extra dependency, so a
            // non-unix file-backed DB is reported `Failed`: a pending FORWARD
            // migration then fails closed (it can't be serialized here), while
            // idempotent baseline bring-up still proceeds. rein's production
            // target is macOS (unix), where the `flock` above is the real lock.
            let _ = file;
            Self::Failed
        }
    }

    /// True when migration work may safely proceed: an exclusive lock is held,
    /// or the connection is single-process. `Failed` returns false so the caller
    /// fails closed instead of running migrations unserialized.
    fn serialized(&self) -> bool {
        !matches!(self, Self::Failed)
    }
}

impl Drop for MigrationLock {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Self::Held(file) = self {
            use std::os::unix::io::AsRawFd;
            let _ = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_UN) };
        }
    }
}

/// Bring the schema up to the current version and run any pending forward
/// migrations. Safe to call on every open: it is cheap once a DB is at the
/// latest version (one `PRAGMA user_version` read, then nothing).
///
/// `dims` is the embedding dimension (e.g., 3072 for gemini-embedding-001).
pub fn init_schema(conn: &Connection, dims: usize) -> ReinResult<()> {
    init_schema_with_migrations(conn, dims, MIGRATIONS)
}

/// Core open-time schema flow, parameterized over the migration list so tests
/// can drive synthetic forward migrations (drop / rollback / re-apply) through
/// the exact production code path.
fn init_schema_with_migrations(
    conn: &Connection,
    dims: usize,
    migrations: &[Migration],
) -> ReinResult<()> {
    // Serialize the whole detect → bring-up → migrate sequence across processes
    // via an OS advisory lock on a sidecar file (see `MigrationLock`). Held until
    // this function returns; a peer that opens the same pre-baseline DB blocks
    // here, then re-reads the stamped version below and skips bring-up + applied
    // migrations — closing the first-open resurrection/double-apply race that a
    // SQL transaction can't cover (bring-up runs in autocommit).
    let migration_lock = MigrationLock::acquire(conn);

    let current = schema_user_version(conn)?;
    let max_known = max_known_schema_version(migrations);

    // Downgrade guard. A DB stamped by a newer rein may have had columns
    // dropped / renamed that THIS build's bring-up would resurrect (and whose
    // forward migrations this build doesn't have). Refuse rather than corrupt.
    if current > max_known {
        return Err(ReinError::Config(format!(
            "database schema version {current} is newer than this rein build \
             supports (max {max_known}); upgrade rein to open this database"
        )));
    }

    // Fail closed ONLY when a NON-IDEMPOTENT forward migration is pending but
    // the cross-process lock couldn't be taken (a file-backed DB with a
    // create/`flock` failure on NFS / a read-only dir, or a non-unix build). A
    // `DROP`/rename/rebuild run unserialized is the resurrection/double-apply
    // hazard, so it must refuse rather than corrupt.
    //
    // An ADDITIVE + idempotent forward migration (`CREATE ... IF NOT EXISTS`,
    // `ADD COLUMN`) is resurrection-safe: a concurrent/unserialized second run
    // is a no-op via `IF NOT EXISTS` + the in-lock version recheck in
    // `apply_migrations` + the atomic version stamp. Blocking it would brick a
    // normal Windows/source install or any DB on a filesystem where flock can't
    // be created — so those proceed on the lock-degraded path. Idempotent
    // baseline bring-up (`current < BASELINE`) is likewise never gated.
    // Unix file DBs hold the real lock above; `:memory:` is single-process.
    let unsafe_migration_pending = migrations
        .iter()
        .any(|m| m.version > current && !m.idempotent);
    if unsafe_migration_pending && !migration_lock.serialized() {
        return Err(ReinError::Config(
            "could not acquire the schema migration lock (<db>.migrate.lock); \
             refusing to run a non-idempotent forward schema migration unserialized"
                .to_string(),
        ));
    }

    // One-time legacy bring-up. `bring_up_to_baseline` is idempotent, so it
    // brings ANY prior state — fresh DB or a pre-baseline one from an older
    // rein — up to the baseline schema; it needs no fragile legacy-vs-fresh
    // detection. Gated `< BASELINE` so a forward DROP/rename is never undone by
    // a re-probe on the next open.
    if current < BASELINE_SCHEMA_VERSION {
        bring_up_to_baseline(conn, dims)?;
        // Stamp the baseline under a write lock with an in-lock re-read so a
        // concurrent first-open can't stamp the version *backwards*. The lock
        // spans only the stamp, not the bring-up: `bring_up_to_baseline` MUST
        // run in autocommit (it can't be wrapped in a transaction —
        // `migrate_source_check` toggles `PRAGMA foreign_keys`, a no-op inside
        // a txn, and opens its own `BEGIN EXCLUSIVE`; vec0 virtual tables are
        // also created there).
        //
        // First-open serialization across processes is now provided by the
        // `MigrationLock` flock held for this whole function (acquired at the
        // top), so a peer can't run bring-up over an already-migrated schema and
        // resurrect a dropped column. This in-lock monotonic stamp guard + the
        // `apply_migrations` recheck remain as defense-in-depth, and cover the
        // lock-degraded paths (`:memory:`, create/flock failure, non-unix).
        conn.execute_batch("BEGIN IMMEDIATE")?;
        let stamped = (|| -> ReinResult<()> {
            if schema_user_version(conn)? < BASELINE_SCHEMA_VERSION {
                set_schema_user_version(conn, BASELINE_SCHEMA_VERSION)?;
            }
            Ok(())
        })();
        match stamped {
            Ok(()) => conn.execute_batch("COMMIT")?,
            Err(e) => {
                let _ = conn.execute_batch("ROLLBACK");
                return Err(e);
            }
        }
    }

    apply_migrations(conn, migrations)?;
    heal_a12_input_epoch_row(conn)?;
    heal_hub_tables(conn)?;
    heal_oauth_client_name_unique(conn);
    Ok(())
}

/// Every-open step that takes the OAuth tables from schema version 1 to 2:
/// drop a legacy `UNIQUE` on `oauth_clients.client_name`.
///
/// Client names are labels, not identifiers (RFC 7591), and several
/// connectors register under the same name. A database created by a build
/// whose `CREATE TABLE` carried that constraint keeps it forever otherwise:
/// `migrate_oauth_tables` only runs during baseline bring-up and its
/// `CREATE TABLE IF NOT EXISTS` never alters an existing table. On such a
/// database the second registration under a name fails.
///
/// Steady state is one `schema_migrations` lookup. The rebuild is the
/// SQLite table-rebuild procedure (new table, copy, drop, rename) in one
/// `BEGIN IMMEDIATE` with an in-transaction recheck, so concurrent openers
/// converge. It never fails the open: on any error the table is left as it
/// was, the version stays at 1, and the next open tries again.
fn heal_oauth_client_name_unique(conn: &Connection) {
    let version: i64 = conn
        .query_row(
            "SELECT version FROM schema_migrations WHERE name = 'oauth'",
            [],
            |row| row.get(0),
        )
        .unwrap_or(0);
    // 0: no OAuth bring-up recorded on this database; nothing to heal here.
    if version == 0 || version >= OAUTH_SCHEMA_VERSION {
        return;
    }
    // `PRAGMA foreign_keys` is a no-op inside a transaction, and the rebuild
    // must not run its DROP with enforcement on (child rows reference the
    // table). Leave it for an autocommit open.
    if !conn.is_autocommit() {
        return;
    }
    let fk_was_on = conn
        .query_row("PRAGMA foreign_keys", [], |r| r.get::<_, i64>(0))
        .map(|v| v != 0)
        .unwrap_or(false);
    if fk_was_on && conn.execute_batch("PRAGMA foreign_keys = OFF").is_err() {
        return;
    }
    let result = rebuild_oauth_clients_without_unique_name(conn);
    if fk_was_on {
        if let Err(e) = conn.execute_batch("PRAGMA foreign_keys = ON") {
            tracing::warn!("failed to re-enable foreign keys after the OAuth table check: {e}");
        }
    }
    if let Err(e) = result {
        tracing::warn!(
            "could not remove the legacy UNIQUE constraint on oauth_clients.client_name \
             (retried on the next open): {e}"
        );
    }
}

/// True when a unique index covers exactly the `client_name` column.
fn oauth_client_name_is_unique(conn: &Connection) -> ReinResult<bool> {
    let unique_indexes: Vec<String> = {
        let mut stmt = conn
            .prepare("SELECT name FROM pragma_index_list('oauth_clients') WHERE \"unique\" = 1")?;
        let names = stmt
            .query_map([], |row| row.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        names
    };
    for index in unique_indexes {
        let columns: Vec<Option<String>> = {
            let mut stmt = conn.prepare("SELECT name FROM pragma_index_info(?1)")?;
            let cols = stmt
                .query_map([&index], |row| row.get::<_, Option<String>>(0))?
                .collect::<Result<Vec<_>, _>>()?;
            cols
        };
        if columns.len() == 1 && columns[0].as_deref() == Some("client_name") {
            return Ok(true);
        }
    }
    Ok(false)
}

fn rebuild_oauth_clients_without_unique_name(conn: &Connection) -> ReinResult<()> {
    conn.execute_batch("BEGIN IMMEDIATE")?;
    let body = (|| -> ReinResult<bool> {
        // Recheck under the write lock: a peer may have finished first.
        let version: i64 = conn
            .query_row(
                "SELECT version FROM schema_migrations WHERE name = 'oauth'",
                [],
                |row| row.get(0),
            )
            .unwrap_or(0);
        if version == 0 || version >= OAUTH_SCHEMA_VERSION {
            return Ok(false);
        }
        let rebuilt = oauth_client_name_is_unique(conn)?;
        if rebuilt {
            let before: i64 =
                conn.query_row("SELECT COUNT(*) FROM oauth_clients", [], |r| r.get(0))?;
            // New table first, old one dropped, new one renamed into place:
            // renaming the OLD table would rewrite the `REFERENCES
            // oauth_clients` clauses of `oauth_auth_codes` / `oauth_grants`.
            conn.execute_batch(
                "DROP TABLE IF EXISTS oauth_clients_new;
                 CREATE TABLE oauth_clients_new (
                    client_id TEXT PRIMARY KEY,
                    client_secret_hash TEXT,
                    client_name TEXT NOT NULL,
                    redirect_uris TEXT NOT NULL,
                    grant_types TEXT NOT NULL,
                    token_endpoint_auth_method TEXT NOT NULL CHECK(token_endpoint_auth_method IN ('none', 'client_secret_basic')),
                    registered_at INTEGER NOT NULL,
                    last_used_at INTEGER,
                    revoked_at INTEGER
                 );
                 INSERT INTO oauth_clients_new (
                    client_id, client_secret_hash, client_name, redirect_uris, grant_types,
                    token_endpoint_auth_method, registered_at, last_used_at, revoked_at
                 )
                 SELECT client_id, client_secret_hash, client_name, redirect_uris, grant_types,
                        token_endpoint_auth_method, registered_at, last_used_at, revoked_at
                 FROM oauth_clients;
                 DROP TABLE oauth_clients;
                 ALTER TABLE oauth_clients_new RENAME TO oauth_clients;",
            )?;
            // Every row carried over under its own primary key, so the child
            // tables reference exactly what they referenced before.
            let after: i64 =
                conn.query_row("SELECT COUNT(*) FROM oauth_clients", [], |r| r.get(0))?;
            if after != before {
                return Err(ReinError::Config(format!(
                    "oauth_clients rebuild copied {after} of {before} rows"
                )));
            }
        }
        conn.execute(
            "UPDATE schema_migrations SET version = ?1, applied_at = ?2 WHERE name = 'oauth'",
            rusqlite::params![OAUTH_SCHEMA_VERSION, chrono::Utc::now().timestamp()],
        )?;
        Ok(rebuilt)
    })();
    match body {
        Ok(rebuilt) => {
            // A failed COMMIT leaves the transaction open; close it so the
            // caller's `PRAGMA foreign_keys = ON` takes effect and the
            // connection does not keep the write lock.
            if let Err(e) = conn.execute_batch("COMMIT") {
                let _ = conn.execute_batch("ROLLBACK");
                return Err(e.into());
            }
            if rebuilt {
                tracing::info!(
                    "rebuilt oauth_clients without the legacy UNIQUE constraint on client_name"
                );
            }
            Ok(())
        }
        Err(e) => {
            let _ = conn.execute_batch("ROLLBACK");
            Err(e)
        }
    }
}

/// Every-open self-heal for the v4 `a12_input_epoch` row. The v4 triggers
/// RAISE on every base-table write when the row is missing, and
/// `apply_migrations` never re-runs a stamped migration — a deleted row would
/// otherwise wedge all writes permanently. `INSERT OR IGNORE` cannot reset a
/// live counter; a re-created row restarts at zero, which any sealed A12
/// run's `source_input_epoch` then mismatches, forcing fail-closed
/// recalibration (the safe direction; writes were trigger-rejected while the
/// row was missing, so no data change can hide behind the reset). A
/// present-but-malformed value is deliberately NOT rewritten here: silently
/// re-baselining could serve stale A12 evidence, so doctor surfaces it with
/// an explicit repair path that also invalidates the active calibration.
fn heal_a12_input_epoch_row(conn: &Connection) -> ReinResult<()> {
    if schema_user_version(conn)? < A12_INPUT_EPOCH_SCHEMA_VERSION {
        return Ok(());
    }
    // Read first: an `INSERT OR IGNORE` takes the write lock even when it
    // changes nothing, so every open (including pure readers such as bearer
    // verification) would queue behind any long write transaction and fail
    // with "database is locked" once the busy timeout ran out.
    let present: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM metadata WHERE key = 'a12_input_epoch')",
        [],
        |row| row.get(0),
    )?;
    if present {
        return Ok(());
    }
    conn.execute(
        "INSERT OR IGNORE INTO metadata(key, value) VALUES ('a12_input_epoch', '0')",
        [],
    )?;
    Ok(())
}

/// Every-open self-heal for the v6 hub tables, the outbox index and the
/// four `hub_outbox_*` triggers.
///
/// The triggers name `hub_state` and `hub_outbox`, and SQLite resolves a
/// trigger's tables when the statement that fires it is prepared: while
/// one of the two is missing, every insert into and delete from
/// `memories`, and every update of a column the update trigger names,
/// fails with "no such table", whatever the hub switch says. Without
/// `hub_sent` those writes go through, and a forget and a push fail.
/// Without a trigger the writes it should mark are not marked.
/// `apply_migrations` never re-runs a stamped migration, so nothing else
/// brings a missing table or trigger back.
///
/// Steady state is two reads and no write: `PRAGMA user_version`, and one
/// query of `sqlite_master` for the three tables, the index, the four
/// triggers and the superseded index (see `heal_a12_input_epoch_row` for
/// why an open must not take the write lock for nothing). When something
/// is missing, or the superseded index exists, one `BEGIN IMMEDIATE` runs
/// `HUB_TABLES_SQL` and `HUB_OUTBOX_TRIGGERS_SQL` again (the constants
/// migration 6 runs, `IF NOT EXISTS` throughout) and drops
/// `idx_hub_outbox_seq`, an index on `seq` alone that development builds
/// of this schema version created and `idx_hub_outbox_seq_id` replaced.
///
/// Transactions as in `heal_oauth_client_name_unique`: on a connection
/// that is not in autocommit mode nothing is done (a transaction cannot be
/// opened inside the caller's) and the open goes on; an open in autocommit
/// mode heals. A commit that fails is rolled back, so the connection is
/// not left inside a transaction, and the error is returned.
///
/// A recreated table is empty. So the transaction that recreates one, any
/// of the three, also writes `hub_state.healed_at`, the time
/// (`hub::state::KEY_HEALED_AT`): what the device knew about the hub may
/// be gone, `rein doctor` says so while the row exists, and `rein hub
/// enable` removes it. A recreated `hub_state` holds that one row.
///
/// An empty `hub_sent` says the hub holds nothing from this device and an
/// empty `hub_outbox` that nothing is pending, which is less than the
/// truth. So when one of those two was recreated and the hub is or was in
/// use (`hub::state::ever_enabled`), the same transaction removes the
/// `last_reconcile_at` row, and the next push reconciles: every live
/// long-term memory and every id still in `hub_sent` is looked at again.
/// That does not bring everything back. Without the old `hub_sent` the
/// device no longer knows what the hub holds: live long-term memories are
/// uploaded again, and nothing is sent for a memory that is gone. Without
/// the old `hub_outbox` the forgotten marks and the lists of replaced ids
/// are gone: a forget that was waiting goes out as a `withdraw`, or not at
/// all for a tombstone. A recreated `hub_state` holds no setting: the hub
/// then reads as never enabled, with no URL and a `rev` counter that
/// starts from the clock, until `rein hub enable` runs again.
///
/// One WARN line for a recreated table and one for a recreated trigger,
/// naming nothing.
fn heal_hub_tables(conn: &Connection) -> ReinResult<()> {
    if schema_user_version(conn)? < HUB_SCHEMA_VERSION {
        return Ok(());
    }
    const TABLES: [&str; 3] = ["hub_state", "hub_outbox", "hub_sent"];
    const INDEX: &str = "idx_hub_outbox_seq_id";
    const TRIGGERS: [&str; 4] = [
        "hub_outbox_memories_ai",
        "hub_outbox_memories_au",
        "hub_outbox_memories_ad",
        "hub_outbox_provenance_ai",
    ];
    const SUPERSEDED_INDEX: &str = "idx_hub_outbox_seq";
    let present = |conn: &Connection| -> ReinResult<Vec<String>> {
        let mut stmt = conn.prepare(
            "SELECT name FROM sqlite_master
              WHERE (type = 'table' AND name IN ('hub_state', 'hub_outbox', 'hub_sent'))
                 OR (type = 'index'
                     AND name IN ('idx_hub_outbox_seq_id', 'idx_hub_outbox_seq'))
                 OR (type = 'trigger'
                     AND name IN ('hub_outbox_memories_ai', 'hub_outbox_memories_au',
                                  'hub_outbox_memories_ad', 'hub_outbox_provenance_ai'))",
        )?;
        let names = stmt
            .query_map([], |row| row.get(0))?
            .collect::<Result<Vec<String>, _>>()?;
        Ok(names)
    };
    let complete = |found: &[String]| {
        let has = |name: &str| found.iter().any(|have| have == name);
        TABLES.iter().all(|name| has(name))
            && has(INDEX)
            && TRIGGERS.iter().all(|name| has(name))
            && !has(SUPERSEDED_INDEX)
    };
    if complete(&present(conn)?) {
        return Ok(());
    }
    // `BEGIN` fails inside a transaction. Leave it for an autocommit open.
    if !conn.is_autocommit() {
        return Ok(());
    }
    conn.execute_batch("BEGIN IMMEDIATE")?;
    // (a table was recreated, a trigger was recreated)
    let healed = (|| -> ReinResult<(bool, bool)> {
        // Read again under the write lock: another open may have healed it.
        let found = present(conn)?;
        if complete(&found) {
            return Ok((false, false));
        }
        let missing = |name: &str| !found.iter().any(|have| have == name);
        conn.execute_batch(HUB_TABLES_SQL)?;
        conn.execute_batch(HUB_OUTBOX_TRIGGERS_SQL)?;
        conn.execute_batch("DROP INDEX IF EXISTS idx_hub_outbox_seq")?;
        if (missing("hub_outbox") || missing("hub_sent")) && crate::hub::state::ever_enabled(conn)?
        {
            crate::hub::state::remove(conn, crate::hub::state::KEY_LAST_RECONCILE_AT)?;
        }
        let table = TABLES.iter().any(|name| missing(name));
        if table {
            crate::hub::state::set(
                conn,
                crate::hub::state::KEY_HEALED_AT,
                &chrono::Utc::now().to_rfc3339(),
            )?;
        }
        // The index alone changes nothing a user can see.
        Ok((table, TRIGGERS.iter().any(|name| missing(name))))
    })();
    match healed {
        Ok((table, trigger)) => {
            // A failed COMMIT leaves the transaction open; close it so the
            // connection does not keep the write lock.
            if let Err(error) = conn.execute_batch("COMMIT") {
                let _ = conn.execute_batch("ROLLBACK");
                return Err(error.into());
            }
            if table {
                tracing::warn!(
                    "a missing hub table was recreated empty; see `rein doctor` and the Hub Sync \
                     section of the manual"
                );
            }
            if trigger {
                tracing::warn!(
                    "a missing hub trigger was recreated; what changed while it was missing was \
                     not marked for the hub"
                );
            }
            Ok(())
        }
        Err(error) => {
            let _ = conn.execute_batch("ROLLBACK");
            Err(error)
        }
    }
}

/// Apply every migration whose `version` exceeds the DB's current
/// `user_version`, in order, each in its own transaction. The version bump is
/// part of the same transaction as the DDL, so a mid-migration failure rolls
/// back both — the DB is never left at a half-applied version.
fn apply_migrations(conn: &Connection, migrations: &[Migration]) -> ReinResult<()> {
    let mut prev = BASELINE_SCHEMA_VERSION;
    for m in migrations {
        debug_assert!(
            m.version > BASELINE_SCHEMA_VERSION,
            "forward migration {} must be > baseline {BASELINE_SCHEMA_VERSION}",
            m.version
        );
        debug_assert!(
            m.version > prev,
            "migrations must be authored in strictly ascending version order"
        );
        prev = m.version;

        if m.version <= schema_user_version(conn)? {
            continue; // already applied on a prior open
        }

        conn.execute_batch("BEGIN IMMEDIATE")?;
        let applied = (|| -> ReinResult<()> {
            // Double-checked locking: a peer process may have applied this
            // migration between our pre-lock `schema_user_version` read above
            // and our acquiring the write lock here. Re-read inside the
            // transaction and skip if already applied — running a
            // non-idempotent `up` (drop / rename / table-rebuild) twice could
            // fail or damage the just-migrated schema.
            if m.version <= schema_user_version(conn)? {
                return Ok(());
            }
            (m.up)(conn)?;
            set_schema_user_version(conn, m.version)?;
            Ok(())
        })();
        match applied {
            Ok(()) => conn.execute_batch("COMMIT")?,
            Err(e) => {
                let _ = conn.execute_batch("ROLLBACK");
                return Err(e);
            }
        }
    }
    Ok(())
}

/// Idempotent legacy bring-up: creates every base table / index / trigger /
/// virtual table and runs the historical probe-then-ALTER + `migrate_*` column
/// additions. Invoked only when `user_version < BASELINE` (see
/// `init_schema_with_migrations`); conceptually this whole function *is* "the
/// migration to baseline". Do not add new schema changes here — author a
/// `Migration` in `MIGRATIONS` instead, or the resurrection-safety invariant
/// breaks.
fn bring_up_to_baseline(conn: &Connection, dims: usize) -> ReinResult<()> {
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            layer TEXT NOT NULL CHECK(layer IN ('LTM', 'STM')),
            topic TEXT NOT NULL,
            summary TEXT NOT NULL,
            content TEXT NOT NULL,
            keywords TEXT NOT NULL DEFAULT '[]',
            importance TEXT NOT NULL CHECK(importance IN ('critical', 'high', 'medium', 'low')),
            source TEXT NOT NULL CHECK(source IN ('manual', 'hook', 'migration', 'supermemory', 'proxy')),
            strength REAL NOT NULL DEFAULT 1.0,
            decay_lambda REAL NOT NULL,
            access_count INTEGER NOT NULL DEFAULT 0,
            superseded_by TEXT,
            related_ids TEXT NOT NULL DEFAULT '[]',
            concept_ids TEXT NOT NULL DEFAULT '[]',
            status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active', 'updated', 'deprecated')),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            last_accessed TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_memories_topic ON memories(topic);
        CREATE INDEX IF NOT EXISTS idx_memories_layer ON memories(layer);
        CREATE INDEX IF NOT EXISTS idx_memories_importance ON memories(importance);
        CREATE INDEX IF NOT EXISTS idx_memories_strength ON memories(strength);
        CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at);
        CREATE INDEX IF NOT EXISTS idx_memories_last_accessed ON memories(last_accessed);

        -- NOTE: `id` is included as a searchable FTS column for join convenience
        -- (JOIN memories m ON m.id = f.id). Ideally id would not be indexed for
        -- search, but removing it requires switching to rowid-based joins and
        -- updating all triggers. Low impact; leaving as-is.
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            id, topic, summary, content, keywords,
            tokenize='unicode61'
        );

        -- Triggers to keep FTS + canonical_state in sync.
        -- DDL duplicated as MEMORIES_TRIGGERS_SQL below; any `DROP TABLE memories`
        -- migration MUST re-run that const or canonical bookkeeping silently stops.
        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(id, topic, summary, content, keywords)
            VALUES (new.id, new.topic, new.summary, new.content, new.keywords);
        END;

        CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories
        WHEN old.content != new.content OR old.topic != new.topic
          OR old.summary != new.summary OR old.keywords != new.keywords
        BEGIN
            DELETE FROM memories_fts WHERE id = old.id;
            INSERT INTO memories_fts(id, topic, summary, content, keywords)
            VALUES (new.id, new.topic, new.summary, new.content, new.keywords);
        END;

        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
            DELETE FROM memories_fts WHERE id = old.id;
        END;

        CREATE TABLE IF NOT EXISTS memory_canonical_state (
            memory_id TEXT PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
            canonical_id TEXT REFERENCES memories(id) ON DELETE SET NULL,
            support_count INTEGER NOT NULL DEFAULT 1,
            merge_count INTEGER NOT NULL DEFAULT 0,
            dedup_confidence REAL NOT NULL DEFAULT 1.0,
            source_diversity REAL NOT NULL DEFAULT 1.0,
            contradiction_score REAL NOT NULL DEFAULT 0.0,
            last_merged_at TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_memory_canonical ON memory_canonical_state(canonical_id);

        CREATE TRIGGER IF NOT EXISTS memories_canonical_ai AFTER INSERT ON memories BEGIN
            INSERT OR IGNORE INTO memory_canonical_state(memory_id, canonical_id)
            VALUES (new.id, new.id);
        END;

        CREATE TABLE IF NOT EXISTS embed_cache (
            query_hash TEXT PRIMARY KEY,
            embedding BLOB,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT
        );

        CREATE TABLE IF NOT EXISTS memory_evidence (
            id TEXT PRIMARY KEY,
            canonical_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
            memory_id TEXT,
            source_topic TEXT NOT NULL,
            summary TEXT NOT NULL,
            content TEXT NOT NULL,
            keywords TEXT NOT NULL DEFAULT '[]',
            source TEXT NOT NULL CHECK(source IN ('manual', 'hook', 'migration', 'supermemory', 'proxy')),
            created_at TEXT NOT NULL,
            imported_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_memory_evidence_canonical ON memory_evidence(canonical_id, imported_at DESC);
        CREATE INDEX IF NOT EXISTS idx_memory_evidence_memory_id ON memory_evidence(memory_id);

        CREATE TABLE IF NOT EXISTS dedup_decisions (
            id TEXT PRIMARY KEY,
            winner_id TEXT,
            loser_id TEXT,
            canonical_id TEXT,
            lexical_score REAL,
            embedding_score REAL,
            relation TEXT NOT NULL CHECK(relation IN ('duplicate', 'update', 'related', 'distinct')),
            confidence REAL NOT NULL DEFAULT 0.0,
            reason TEXT NOT NULL,
            operator TEXT NOT NULL DEFAULT 'auto',
            reversible INTEGER NOT NULL DEFAULT 1,
            merged_summary TEXT,
            novel_facts TEXT NOT NULL DEFAULT '[]',
            conflict_detected INTEGER NOT NULL DEFAULT 0,
            payload TEXT,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_dedup_decisions_canonical ON dedup_decisions(canonical_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_dedup_decisions_winner ON dedup_decisions(winner_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_dedup_decisions_loser ON dedup_decisions(loser_id, created_at DESC);

        CREATE TABLE IF NOT EXISTS memoirs (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            description TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS concepts (
            id TEXT PRIMARY KEY,
            memoir_id TEXT NOT NULL REFERENCES memoirs(id) ON DELETE CASCADE,
            name TEXT NOT NULL,
            definition TEXT NOT NULL,
            labels TEXT NOT NULL DEFAULT '[]',
            source_memory_ids TEXT NOT NULL DEFAULT '[]',
            confidence REAL NOT NULL DEFAULT 0.5,
            revision INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(memoir_id, name)
        );

        CREATE INDEX IF NOT EXISTS idx_concepts_memoir ON concepts(memoir_id);

        CREATE VIRTUAL TABLE IF NOT EXISTS concepts_fts USING fts5(
            id, name, definition, labels,
            tokenize='unicode61'
        );

        CREATE TRIGGER IF NOT EXISTS concepts_ai AFTER INSERT ON concepts BEGIN
            INSERT INTO concepts_fts(id, name, definition, labels)
            VALUES (new.id, new.name, new.definition, new.labels);
        END;

        CREATE TRIGGER IF NOT EXISTS concepts_au AFTER UPDATE ON concepts BEGIN
            DELETE FROM concepts_fts WHERE id = old.id;
            INSERT INTO concepts_fts(id, name, definition, labels)
            VALUES (new.id, new.name, new.definition, new.labels);
        END;

        CREATE TRIGGER IF NOT EXISTS concepts_ad AFTER DELETE ON concepts BEGIN
            DELETE FROM concepts_fts WHERE id = old.id;
        END;

        CREATE TABLE IF NOT EXISTS concept_links (
            id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
            target_id TEXT NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
            relation TEXT NOT NULL,
            weight REAL NOT NULL DEFAULT 1.0,
            created_at TEXT NOT NULL,
            CHECK(source_id != target_id),
            UNIQUE(source_id, target_id, relation)
        );

        CREATE INDEX IF NOT EXISTS idx_links_source ON concept_links(source_id);
        CREATE INDEX IF NOT EXISTS idx_links_target ON concept_links(target_id);
        ",
    )?;

    // Vector table needs sqlite-vec loaded; dimension is dynamic
    let vec_sql = format!(
        "CREATE VIRTUAL TABLE IF NOT EXISTS vec_memories USING vec0(
            id TEXT PRIMARY KEY,
            embedding float[{dims}] distance_metric=cosine
        );"
    );
    conn.execute_batch(&vec_sql)?;

    // Migrate: add status column if missing (for existing databases)
    let has_status: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('memories') WHERE name='status'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_status {
        add_column_idempotent(
            conn,
            "ALTER TABLE memories ADD COLUMN status TEXT NOT NULL DEFAULT 'active'",
        )?;
    }

    // Migrate: add concept_ids to memories if missing
    let has_concept_ids: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('memories') WHERE name='concept_ids'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_concept_ids {
        add_column_idempotent(
            conn,
            "ALTER TABLE memories ADD COLUMN concept_ids TEXT NOT NULL DEFAULT '[]'",
        )?;
    }

    // Migrate: add source_memory_ids to concepts if missing
    let has_source_memory_ids: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('concepts') WHERE name='source_memory_ids'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_source_memory_ids {
        add_column_idempotent(
            conn,
            "ALTER TABLE concepts ADD COLUMN source_memory_ids TEXT NOT NULL DEFAULT '[]'",
        )?;
    }

    // Migrate: add temporal fields to concept_links
    let has_valid_from: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('concept_links') WHERE name='valid_from'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_valid_from {
        add_column_idempotent(conn, "ALTER TABLE concept_links ADD COLUMN valid_from TEXT")?;
    }
    ensure_table_column(
        conn,
        "concept_links",
        "valid_until",
        "ALTER TABLE concept_links ADD COLUMN valid_until TEXT",
    )?;
    if !has_valid_from {
        // Backfill: existing links get valid_from = created_at
        conn.execute_batch(
            "UPDATE concept_links SET valid_from = created_at WHERE valid_from IS NULL",
        )?;
    }

    // Migrate: add last_episode_id to concepts
    let has_episode_id: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('concepts') WHERE name='last_episode_id'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_episode_id {
        add_column_idempotent(conn, "ALTER TABLE concepts ADD COLUMN last_episode_id TEXT")?;
    }

    // Migrate: add v0.24 ARS Concept Living Summary fields (three nullable
    // columns). Backfill is lazy — rows without a `living_summary` just
    // hold NULLs until their revision count crosses the refresh trigger
    // in `should_refresh_living_summary`.
    let has_living_summary: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('concepts') WHERE name='living_summary'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_living_summary {
        add_column_idempotent(conn, "ALTER TABLE concepts ADD COLUMN living_summary TEXT")?;
    }
    // Each column probed on its own: a crash between two ALTERs must not
    // leave the group half-applied forever.
    ensure_table_column(
        conn,
        "concepts",
        "living_summary_updated_at",
        "ALTER TABLE concepts ADD COLUMN living_summary_updated_at TEXT",
    )?;
    ensure_table_column(
        conn,
        "concepts",
        "living_summary_source_revision",
        "ALTER TABLE concepts ADD COLUMN living_summary_source_revision INTEGER",
    )?;

    // Create concept_revisions table (revision history)
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS concept_revisions (
            id TEXT PRIMARY KEY,
            concept_id TEXT NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
            revision INTEGER NOT NULL,
            definition TEXT NOT NULL,
            confidence REAL NOT NULL,
            labels TEXT NOT NULL DEFAULT '[]',
            source_memory_ids TEXT NOT NULL DEFAULT '[]',
            episode_id TEXT,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_revisions_concept ON concept_revisions(concept_id);
        CREATE INDEX IF NOT EXISTS idx_revisions_created ON concept_revisions(created_at);
    ",
    )?;

    // Create episodes table (session nodes in temporal graph)
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS episodes (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            outcome TEXT NOT NULL DEFAULT '',
            decisions TEXT NOT NULL DEFAULT '[]',
            primary_topics TEXT NOT NULL DEFAULT '[]',
            tags TEXT NOT NULL DEFAULT '[]',
            involved_agents TEXT NOT NULL DEFAULT '[]',
            important_paths TEXT NOT NULL DEFAULT '[]',
            temporal_keywords TEXT NOT NULL DEFAULT '[]',
            source_session_id TEXT,
            concept_ids TEXT NOT NULL DEFAULT '[]',
            memory_ids TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_episodes_created ON episodes(created_at);
    ",
    )?;
    // `idx_episodes_source_session` is created by `migrate_episode_columns`
    // AFTER it has added `source_session_id`: on a pre-baseline database the
    // `CREATE TABLE IF NOT EXISTS` above keeps the old column set, and an
    // index on the missing column here failed every open.

    conn.execute_batch("
        CREATE TABLE IF NOT EXISTS session_artifacts (
            id TEXT PRIMARY KEY,
            schema_version INTEGER NOT NULL DEFAULT 1,
            artifact_kind TEXT NOT NULL DEFAULT 'session',
            session_id TEXT,
            title TEXT,
            summary TEXT,
            source_agent TEXT,
            source_label TEXT,
            is_subagent INTEGER NOT NULL DEFAULT 0,
            started_at TEXT,
            ended_at TEXT,
            turn_count INTEGER NOT NULL DEFAULT 0,
            transcript_text TEXT NOT NULL,
            transcript_json TEXT,
            episode_id TEXT REFERENCES episodes(id) ON DELETE SET NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_session_artifacts_created ON session_artifacts(created_at);
        CREATE INDEX IF NOT EXISTS idx_session_artifacts_session_id ON session_artifacts(session_id);
        CREATE INDEX IF NOT EXISTS idx_session_artifacts_episode_id ON session_artifacts(episode_id);
    ")?;

    // Index for temporal concept queries
    conn.execute_batch("CREATE INDEX IF NOT EXISTS idx_concepts_updated ON concepts(updated_at)")?;

    // === Adaptive Engine tables (v0.5.0) ===

    // M1: Feedback event log (append-only event sourcing)
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS feedback_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
            event_type TEXT NOT NULL,
            request_id TEXT,
            memory_id TEXT,
            concept_id TEXT,
            query TEXT,
            query_type TEXT,
            topic TEXT,
            payload TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_fe_ts ON feedback_events(ts);
        CREATE INDEX IF NOT EXISTS idx_fe_type ON feedback_events(event_type);
        CREATE INDEX IF NOT EXISTS idx_fe_request ON feedback_events(request_id);
    ",
    )?;

    // M1: Per-consumer offset tracking (each module tracks its own read position)
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS consumer_offsets (
            consumer TEXT PRIMARY KEY,
            last_event_id INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
        );
    ",
    )?;

    // M5: Cold archive for compressed cold-tier memories
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS cold_archive (
            memory_id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            archived_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
        );
    ",
    )?;

    // M5: Migrate: add tier column to memories
    let has_tier: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('memories') WHERE name='tier'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_tier {
        add_column_idempotent(
            conn,
            "ALTER TABLE memories ADD COLUMN tier TEXT NOT NULL DEFAULT 'warm'",
        )?;
    }

    // M4: Migrate: add cluster_id column to memories
    let has_cluster_id: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('memories') WHERE name='cluster_id'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_cluster_id {
        add_column_idempotent(conn, "ALTER TABLE memories ADD COLUMN cluster_id INTEGER")?;
    }

    // Migrate: add needs_vec_dedup flag for deferred embedding-based dedup
    let has_nvd: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('memories') WHERE name='needs_vec_dedup'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_nvd {
        add_column_idempotent(
            conn,
            "ALTER TABLE memories ADD COLUMN needs_vec_dedup INTEGER NOT NULL DEFAULT 0",
        )?;
        // Backfill: mark all existing active memories for vec dedup sweep
        conn.execute_batch("UPDATE memories SET needs_vec_dedup = 1 WHERE status = 'active'")?;
    }

    migrate_episode_columns(conn)?;

    // Migrate: widen source CHECK to include 'proxy' (v0.9.4)
    // SQLite doesn't support ALTER CHECK, so we recreate the table if needed.
    // Skip for in-memory databases (fresh schema already includes 'proxy').
    let is_memory_db = conn
        .path()
        .map(|p| p == ":memory:" || p.is_empty())
        .unwrap_or(true);
    if !is_memory_db {
        migrate_source_check(conn)?;
    }

    // Migrate FTS tokenizer from porter to unicode61 (for CJK support)
    migrate_fts_tokenizer(conn)?;

    // Backfill canonical state for databases created before the trigger existed.
    conn.execute_batch(
        "INSERT OR IGNORE INTO memory_canonical_state(memory_id, canonical_id)
         SELECT id, id FROM memories;",
    )?;

    // M4 incremental: cluster centroids table (separate from AdaptiveState JSON to avoid bloat).
    // `dims` is stored so load_cluster_centroids can reject stale centroids after a model change.
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS cluster_centroids (
            cluster_id INTEGER PRIMARY KEY,
            centroid BLOB NOT NULL,
            cluster_version INTEGER NOT NULL DEFAULT 0,
            dims INTEGER NOT NULL DEFAULT 0
        );
    ",
    )?;

    // Gray-zone dedup pairs that still need a follow-up LLM verdict. Inserted
    // INSIDE the store transaction so a crash between COMMIT and the file-queue
    // enqueue can't lose the pair silently. Drained on startup and whenever the
    // live enqueue succeeds post-COMMIT.
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS pending_grayzone_jobs (
            id TEXT PRIMARY KEY,
            candidate_id TEXT NOT NULL,
            result_id TEXT NOT NULL,
            sim REAL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_pending_grayzone_created
            ON pending_grayzone_jobs(created_at);
    ",
    )?;

    // v0.23: canonical resummerize flag + audit log. Must run AFTER
    // migrate_source_check — that path recreates `memories` with a hardcoded
    // column list and would silently drop the new columns on the first pass
    // if the ALTER ran first. The no-backfill rule means even that race is
    // harmless (rows default to 0), but keeping the order correct avoids a
    // first-vs-second-boot drift in the schema.
    migrate_resummerize(conn)?;

    // v0.26 Cap C: cold-tier archival summary fields. Same ordering rationale
    // as `migrate_resummerize` — must run AFTER `migrate_source_check` so the
    // table-recreate path doesn't silently drop the new columns.
    migrate_cold_archive_summary(conn)?;

    // v0.27.1 E direction: judge_call_ledger table for J2 atomic call-cap
    // reservation. Idempotent — safe to call on already-migrated DBs.
    migrate_judge_call_ledger(conn)?;

    // v0.27.1 E direction: concepts.living_summary_id column (Cap A summary
    // instance ULID, R8 P1 fix) + concept_summary_instances retention table
    // (R9-K3) so the judge can validate J5 against an immutable snapshot
    // even after a subsequent refresh overwrites the live row.
    migrate_concepts_living_summary_id(conn)?;
    migrate_concept_summary_instances(conn)?;

    // v0.27.3 F4 A3 fix — partial UNIQUE index on feedback_events for
    // OfflineCron event dedup. Closes the concurrent-cron emit race that
    // the prior LIKE check + reserve_call + emit_event check-then-act
    // pattern could not (two concurrent cron passes can both pass the
    // LIKE check, both make the HTTP call, both emit). Constraint
    // violations are absorbed in the cron emit path as no-ops.
    migrate_offlinecron_dedup_index(conn)?;

    // v0.27.5 R3: pre-LLM cron claim row. Closes the v0.27.4 R9 P2
    // residual race — two concurrent cron passes can both clear the
    // `cron_event_already_emitted` LIKE check, both `reserve_call`
    // burns of `daily_call_cap`, both pay for an LLM call, with the
    // second eventually losing on the F4 A3 UNIQUE index. The
    // `cron_claims` row inserted via INSERT OR IGNORE BEFORE
    // `reserve_call` makes the dedup atomic and pre-LLM, so only the
    // claim winner pays.
    migrate_cron_claims(conn)?;
    migrate_oauth_tables(conn)?;

    Ok(())
}

/// v0.29 Phase A — OAuth provider persistence.
///
/// The tables are created during normal schema init so a future switch to
/// `[server].auth = "oauth"` does not require a separate operator migration.
/// A single HS256 signing key is generated once per database and kept in
/// `oauth_signing_keys`; later rotations add rows rather than replacing it.
///
/// v0.31 candidate (Agent F4 / A-H2): gated by `schema_migrations` row so
/// every steady-state `open_store()` call short-circuits after one cheap
/// `SELECT version FROM schema_migrations WHERE name='oauth'` lookup.  The
/// fingerprint-backfill UPDATE only runs when the column was just added.
pub fn migrate_oauth_tables(conn: &Connection) -> ReinResult<()> {
    // 1. Cheap version probe: `schema_migrations` is a small generic table we
    //    create on demand.  Avoids claiming SQLite's single global
    //    `PRAGMA user_version` slot (which other migrators may want).
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS schema_migrations (
            name TEXT PRIMARY KEY,
            version INTEGER NOT NULL,
            applied_at INTEGER NOT NULL
        );",
    )?;
    let current_version: i64 = conn
        .query_row(
            "SELECT version FROM schema_migrations WHERE name = 'oauth'",
            [],
            |row| row.get(0),
        )
        .unwrap_or(0);
    if current_version >= OAUTH_SCHEMA_VERSION {
        // Already at (or beyond) the target version — steady-state fast path.
        return Ok(());
    }

    // 2. Create base tables.  Idempotent CREATEs let upgrades from older
    //    DBs converge to the current shape without separate migration code.
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS oauth_clients (
            client_id TEXT PRIMARY KEY,
            client_secret_hash TEXT,
            client_name TEXT NOT NULL,
            redirect_uris TEXT NOT NULL,
            grant_types TEXT NOT NULL,
            token_endpoint_auth_method TEXT NOT NULL CHECK(token_endpoint_auth_method IN ('none', 'client_secret_basic')),
            registered_at INTEGER NOT NULL,
            last_used_at INTEGER,
            revoked_at INTEGER
        );

        CREATE TABLE IF NOT EXISTS oauth_auth_codes (
            code TEXT PRIMARY KEY,
            client_id TEXT NOT NULL REFERENCES oauth_clients(client_id),
            redirect_uri TEXT NOT NULL,
            code_challenge TEXT NOT NULL,
            code_challenge_method TEXT NOT NULL CHECK(code_challenge_method = 'S256'),
            issued_at INTEGER NOT NULL,
            expires_at INTEGER NOT NULL,
            consumed_at INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_oauth_auth_codes_expires
            ON oauth_auth_codes(expires_at);

        CREATE TABLE IF NOT EXISTS oauth_grants (
            grant_id TEXT PRIMARY KEY,
            client_id TEXT NOT NULL REFERENCES oauth_clients(client_id),
            access_token_jti TEXT NOT NULL UNIQUE,
            access_expires_at INTEGER NOT NULL,
            refresh_token_hash TEXT NOT NULL,
            refresh_token_fingerprint TEXT NOT NULL,
            refresh_expires_at INTEGER NOT NULL,
            issued_at INTEGER NOT NULL,
            revoked_at INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_oauth_grants_jti
            ON oauth_grants(access_token_jti);
        CREATE INDEX IF NOT EXISTS idx_oauth_grants_client
            ON oauth_grants(client_id);

        CREATE TABLE IF NOT EXISTS oauth_signing_keys (
            kid TEXT PRIMARY KEY,
            secret_hex TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            rotated_at INTEGER
        );
        ",
    )?;

    // 3. v0.30.0 refresh_token_fingerprint column ALTER (release-day
    //    migration documented in v0.30.0 devlog).  Two cases:
    //
    //    a) Column missing — fresh v0.29.x→v0.31 upgrade. ALTER first,
    //       then the NULL cleanup below will revoke every pre-existing
    //       grant exactly once.
    //    b) Column present — either a fresh install (CREATE TABLE above
    //       declared the column from the start, no NULL rows possible)
    //       OR a v0.30.x boot that crashed AFTER the ALTER but BEFORE
    //       the cleanup UPDATE, leaving stale NULL-fingerprint rows.
    //
    //    R1 P2-#2: case (b)-crash must still revoke those NULL rows
    //    before this function returns, otherwise the schema_migrations
    //    gate marks OAuth v1 complete with revocable grants left
    //    unrevoked — `active_grant_by_jti` still accepts their access
    //    tokens until normal JWT `exp` expiry.  The earlier gate-on-ALTER
    //    branch skipped cleanup whenever the column already existed,
    //    which silently swallowed this case.
    //
    //    The COUNT(*) probe is cheap on the steady-state path (post-v1
    //    schema migration version pin still short-circuits the whole
    //    function before we even reach here on subsequent reopens; this
    //    path runs at most once per crash-recovery).
    let has_refresh_fingerprint: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('oauth_grants') WHERE name='refresh_token_fingerprint'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_refresh_fingerprint {
        add_column_idempotent(
            conn,
            "ALTER TABLE oauth_grants ADD COLUMN refresh_token_fingerprint TEXT",
        )?;
    }
    // Always check for NULL-fingerprint rows.  After the ALTER above (case
    // a) every existing row will satisfy this; after a crash-mid-migration
    // boot (case b) the leftover rows will.  Steady-state on a healthy
    // schema returns 0 and skips the UPDATE — equivalent perf to the
    // previous gate-on-ALTER branch but closes the crash-recovery hole.
    let null_fingerprint_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM oauth_grants WHERE refresh_token_fingerprint IS NULL",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0);
    if null_fingerprint_count > 0 {
        conn.execute(
            "UPDATE oauth_grants
             SET revoked_at = COALESCE(revoked_at, ?1)
             WHERE refresh_token_fingerprint IS NULL",
            [chrono::Utc::now().timestamp()],
        )?;
    }
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_oauth_grants_refresh_fingerprint
            ON oauth_grants(client_id, refresh_token_fingerprint);",
    )?;

    let key_count: i64 = conn.query_row("SELECT COUNT(*) FROM oauth_signing_keys", [], |row| {
        row.get(0)
    })?;
    if key_count == 0 {
        let mut secret = [0u8; 32];
        let rng = ring::rand::SystemRandom::new();
        ring::rand::SecureRandom::fill(&rng, &mut secret)
            .map_err(|_| ReinError::Config("failed to generate OAuth signing key".to_string()))?;
        let secret_hex = secret
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let now = chrono::Utc::now().timestamp();
        let kid = ulid::Ulid::new().to_string();
        conn.execute(
            "INSERT INTO oauth_signing_keys (kid, secret_hex, created_at, rotated_at)
             VALUES (?1, ?2, ?3, NULL)",
            rusqlite::params![kid, secret_hex, now],
        )?;
    }

    // 4. Record completion at the new schema version.  Use INSERT OR REPLACE
    //    so re-running a partial migration (e.g. process crashed before this
    //    line) bumps the version correctly.
    //
    //    A pre-existing `oauth_clients` that still carries the legacy UNIQUE
    //    on `client_name` was not changed by the `CREATE TABLE IF NOT
    //    EXISTS` above. Record version 1 for it so the every-open
    //    `heal_oauth_client_name_unique` step still rebuilds the table.
    let recorded_version = if oauth_client_name_is_unique(conn)? {
        1
    } else {
        OAUTH_SCHEMA_VERSION
    };
    conn.execute(
        "INSERT OR REPLACE INTO schema_migrations (name, version, applied_at)
         VALUES ('oauth', ?1, ?2)",
        rusqlite::params![recorded_version, chrono::Utc::now().timestamp()],
    )?;

    Ok(())
}

/// v0.27.5 R3 — pre-LLM cron claim table. PRIMARY KEY on
/// `(event_type, surface_id, stamp_hash)` lets `INSERT OR IGNORE`
/// atomically arbitrate between concurrent cron workers: only the
/// first writer to claim a tuple proceeds to `reserve_call`/LLM/emit;
/// the loser sees `INSERT OR IGNORE` affect 0 rows and short-circuits
/// to `SkippedDuplicate` without burning any `daily_call_cap` quota.
///
/// `claim_token` (Codex R3 P2 fix) makes `release_cron_claim` safe
/// after stale-claim takeover: every successful claim mints a fresh
/// ULID, takeover overwrites the token, and DELETE predicates on the
/// caller's token so a slow original cron whose claim was stolen by
/// a fresh peer can't accidentally clear the new owner's row.
///
/// Idempotent. Safe to call on fresh DBs and DBs that already have the
/// table (the `claim_token` ALTER is gated on a `pragma_table_info`
/// check so re-runs are no-ops).
pub fn migrate_cron_claims(conn: &Connection) -> ReinResult<()> {
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS cron_claims (
            event_type TEXT NOT NULL,
            surface_id TEXT NOT NULL,
            stamp_hash TEXT NOT NULL,
            claim_token TEXT NOT NULL DEFAULT '',
            claimed_at INTEGER NOT NULL,
            PRIMARY KEY (event_type, surface_id, stamp_hash)
        );
        CREATE INDEX IF NOT EXISTS idx_cron_claims_claimed_at
            ON cron_claims(claimed_at);
        ",
    )?;
    // Idempotent ALTER for any DB that landed on the v0.27.5 pre-codex-R3
    // schema (no `claim_token` column). `pragma_table_info` guards prevent
    // re-running the ALTER on already-migrated DBs.
    let has_claim_token: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('cron_claims') WHERE name='claim_token'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_claim_token {
        add_column_idempotent(
            conn,
            "ALTER TABLE cron_claims ADD COLUMN claim_token TEXT NOT NULL DEFAULT ''",
        )?;
    }
    Ok(())
}

/// v0.27.3 F4 A3 — partial UNIQUE index on feedback_events for OfflineCron
/// event dedup. SQLite supports indexes on JSON-extract expressions and
/// partial indexes via `WHERE`. The index covers
/// `(event_type, synthesis_id|concept_summary_id, stamp_hash)` and only
/// applies to the two OfflineCron event types so the rest of
/// feedback_events is untouched.
///
/// Idempotent.
pub fn migrate_offlinecron_dedup_index(conn: &Connection) -> ReinResult<()> {
    // v0.27.4 codex R1 P1: backfill duplicate rows BEFORE creating the
    // UNIQUE index. Existing DBs that hit the v0.27.x concurrent
    // OfflineCron emit race already have duplicates by
    // `(event_type, surface_id, stamp_hash)`; CREATE UNIQUE INDEX would
    // fail and lock the user out of `init_schema`/`open_store`. Coalesce
    // by keeping the lowest `id` per duplicate group (oldest row wins,
    // preserving the offset that the consumer already advanced past).
    conn.execute_batch(
        "DELETE FROM feedback_events \
         WHERE event_type IN ( \
                 'synthesis_llm_judge_offline_cron', \
                 'concept_summary_llm_judge_offline_cron' \
             ) \
           AND json_valid(payload) \
           AND id NOT IN ( \
                 SELECT MIN(id) FROM feedback_events \
                 WHERE event_type IN ( \
                         'synthesis_llm_judge_offline_cron', \
                         'concept_summary_llm_judge_offline_cron' \
                     ) \
                   AND json_valid(payload) \
                 GROUP BY \
                     event_type, \
                     COALESCE( \
                         json_extract(payload, '$.synthesis_id'), \
                         json_extract(payload, '$.concept_summary_id') \
                     ), \
                     json_extract(payload, '$.stamp_hash') \
             );",
    )?;
    // codex R10 P2: guard `json_extract` against malformed `payload`
    // text. SQLite raises `malformed JSON` when `json_extract` runs on
    // a non-JSON string, which would make `init_schema` (and therefore
    // `open_store`) fail at startup on any DB that has even a single
    // OfflineCron event with a corrupted payload. The runtime
    // consumers already tolerate malformed payloads by skipping them;
    // the migration/index must be at least as forgiving. We add
    // `json_valid(payload)` to both the partial index `WHERE` clause
    // (so the index simply omits malformed rows) and the dedup-DELETE
    // above (so the GROUP BY never invokes `json_extract` on bad rows).
    conn.execute_batch(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_feedback_events_offlinecron_dedup \
         ON feedback_events( \
             event_type, \
             COALESCE( \
                 json_extract(payload, '$.synthesis_id'), \
                 json_extract(payload, '$.concept_summary_id') \
             ), \
             json_extract(payload, '$.stamp_hash') \
         ) \
         WHERE event_type IN ( \
             'synthesis_llm_judge_offline_cron', \
             'concept_summary_llm_judge_offline_cron' \
         ) \
           AND json_valid(payload);",
    )?;
    Ok(())
}

/// v0.23 resummerize migration: adds `memories.needs_resummerize` /
/// `memories.last_resummarized_at` and creates the `resummerize_runs` audit
/// table. Idempotent: safe to call on fresh DBs and on already-migrated DBs.
///
/// No backfill for `needs_resummerize` — rows default to 0. The flag flips
/// only on new `MergeInto` cap hits and is cleared by the resummerize worker;
/// we don't retroactively mark pre-migration canonicals as needing a sweep.
fn migrate_resummerize(conn: &Connection) -> ReinResult<()> {
    // ── memories.needs_resummerize ────────────────────────────────────────
    let has_needs: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('memories') WHERE name='needs_resummerize'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_needs {
        add_column_idempotent(
            conn,
            "ALTER TABLE memories ADD COLUMN needs_resummerize INTEGER NOT NULL DEFAULT 0",
        )?;
    }

    // ── memories.last_resummarized_at ─────────────────────────────────────
    let has_last: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('memories') WHERE name='last_resummarized_at'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_last {
        add_column_idempotent(
            conn,
            "ALTER TABLE memories ADD COLUMN last_resummarized_at TEXT",
        )?;
    }

    // ── memories.in_progress_resummerize_at ───────────────────────────────
    // Lease column for atomic claim-then-process (Codex audit H6). A
    // worker claims a row by setting this to the current timestamp; no
    // other worker may claim the same row until either the current holder
    // clears it (success/failure path) or the lease goes stale (> 5 min
    // old — see `STALE_CLAIM_TIMEOUT_SECS` in `ops/resummerize.rs`).
    let has_ipr: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('memories') WHERE name='in_progress_resummerize_at'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_ipr {
        add_column_idempotent(
            conn,
            "ALTER TABLE memories ADD COLUMN in_progress_resummerize_at TEXT",
        )?;
    }

    // ── resummerize_runs audit table ──────────────────────────────────────
    // * `output_chars` / `output_hash` are nullable (missing on LLM failure).
    // * `violations` is a JSON array persisted as TEXT (see
    //   `store/resummerize_audit.rs::finish_resummerize_run`).
    // * `status` is free-form TEXT rather than a CHECK-constrained enum so
    //   adding a new terminal status in a future release doesn't require a
    //   schema migration. `ResummerizeRunStatus::from_str` is the authoritative
    //   enum boundary.
    // * ON DELETE CASCADE: when the canonical is purged (gc/forget), its
    //   audit rows go with it — we never surface orphaned audit entries.
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS resummerize_runs (
            id TEXT PRIMARY KEY,
            canonical_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
            input_evidence_count INTEGER NOT NULL DEFAULT 0,
            input_canonical_chars INTEGER NOT NULL DEFAULT 0,
            output_chars INTEGER,
            output_hash TEXT,
            target_bytes INTEGER NOT NULL,
            status TEXT NOT NULL,
            violations TEXT,
            error TEXT,
            llm_backend TEXT,
            created_at TEXT NOT NULL,
            finished_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_resummerize_runs_canonical
            ON resummerize_runs(canonical_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_resummerize_runs_status
            ON resummerize_runs(status, created_at DESC);
    ",
    )?;

    Ok(())
}

/// v0.26 Cap C migration: adds cold-tier archival-summary fields to
/// `memories`. Idempotent — re-running on a DB that already has the columns
/// is a no-op. No backfill: existing cold rows stay NULL until the next
/// `run_tiering` pass re-flags them via `needs_archival_summary = 1`.
///
/// Columns:
/// * `archival_summary` — LLM-generated condensed summary (NULL until worker
///   runs)
/// * `archival_summary_at` — Unix epoch seconds when the summary was last
///   generated (NULL iff `archival_summary` is NULL)
/// * `archival_summary_version` — `ARCHIVAL_SUMMARY_VERSION` snapshot at
///   generation time; bumps invalidate prior summaries (NULL iff
///   `archival_summary` is NULL)
/// * `needs_archival_summary` — worker-internal flag set by `run_tiering`
///   on cold transition, cleared by `run_cold_archive_summary` after
///   successful contract-gated persist
fn migrate_cold_archive_summary(conn: &Connection) -> ReinResult<()> {
    let has_archival_summary: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('memories') WHERE name='archival_summary'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_archival_summary {
        add_column_idempotent(
            conn,
            "ALTER TABLE memories ADD COLUMN archival_summary TEXT",
        )?;
    }
    // Each column probed on its own (see `ensure_table_column`).
    ensure_table_column(
        conn,
        "memories",
        "archival_summary_at",
        "ALTER TABLE memories ADD COLUMN archival_summary_at INTEGER",
    )?;
    ensure_table_column(
        conn,
        "memories",
        "archival_summary_version",
        "ALTER TABLE memories ADD COLUMN archival_summary_version INTEGER",
    )?;
    ensure_table_column(
        conn,
        "memories",
        "needs_archival_summary",
        "ALTER TABLE memories ADD COLUMN needs_archival_summary INTEGER NOT NULL DEFAULT 0",
    )?;
    let has_in_progress: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('memories') WHERE name='in_progress_archival_summary_at'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_in_progress {
        add_column_idempotent(
            conn,
            "ALTER TABLE memories ADD COLUMN in_progress_archival_summary_at TEXT",
        )?;
    }
    ensure_table_column(
        conn,
        "memories",
        "archival_claim_token",
        "ALTER TABLE memories ADD COLUMN archival_claim_token TEXT",
    )?;
    // v0.27.5 R1: too-large backoff — `claim_batch` deprioritizes rows whose
    // last attempt returned `AttemptOutcome::TooLarge` so a permanently
    // oversized row doesn't starve newer eligible rows. Unix epoch seconds;
    // NULL means "never marked too-large" and sorts first in the claim
    // ORDER BY (highest priority).
    let has_last_too_large: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('memories') WHERE name='last_too_large_at'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_last_too_large {
        add_column_idempotent(
            conn,
            "ALTER TABLE memories ADD COLUMN last_too_large_at INTEGER",
        )?;
    }
    // No backfill: existing cold rows stay NULL until run_tiering re-flags them.
    Ok(())
}

/// v0.27.1 E direction (spec §4 J2 + R8 P1 fix): atomic call-cap reservation
/// ledger for the runtime LLM judge worker.
///
/// `judge_call_ledger.id` is a ULID minted by the worker before the LLM HTTP
/// call; `status` transitions `reserved → done | failed | stale`.
/// `done` = LLM call succeeded. `failed` = LLM call attempted but errored
/// or returned unparseable output (still counts toward daily_call_cap as
/// it incurred an HTTP cost). `stale` = reservation never made it to the
/// LLM call (worker crash, reaped by next sweep) and is excluded from
/// the cap count — Codex R4 P2 fix.
/// The rolling 24h reservation count is computed from this table inside
/// `BEGIN IMMEDIATE` so two dispatchers can't both observe the same
/// below-cap count and burst `N × cap` calls. Stale `reserved` rows
/// older than 5 minutes are reaped by the worker on each pull
/// (worker-crash recovery; mirrors v0.23 resummerize claim-token pattern).
///
/// Idempotent: safe to call on already-migrated DBs. Pre-v0.27.1 R4
/// rows with status='failed' that were actually stale-reaped (rather
/// than LLM-attempted) will incorrectly count toward the cap until they
/// age out of the 24h window — acceptable transient cost for the
/// schema migration.
pub fn migrate_judge_call_ledger(conn: &Connection) -> ReinResult<()> {
    // CHECK constraints can't be altered; we re-create the table only if
    // the old constraint is in place. Detect via PRAGMA — if the table
    // exists with the old shape, drop+recreate. Since this is brand-new
    // in v0.27.1, drop is safe (no production data yet).
    let needs_migrate: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master \
             WHERE type='table' AND name='judge_call_ledger' \
             AND sql NOT LIKE '%''stale''%'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if needs_migrate {
        // Fail loud on real errors (lock/disk), but tolerate a peer that
        // already dropped the old-shape table in a concurrent first open.
        match conn.execute("DROP TABLE judge_call_ledger", []) {
            Ok(_) => {}
            Err(e) if e.to_string().contains("no such table") => {}
            Err(e) => return Err(e.into()),
        }
    }
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS judge_call_ledger (
            id TEXT PRIMARY KEY,
            ts INTEGER NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('reserved','done','failed','stale'))
        );
        CREATE INDEX IF NOT EXISTS idx_judge_call_ledger_ts_status
            ON judge_call_ledger(ts, status);
        ",
    )?;
    Ok(())
}

/// v0.27.1 E direction (spec §3.2 R8 P1 + §15 R9-K3): add
/// `concepts.living_summary_id TEXT` column. Minted as a ULID on every
/// `refresh_living_summary` call so judge events can link back to a stable
/// per-instance id.
///
/// Idempotent.
pub fn migrate_concepts_living_summary_id(conn: &Connection) -> ReinResult<()> {
    let has_col: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('concepts') WHERE name='living_summary_id'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_col {
        add_column_idempotent(
            conn,
            "ALTER TABLE concepts ADD COLUMN living_summary_id TEXT",
        )?;
    }
    Ok(())
}

/// v0.27.1 E direction (spec §15 R9-K3): retention table for concept-summary
/// instances. When a concept is refreshed before a queued/manual judge
/// processes the previous summary, `concepts.living_summary_id` is
/// overwritten — without this table, J5 link-present can't validate the
/// old summary. Rows are retained for 7 days; pruned by the worker reaper.
///
/// Idempotent.
pub fn migrate_concept_summary_instances(conn: &Connection) -> ReinResult<()> {
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS concept_summary_instances (
            summary_id TEXT PRIMARY KEY,
            concept_id TEXT NOT NULL,
            summary_text TEXT NOT NULL,
            refreshed_at INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_concept_summary_instances_concept
            ON concept_summary_instances(concept_id, refreshed_at DESC);
        CREATE INDEX IF NOT EXISTS idx_concept_summary_instances_refreshed
            ON concept_summary_instances(refreshed_at);
        ",
    )?;
    Ok(())
}

fn migrate_episode_columns(conn: &Connection) -> ReinResult<()> {
    let ensure_column = |name: &str, ddl: &str| -> ReinResult<()> {
        let has_column: bool = conn
            .query_row(
                "SELECT COUNT(*) FROM pragma_table_info('episodes') WHERE name=?1",
                rusqlite::params![name],
                |row| row.get::<_, i64>(0),
            )
            .unwrap_or(0)
            > 0;
        if !has_column {
            add_column_idempotent(conn, ddl)?;
        }
        Ok(())
    };

    ensure_column(
        "primary_topics",
        "ALTER TABLE episodes ADD COLUMN primary_topics TEXT NOT NULL DEFAULT '[]'",
    )?;
    ensure_column(
        "tags",
        "ALTER TABLE episodes ADD COLUMN tags TEXT NOT NULL DEFAULT '[]'",
    )?;
    ensure_column(
        "involved_agents",
        "ALTER TABLE episodes ADD COLUMN involved_agents TEXT NOT NULL DEFAULT '[]'",
    )?;
    ensure_column(
        "important_paths",
        "ALTER TABLE episodes ADD COLUMN important_paths TEXT NOT NULL DEFAULT '[]'",
    )?;
    ensure_column(
        "temporal_keywords",
        "ALTER TABLE episodes ADD COLUMN temporal_keywords TEXT NOT NULL DEFAULT '[]'",
    )?;
    ensure_column(
        "source_session_id",
        "ALTER TABLE episodes ADD COLUMN source_session_id TEXT",
    )?;
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_episodes_source_session ON episodes(source_session_id)",
    )?;

    Ok(())
}

/// Widen the source CHECK constraint to include 'proxy'.
/// Only runs if the current schema rejects 'proxy' inserts.
fn migrate_source_check(conn: &Connection) -> ReinResult<()> {
    // Side-effect free schema inspection is safer than probing with an INSERT.
    let create_sql: String = conn.query_row(
        "SELECT COALESCE(sql, '') FROM sqlite_master WHERE type = 'table' AND name = 'memories'",
        [],
        |row| row.get(0),
    )?;
    let needs_migration = !create_sql.to_lowercase().contains("'proxy'");

    if !needs_migration {
        return Ok(());
    }

    // SQLite's default `ALTER TABLE … RENAME` (since 3.25) rewrites every
    // reference to the renamed table in other objects — including the
    // `REFERENCES memories(id)` clauses on `memory_canonical_state`,
    // `memory_evidence`, and `dedup_decisions`. Those get rewritten to
    // `REFERENCES memories_old`, and when we subsequently DROP
    // `memories_old` the dependent FKs become dangling pointers that
    // cascade into "no such table: memories_old" errors on the next
    // INSERT into the new `memories` (via trigger-driven
    // INSERT INTO memory_canonical_state).
    //
    // Setting `legacy_alter_table = 1` restores pre-3.25 behavior: the
    // rename updates ONLY the renamed table, leaving every `REFERENCES
    // memories(id)` in dependent schemas correctly pointing at whatever
    // table we create next under the name `memories`. That is exactly the
    // semantics this migration wants.
    //
    // We also toggle `foreign_keys` off so the transaction body can
    // execute DDL without intermediate FK checks; both pragmas are
    // restored to their caller-observed state before returning.
    let fk_was_on: bool = conn
        .query_row("PRAGMA foreign_keys", [], |r| r.get::<_, i64>(0))
        .map(|v| v != 0)
        .unwrap_or(false);
    let legacy_was_on: bool = conn
        .query_row("PRAGMA legacy_alter_table", [], |r| r.get::<_, i64>(0))
        .map(|v| v != 0)
        .unwrap_or(false);
    conn.execute_batch("PRAGMA foreign_keys = OFF; PRAGMA legacy_alter_table = 1;")
        .map_err(crate::types::ReinError::Database)?;

    // Wrap entire migration in an EXCLUSIVE transaction to prevent corruption on crash
    conn.execute_batch("BEGIN EXCLUSIVE")
        .map_err(crate::types::ReinError::Database)?;

    let migration_result = (|| -> ReinResult<()> {
        // Step 1: Rename live table so we can recreate with new CHECK constraint
        conn.execute_batch("ALTER TABLE memories RENAME TO memories_old")
            .map_err(crate::types::ReinError::Database)?;

        // Check if old table has the embedding column (pre-proxy DBs may not)
        let has_embedding: bool = conn
            .prepare("SELECT embedding FROM memories_old LIMIT 0")
            .is_ok();

        // Step 2: Conditionally copy embedding column (missing in pre-proxy databases)
        let insert_sql = if has_embedding {
            "INSERT INTO memories (id, layer, topic, summary, content, keywords, importance, source, \
                 strength, decay_lambda, access_count, superseded_by, related_ids, created_at, \
                 updated_at, last_accessed, embedding, status, concept_ids, tier, cluster_id, needs_vec_dedup) \
             SELECT id, layer, topic, summary, content, keywords, importance, source, \
                 strength, decay_lambda, access_count, superseded_by, related_ids, created_at, \
                 updated_at, last_accessed, embedding, status, concept_ids, tier, cluster_id, needs_vec_dedup \
             FROM memories_old;"
        } else {
            "INSERT INTO memories (id, layer, topic, summary, content, keywords, importance, source, \
                 strength, decay_lambda, access_count, superseded_by, related_ids, created_at, \
                 updated_at, last_accessed, status, concept_ids, tier, cluster_id, needs_vec_dedup) \
             SELECT id, layer, topic, summary, content, keywords, importance, source, \
                 strength, decay_lambda, access_count, superseded_by, related_ids, created_at, \
                 updated_at, last_accessed, status, concept_ids, tier, cluster_id, needs_vec_dedup \
             FROM memories_old;"
        };

        // Step 3: Create new table with widened CHECK
        conn.execute_batch(
            "CREATE TABLE memories ( \
                 id TEXT PRIMARY KEY NOT NULL, \
                 layer TEXT NOT NULL CHECK(layer IN ('LTM', 'STM')), \
                 topic TEXT NOT NULL, \
                 summary TEXT NOT NULL, \
                 content TEXT NOT NULL, \
                 keywords TEXT NOT NULL DEFAULT '[]', \
                 importance TEXT NOT NULL CHECK(importance IN ('critical', 'high', 'medium', 'low')), \
                 source TEXT NOT NULL CHECK(source IN ('manual', 'hook', 'migration', 'supermemory', 'proxy')), \
                 strength REAL NOT NULL, \
                 decay_lambda REAL NOT NULL, \
                 access_count INTEGER NOT NULL DEFAULT 0, \
                 superseded_by TEXT, \
                 related_ids TEXT NOT NULL DEFAULT '[]', \
                 created_at TEXT NOT NULL, \
                 updated_at TEXT NOT NULL, \
                 last_accessed TEXT NOT NULL, \
                 embedding BLOB, \
                 status TEXT NOT NULL DEFAULT 'active', \
                 concept_ids TEXT NOT NULL DEFAULT '[]', \
                 tier TEXT NOT NULL DEFAULT 'warm', \
                 cluster_id INTEGER, \
                 needs_vec_dedup INTEGER NOT NULL DEFAULT 0 \
             );"
        ).map_err(crate::types::ReinError::Database)?;
        conn.execute_batch(insert_sql)
            .map_err(crate::types::ReinError::Database)?;
        conn.execute_batch("DROP TABLE memories_old;")
            .map_err(crate::types::ReinError::Database)?;

        // Recreate indexes destroyed by table rename/drop
        conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS idx_memories_topic ON memories(topic); \
             CREATE INDEX IF NOT EXISTS idx_memories_layer ON memories(layer); \
             CREATE INDEX IF NOT EXISTS idx_memories_importance ON memories(importance); \
             CREATE INDEX IF NOT EXISTS idx_memories_strength ON memories(strength); \
             CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at); \
             CREATE INDEX IF NOT EXISTS idx_memories_last_accessed ON memories(last_accessed);",
        )
        .map_err(crate::types::ReinError::Database)?;

        // Recreate every trigger destroyed by the table rename. Before v0.21.0
        // this only covered the three FTS triggers, silently leaving
        // `memories_canonical_ai` gone on migrated databases — new inserts then
        // failed to populate `memory_canonical_state`, breaking canonical_id_for,
        // support/diversity signals, and dedup bookkeeping. Now sourced from the
        // single `MEMORIES_TRIGGERS_SQL` const so future migrations can't drift.
        // Explicitly drop any triggers SQLite auto-renamed to `memories_old`
        // during step 1. Without this, `CREATE TRIGGER IF NOT EXISTS` below
        // is a no-op (name already in sqlite_master), the trigger stays
        // bound to `memories_old`, and gets silently destroyed by the
        // subsequent `DROP TABLE memories_old` — leaving `memories` with no
        // triggers at all after migration.
        conn.execute_batch(
            "DROP TRIGGER IF EXISTS memories_ai; \
             DROP TRIGGER IF EXISTS memories_au; \
             DROP TRIGGER IF EXISTS memories_ad; \
             DROP TRIGGER IF EXISTS memories_canonical_ai;",
        )
        .map_err(crate::types::ReinError::Database)?;

        conn.execute_batch(MEMORIES_TRIGGERS_SQL)
            .map_err(crate::types::ReinError::Database)?;

        // Backfill canonical_state for rows copied in above so they match what
        // the trigger would have inserted on a fresh write.
        conn.execute_batch(
            "INSERT OR IGNORE INTO memory_canonical_state(memory_id, canonical_id) \
             SELECT id, id FROM memories;",
        )
        .map_err(crate::types::ReinError::Database)?;

        Ok(())
    })();

    let commit_result = match migration_result {
        Ok(()) => conn
            .execute_batch("COMMIT")
            .map_err(crate::types::ReinError::Database),
        Err(e) => {
            let _ = conn.execute_batch("ROLLBACK");
            Err(e)
        }
    };

    // Restore the pragmas to caller-observed state regardless of outcome.
    if fk_was_on {
        let _ = conn.execute_batch("PRAGMA foreign_keys = ON");
    }
    if !legacy_was_on {
        let _ = conn.execute_batch("PRAGMA legacy_alter_table = 0");
    }

    commit_result?;

    tracing::info!("migrated source CHECK to include 'proxy'");
    Ok(())
}

/// Check if FTS tables use the old porter tokenizer and rebuild with unicode61.
fn migrate_fts_tokenizer(conn: &Connection) -> ReinResult<()> {
    // Check current tokenizer by querying FTS config
    let needs_rebuild: bool = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE name = 'memories_fts'",
            [],
            |row| {
                let sql: String = row.get(0)?;
                Ok(sql.contains("porter"))
            },
        )
        .unwrap_or(false);

    if needs_rebuild {
        tracing::info!("rebuilding FTS index with unicode61 tokenizer (CJK support)");

        // Wrap in transaction — DROP+CREATE+INSERT should be atomic
        conn.execute_batch("BEGIN")?;
        let result = (|| -> ReinResult<()> {
            conn.execute_batch("DROP TABLE IF EXISTS memories_fts;")?;
            conn.execute_batch(
                "CREATE VIRTUAL TABLE memories_fts USING fts5(
                    id, topic, summary, content, keywords,
                    tokenize='unicode61'
                );",
            )?;
            conn.execute_batch(
                "INSERT INTO memories_fts(id, topic, summary, content, keywords)
                 SELECT id, topic, summary, content, keywords FROM memories;",
            )?;

            let concepts_needs_rebuild: bool = conn
                .query_row(
                    "SELECT sql FROM sqlite_master WHERE name = 'concepts_fts'",
                    [],
                    |row| {
                        let sql: String = row.get(0)?;
                        Ok(sql.contains("porter"))
                    },
                )
                .unwrap_or(false);

            if concepts_needs_rebuild {
                conn.execute_batch("DROP TABLE IF EXISTS concepts_fts;")?;
                conn.execute_batch(
                    "CREATE VIRTUAL TABLE concepts_fts USING fts5(
                        id, name, definition, labels,
                        tokenize='unicode61'
                    );",
                )?;
                conn.execute_batch(
                    "INSERT INTO concepts_fts(id, name, definition, labels)
                     SELECT id, name, definition, labels FROM concepts;",
                )?;
            }
            Ok(())
        })();
        match result {
            Ok(()) => {
                conn.execute_batch("COMMIT")?;
            }
            Err(e) => {
                let _ = conn.execute_batch("ROLLBACK");
                return Err(e);
            }
        }

        tracing::info!("FTS index rebuilt with unicode61");
    }

    Ok(())
}

/// Check if the embedding model has changed since last run.
/// Returns true if model changed (requiring re-embedding).
/// Stores current model info in metadata for next startup.
pub fn check_embedding_model(conn: &Connection, model: &str, dims: usize) -> ReinResult<bool> {
    let stored_model: Option<String> = conn
        .query_row(
            "SELECT value FROM metadata WHERE key = 'embedding_model'",
            [],
            |row| row.get(0),
        )
        .ok();

    let stored_dims: Option<usize> = conn
        .query_row(
            "SELECT value FROM metadata WHERE key = 'embedding_dims'",
            [],
            |row| {
                let s: String = row.get(0)?;
                Ok(s.parse::<usize>().unwrap_or(0))
            },
        )
        .ok();

    let changed = match (&stored_model, stored_dims) {
        (Some(m), Some(d)) => m != model || d != dims,
        (None, None) => false, // First run, no change
        _ => true,             // Partial info, treat as changed
    };

    // Only write if first run or values changed — avoids unnecessary WAL writes on every startup
    let needs_write = stored_model.is_none() || changed;
    if needs_write {
        conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES ('embedding_model', ?1)",
            rusqlite::params![model],
        )?;
        conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES ('embedding_dims', ?1)",
            rusqlite::params![dims.to_string()],
        )?;
    }

    Ok(changed)
}

/// Rebuild vector index when embedding model changes.
/// Drops vec_memories and embed_cache, recreates with new dimensions.
pub fn rebuild_vector_index(conn: &Connection, dims: usize) -> ReinResult<()> {
    tracing::warn!("embedding model changed — rebuilding vector index (dims={dims})");
    let vec_sql = format!(
        "CREATE VIRTUAL TABLE vec_memories USING vec0(
            id TEXT PRIMARY KEY,
            embedding float[{dims}] distance_metric=cosine
        );"
    );
    let result = (|| -> ReinResult<()> {
        conn.execute_batch("SAVEPOINT rebuild_vector_index")?;
        conn.execute_batch("DROP TABLE IF EXISTS vec_memories;")?;
        conn.execute_batch("DELETE FROM embed_cache;")?;
        conn.execute_batch(&vec_sql)?;
        conn.execute_batch("RELEASE rebuild_vector_index")?;
        Ok(())
    })();
    if result.is_err() {
        let _ = conn.execute_batch("ROLLBACK TO rebuild_vector_index");
        let _ = conn.execute_batch("RELEASE rebuild_vector_index");
    }
    result
}

/// Atomically replace vec_memories and embed_cache after new embeddings were
/// successfully computed.  The old index remains visible if table creation or
/// any insert fails before the savepoint is released.
pub fn replace_vector_index(
    conn: &Connection,
    dims: usize,
    embeddings: &[(String, Vec<f32>)],
) -> ReinResult<()> {
    tracing::warn!(
        "replacing vector index atomically (dims={dims}, rows={})",
        embeddings.len()
    );
    let vec_sql = format!(
        "CREATE VIRTUAL TABLE vec_memories USING vec0(
            id TEXT PRIMARY KEY,
            embedding float[{dims}] distance_metric=cosine
        );"
    );
    let result = (|| -> ReinResult<()> {
        conn.execute_batch("SAVEPOINT replace_vector_index")?;
        conn.execute_batch("DROP TABLE IF EXISTS vec_memories;")?;
        conn.execute_batch("DELETE FROM embed_cache;")?;
        conn.execute_batch(&vec_sql)?;
        {
            let mut stmt =
                conn.prepare("INSERT OR REPLACE INTO vec_memories(id, embedding) VALUES (?1, ?2)")?;
            for (id, embedding) in embeddings {
                let bytes: Vec<u8> = embedding.iter().flat_map(|f| f.to_le_bytes()).collect();
                stmt.execute(rusqlite::params![id, bytes])?;
            }
        }
        // #17 codex R10: credit the embedding churn counter INSIDE the swap
        // savepoint. A wholesale index replacement rewrites every vector at
        // an unchanged row count — committed separately, an interruption
        // right after the swap would leave the recluster cadence gate
        // closed on old-space cluster labels indefinitely. Riding the same
        // commit makes the gate's reopening exactly as durable as the new
        // vectors themselves (the next adaptive pass then reclusters and
        // rewipes any stale cluster-scoped state — self-healing even if
        // the caller's follow-up resets never ran).
        conn.execute(
            "INSERT INTO metadata(key, value) VALUES (?1, CAST(?2 AS TEXT))
             ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + ?2 AS TEXT)",
            rusqlite::params![
                crate::store::vec::EMBEDDING_WRITE_SEQ_KEY,
                embeddings.len() as i64
            ],
        )?;
        conn.execute_batch("RELEASE replace_vector_index")?;
        Ok(())
    })();
    if result.is_err() {
        let _ = conn.execute_batch("ROLLBACK TO replace_vector_index");
        let _ = conn.execute_batch("RELEASE replace_vector_index");
    }
    result
}

/// Create a staging table for streaming embeddings during reindex.
/// Stream inserts into `embed_staging(id, embedding BLOB)` chunk by chunk to
/// keep memory usage O(chunk) instead of O(total) — 100k × 3072-dim floats
/// is >1GB in the caller's Vec, but the BLOB is persisted to disk here.
pub fn create_embed_staging(conn: &Connection) -> ReinResult<()> {
    conn.execute_batch(
        "DROP TABLE IF EXISTS embed_staging;
         CREATE TABLE embed_staging (
            id TEXT PRIMARY KEY,
            embedding BLOB NOT NULL,
            text_hash TEXT NOT NULL DEFAULT ''
         );",
    )?;
    Ok(())
}

/// Drain `embed_staging` into a freshly-built `vec_memories` under one savepoint.
/// Mirrors `replace_vector_index` but reads from the staging table so the caller
/// doesn't have to hold the full embedding set in RAM. On success also drops the
/// staging table; on failure the old index is preserved by rollback and the
/// staging table remains (caller can retry or clean up).
pub fn replace_vector_index_from_staging(conn: &Connection, dims: usize) -> ReinResult<()> {
    replace_vector_index_from_staging_validated(
        conn,
        dims,
        None,
        crate::store::migrate::ReindexScope::All,
    )
    .map(|_| ())
}

/// What the staged swap did besides publishing the staged rows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StagedSwapOutcome {
    /// Staged rows not published because the memory changed, left the scope
    /// or was deleted while its embedding was computed.
    pub skipped_changed: usize,
    /// Live memories left without a vector by the swap (written while the
    /// reindex was staging, or skipped above) and flagged
    /// `needs_vec_dedup = 1` so the next vec_dedup pass re-embeds them.
    pub flagged_for_retry: usize,
}

/// Metadata key recording `"<model>:<dims>"` of the vector rows (see
/// `search::warmup`). Written inside the swap savepoint so the table and its
/// provenance can never disagree.
pub const VEC_ROWS_PROVENANCE_KEY: &str = "vec_rows_provenance";

/// [`replace_vector_index_from_staging`] that also revalidates every staged
/// row against the current `memories` text: a row whose `text_hash` no longer
/// matches (edited, rewritten, or deleted while embeddings were computed) is
/// skipped instead of published under a stale vector. Rows staged without a
/// hash (legacy callers) are published as before. Returns the skipped count.
///
/// `scope` is the reindex scope the rows were staged under: for
/// `ReindexScope::Live` a staged row whose status left `active` / `updated`
/// while its embedding was computed is skipped as well, even though its text
/// hash still matches (codex round-12 P2) — otherwise a dead row would enter
/// HNSW and its bounded candidate window despite the live-only contract.
pub fn replace_vector_index_from_staging_validated(
    conn: &Connection,
    dims: usize,
    provenance: Option<&str>,
    scope: crate::store::migrate::ReindexScope,
) -> ReinResult<StagedSwapOutcome> {
    use crate::store::migrate::ReindexScope;
    let row_count: i64 = conn
        .query_row("SELECT COUNT(*) FROM embed_staging", [], |r| r.get(0))
        .unwrap_or(0);
    tracing::warn!(
        "replacing vector index atomically from staging (dims={dims}, rows={row_count})"
    );
    let vec_sql = format!(
        "CREATE VIRTUAL TABLE vec_memories USING vec0(
            id TEXT PRIMARY KEY,
            embedding float[{dims}] distance_metric=cosine
        );"
    );
    let mut skipped = 0_usize;
    let mut flagged = 0_usize;
    let result = (|| -> ReinResult<()> {
        conn.execute_batch("SAVEPOINT replace_vector_index_staged")?;
        conn.execute_batch("DROP TABLE IF EXISTS vec_memories;")?;
        conn.execute_batch("DELETE FROM embed_cache;")?;
        conn.execute_batch(&vec_sql)?;
        {
            let mut read = conn.prepare("SELECT id, embedding, text_hash FROM embed_staging")?;
            let mut write =
                conn.prepare("INSERT OR REPLACE INTO vec_memories(id, embedding) VALUES (?1, ?2)")?;
            let mut current =
                conn.prepare("SELECT topic, summary, content, status FROM memories WHERE id = ?1")?;
            let mut rows = read.query([])?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let bytes: Vec<u8> = row.get(1)?;
                let staged_hash: String = row.get(2)?;
                if !staged_hash.is_empty() || scope != ReindexScope::All {
                    use rusqlite::OptionalExtension;
                    let live: Option<(String, String)> = current
                        .query_row(rusqlite::params![id], |r| {
                            Ok((
                                crate::store::migrate::enriched_text_hash(
                                    &crate::embed::prepend_metadata(
                                        &r.get::<_, String>(0)?,
                                        &r.get::<_, String>(1)?,
                                        &r.get::<_, String>(2)?,
                                    ),
                                ),
                                r.get::<_, String>(3)?,
                            ))
                        })
                        .optional()?;
                    let publish = match live {
                        Some((live_hash, status)) => {
                            (staged_hash.is_empty() || live_hash == staged_hash)
                                && scope.includes_status(&status)
                        }
                        // Deleted while embedding: nothing to publish.
                        None => false,
                    };
                    if !publish {
                        skipped += 1;
                        continue;
                    }
                }
                write.execute(rusqlite::params![id, bytes])?;
            }
        }
        // Codex round-17 P1: a memory whose vector was written while the
        // reindex was staging (accepted under the OLD stamp by a writer of
        // the old model) just lost it to the table rebuild, and so did every
        // row the revalidation above skipped. Flag every live memory without
        // a vector so the next vec_dedup pass re-embeds and re-indexes it;
        // inside the savepoint so a crash cannot separate flag from swap.
        flagged = conn.execute(
            "UPDATE memories SET needs_vec_dedup = 1
              WHERE status IN ('active', 'updated')
                AND needs_vec_dedup = 0
                AND id NOT IN (SELECT id FROM vec_memories)",
            [],
        )?;
        // #17 codex R10: churn credit inside the swap savepoint — see the
        // twin comment in `replace_vector_index` for the interrupted-
        // reindex rationale.
        conn.execute(
            "INSERT INTO metadata(key, value) VALUES (?1, CAST(?2 AS TEXT))
             ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + ?2 AS TEXT)",
            rusqlite::params![crate::store::vec::EMBEDDING_WRITE_SEQ_KEY, row_count],
        )?;
        if let Some(provenance) = provenance {
            conn.execute(
                "INSERT INTO metadata(key, value) VALUES (?1, ?2) \
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                rusqlite::params![VEC_ROWS_PROVENANCE_KEY, provenance],
            )?;
        }
        conn.execute_batch("DROP TABLE embed_staging;")?;
        conn.execute_batch("RELEASE replace_vector_index_staged")?;
        Ok(())
    })();
    if result.is_err() {
        let _ = conn.execute_batch("ROLLBACK TO replace_vector_index_staged");
        let _ = conn.execute_batch("RELEASE replace_vector_index_staged");
    }
    if skipped > 0 {
        tracing::warn!(
            skipped,
            "vector index swap skipped rows whose memory changed after staging; they are flagged for the next vec_dedup pass"
        );
    }
    if flagged > 0 {
        tracing::info!(
            flagged,
            "vector index swap flagged live memories without a vector for re-embedding (needs_vec_dedup = 1)"
        );
    }
    result.map(|_| StagedSwapOutcome {
        skipped_changed: skipped,
        flagged_for_retry: flagged,
    })
}

#[cfg(test)]
mod migration_tests {
    use super::*;
    use tempfile::NamedTempFile;

    fn a12_input_epoch(conn: &Connection) -> Option<u64> {
        conn.query_row(
            "SELECT value FROM metadata WHERE key = 'a12_input_epoch'",
            [],
            |row| row.get::<_, String>(0),
        )
        .ok()
        .and_then(|value| value.parse().ok())
    }

    #[test]
    fn a12_input_epoch_migration_is_initialized_and_idempotent() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");

        init_schema(&conn, 4).expect("first schema init");
        assert_eq!(
            schema_user_version(&conn).unwrap(),
            max_known_schema_version(MIGRATIONS)
        );
        assert_eq!(a12_input_epoch(&conn), Some(0));

        init_schema(&conn, 4).expect("second schema init");
        assert_eq!(a12_input_epoch(&conn), Some(0));
        let trigger_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master \
                 WHERE type = 'trigger' AND name GLOB 'a12_input_epoch_*'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(trigger_count, 21, "v4 installs one trigger per write path");
    }

    // Opening an up-to-date database is read-only: it must succeed while
    // another connection holds the write lock (a long staged swap), or every
    // reader — bearer verification included — fails for that long.
    #[test]
    fn opening_a_current_database_does_not_need_the_write_lock() {
        init_sqlite_vec();
        let file = NamedTempFile::new().expect("tempfile");
        let writer = Connection::open(file.path()).expect("open writer");
        init_schema(&writer, 4).expect("first schema init");
        writer
            .execute_batch("BEGIN IMMEDIATE")
            .expect("hold the write lock");

        let reader = Connection::open(file.path()).expect("open reader");
        reader
            .busy_timeout(std::time::Duration::ZERO)
            .expect("no waiting");
        init_schema(&reader, 4).expect("open while a peer holds the write lock");
        assert_eq!(a12_input_epoch(&reader), Some(0));

        writer.execute_batch("ROLLBACK").unwrap();
    }

    #[test]
    fn a12_input_epoch_row_self_heals_on_reopen_without_resetting_live_counter() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("first schema init");

        // An advanced counter survives bring-up untouched.
        conn.execute(
            "UPDATE metadata SET value = '57' WHERE key = 'a12_input_epoch'",
            [],
        )
        .unwrap();
        init_schema(&conn, 4).expect("re-open with advanced counter");
        assert_eq!(a12_input_epoch(&conn), Some(57));

        // Deleting the row wedges every epoch-guarded write path...
        conn.execute("DELETE FROM metadata WHERE key = 'a12_input_epoch'", [])
            .unwrap();
        let wedged = conn.execute(
            "INSERT INTO metadata(key, value) VALUES ('adaptive_state', '{}')",
            [],
        );
        assert!(
            wedged
                .unwrap_err()
                .to_string()
                .contains("a12_input_epoch is missing"),
            "missing epoch row must abort epoch-guarded writes"
        );

        // ...and the next open self-heals it at zero instead of leaving the
        // database permanently write-wedged.
        init_schema(&conn, 4).expect("re-open after epoch row deletion");
        assert_eq!(a12_input_epoch(&conn), Some(0));
        conn.execute(
            "INSERT INTO metadata(key, value) VALUES ('adaptive_state', '{}')",
            [],
        )
        .expect("writes must work again after the self-heal");
        assert_eq!(a12_input_epoch(&conn), Some(1));
    }

    #[test]
    fn a12_epoch_ignores_only_valid_equal_adaptive_projection_digests() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("schema init");

        let state = crate::store::adaptive::AdaptiveState::default();
        state.save_snapshot(&conn).expect("first adaptive snapshot");
        let after_insert = a12_input_epoch(&conn).unwrap();

        let mut version_only =
            crate::store::adaptive::AdaptiveState::restore_snapshot(&conn).unwrap();
        version_only.version += 1;
        version_only
            .save_snapshot(&conn)
            .expect("version-only adaptive update");
        assert_eq!(
            a12_input_epoch(&conn),
            Some(after_insert),
            "bookkeeping-only adaptive writes must not invalidate A12"
        );

        let mut replay_relevant =
            crate::store::adaptive::AdaptiveState::restore_snapshot(&conn).unwrap();
        replay_relevant.version += 1;
        replay_relevant.cluster_version += 1;
        replay_relevant
            .save_snapshot(&conn)
            .expect("projection-changing adaptive update");
        assert!(
            a12_input_epoch(&conn).unwrap() > after_insert,
            "a replay-relevant adaptive change must invalidate A12"
        );
    }

    #[test]
    fn a12_epoch_mixed_version_adaptive_writer_fails_closed_repeatedly() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("schema init");
        crate::store::adaptive::AdaptiveState::default()
            .save_snapshot(&conn)
            .expect("current writer snapshot");

        let before_legacy = a12_input_epoch(&conn).unwrap();
        conn.execute(
            "UPDATE metadata
             SET value = json_remove(value, '$.a12_recall_projection_fingerprint')
             WHERE key = 'adaptive_state'",
            [],
        )
        .unwrap();
        let after_digest_removal = a12_input_epoch(&conn).unwrap();
        assert!(after_digest_removal > before_legacy);

        conn.execute(
            "UPDATE metadata
             SET value = json_set(value, '$.version', 99)
             WHERE key = 'adaptive_state'",
            [],
        )
        .unwrap();
        assert!(
            a12_input_epoch(&conn).unwrap() > after_digest_removal,
            "a row without a valid digest must invalidate on every old-writer update"
        );
    }

    #[test]
    fn a12_epoch_migration_backfills_digest_without_losing_unknown_fields() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema_with_migrations(&conn, 4, &MIGRATIONS[..2]).expect("initialize through v3");

        let mut value = serde_json::to_value(crate::store::adaptive::AdaptiveState::default())
            .expect("serialize legacy adaptive state");
        value["future_writer_field"] = serde_json::json!({"preserve": true});
        value
            .as_object_mut()
            .unwrap()
            .remove("a12_recall_projection_fingerprint");
        conn.execute(
            "INSERT INTO metadata(key, value) VALUES ('adaptive_state', ?1)",
            [serde_json::to_string(&value).unwrap()],
        )
        .unwrap();

        init_schema(&conn, 4).expect("apply v4");
        let raw: String = conn
            .query_row(
                "SELECT value FROM metadata WHERE key = 'adaptive_state'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let migrated: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(migrated["future_writer_field"]["preserve"], true);
        let digest = migrated["a12_recall_projection_fingerprint"]
            .as_str()
            .expect("v4 must add projection digest");
        assert_eq!(digest.len(), 64);
        assert!(digest.bytes().all(|byte| byte.is_ascii_hexdigit()));
    }

    #[test]
    fn a12_epoch_tracks_projection_change_through_adaptive_cas_merge() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("schema init");
        crate::store::adaptive::AdaptiveState::default()
            .save_snapshot(&conn)
            .expect("initial snapshot");

        let base = crate::store::adaptive::AdaptiveState::restore_snapshot(&conn).unwrap();
        let mut peer = base.clone();
        peer.version += 1;
        peer.memory_clusters.insert("peer".to_string(), 1);
        peer.save_snapshot(&conn).expect("peer snapshot");
        let after_peer = a12_input_epoch(&conn).unwrap();

        let mut stale = base;
        stale.version += 1;
        stale.memory_clusters.insert("stale".to_string(), 2);
        stale.save_snapshot(&conn).expect("CAS-merged snapshot");
        assert!(a12_input_epoch(&conn).unwrap() > after_peer);
        let merged = crate::store::adaptive::AdaptiveState::restore_snapshot(&conn).unwrap();
        assert_eq!(merged.memory_clusters.get("peer"), Some(&1));
        assert_eq!(merged.memory_clusters.get("stale"), Some(&2));
        assert_eq!(
            merged.a12_recall_projection_fingerprint,
            merged.compute_a12_recall_projection_fingerprint().unwrap()
        );
    }

    #[test]
    fn a12_input_epoch_tracks_every_sqlite_recall_input_without_recursing() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("schema init");
        conn.pragma_update(None, "recursive_triggers", true)
            .unwrap();

        let mut prior = a12_input_epoch(&conn).unwrap();
        let mut assert_advanced = |label: &str| {
            let next = a12_input_epoch(&conn).unwrap();
            assert!(next > prior, "{label} must advance A12 input epoch");
            prior = next;
        };

        conn.execute_batch(
            "INSERT INTO memories (id, layer, topic, summary, content, importance, source,
                 strength, decay_lambda, created_at, updated_at, last_accessed)
             VALUES ('epoch-memory', 'LTM', 't', 's', 'c', 'medium', 'manual',
                 1.0, 0.0, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z',
                 '2026-01-01T00:00:00Z');",
        )
        .unwrap();
        assert_advanced("memory insert");

        conn.execute(
            "INSERT INTO memory_evidence (
                 id, memory_id, canonical_id, source, source_topic, summary, content,
                 keywords, created_at, imported_at
             ) VALUES ('epoch-evidence', 'epoch-memory', 'epoch-memory', 'manual',
                 't', 's', 'evidence', '[]', '2026-01-01T00:00:00Z',
                 '2026-01-01T00:00:00Z')",
            [],
        )
        .unwrap();
        assert_advanced("evidence insert");

        conn.execute_batch(
            "INSERT INTO memoirs(id, name, description, created_at, updated_at)
             VALUES ('epoch-memoir', 'epoch memoir', '', '2026-01-01T00:00:00Z',
                     '2026-01-01T00:00:00Z');
             INSERT INTO concepts(id, memoir_id, name, definition, created_at, updated_at)
             VALUES ('epoch-concept-a', 'epoch-memoir', 'a', 'definition a',
                     '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');",
        )
        .unwrap();
        assert_advanced("concept insert");

        conn.execute(
            "INSERT INTO concepts(id, memoir_id, name, definition, created_at, updated_at)
             VALUES ('epoch-concept-b', 'epoch-memoir', 'b', 'definition b',
                     '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
            [],
        )
        .unwrap();
        assert_advanced("second concept insert");

        conn.execute(
            "INSERT INTO concept_links(id, source_id, target_id, relation, created_at)
             VALUES ('epoch-link', 'epoch-concept-a', 'epoch-concept-b', 'related',
                     '2026-01-01T00:00:00Z')",
            [],
        )
        .unwrap();
        assert_advanced("concept-link insert");

        conn.execute(
            "INSERT INTO episodes(id, title, created_at)
             VALUES ('epoch-episode', 'episode', '2026-01-01T00:00:00Z')",
            [],
        )
        .unwrap();
        assert_advanced("episode insert");

        crate::store::vec::insert_embedding(&conn, "epoch-memory", &[0.0; 4]).unwrap();
        assert_advanced("embedding write sequence");

        conn.execute(
            "INSERT INTO metadata(key, value) VALUES ('adaptive_state', '{}')",
            [],
        )
        .unwrap();
        assert_advanced("adaptive metadata");

        conn.execute(
            "INSERT INTO metadata(key, value) VALUES ('rerank_weights', '{}')",
            [],
        )
        .unwrap();
        assert_advanced("rerank metadata");

        conn.execute(
            "INSERT INTO metadata(key, value) VALUES ('survival_curve:global', '{}')",
            [],
        )
        .unwrap();
        assert_advanced("survival metadata");

        conn.execute(
            "INSERT INTO metadata(key, value) VALUES ('unrelated_epoch_probe', '1')",
            [],
        )
        .unwrap();
        assert_eq!(
            a12_input_epoch(&conn),
            Some(prior),
            "unrelated metadata must not invalidate A12"
        );
    }

    #[test]
    fn corrupt_a12_input_epoch_aborts_source_writes_without_resetting_counter() {
        init_sqlite_vec();
        for corrupt in [
            Some("corrupt"),
            Some("-1"),
            Some("9223372036854775808"),
            None,
        ] {
            let conn = Connection::open_in_memory().expect("open memory db");
            init_schema(&conn, 4).expect("schema init");
            match corrupt {
                Some(raw) => {
                    conn.execute(
                        "UPDATE metadata SET value = ?1 WHERE key = 'a12_input_epoch'",
                        [raw],
                    )
                    .unwrap();
                }
                None => {
                    conn.execute("DELETE FROM metadata WHERE key = 'a12_input_epoch'", [])
                        .unwrap();
                }
            }

            let result = conn.execute_batch(
                "INSERT INTO memories (id, layer, topic, summary, content, importance, source,
                     strength, decay_lambda, created_at, updated_at, last_accessed)
                 VALUES ('must-rollback', 'LTM', 't', 's', 'c', 'medium', 'manual',
                     1.0, 0.0, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z',
                     '2026-01-01T00:00:00Z');",
            );

            assert!(
                result.is_err(),
                "bad epoch {corrupt:?} must fail the source write"
            );
            let after = conn
                .query_row(
                    "SELECT value FROM metadata WHERE key = 'a12_input_epoch'",
                    [],
                    |row| row.get::<_, String>(0),
                )
                .ok();
            assert_eq!(
                after.as_deref(),
                corrupt,
                "the trigger must preserve corruption"
            );
            let leaked: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM memories WHERE id = 'must-rollback'",
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(leaked, 0, "the source mutation must roll back atomically");
        }
    }

    /// #17 codex R10 — a wholesale vector-index swap must credit the
    /// embedding churn counter inside the SAME commit, so an interrupted
    /// reindex can never leave new vectors behind a closed recluster gate.
    #[test]
    fn replace_vector_index_credits_churn_counter() {
        let store = crate::store::sqlite::SqliteStore::in_memory().unwrap();
        let before = crate::store::vec::embedding_write_seq(store.conn());
        let embeddings: Vec<(String, Vec<f32>)> = (0..3)
            .map(|i| (format!("m{i}"), vec![0.0f32; 3072]))
            .collect();
        replace_vector_index(store.conn(), 3072, &embeddings).unwrap();
        let after = crate::store::vec::embedding_write_seq(store.conn());
        assert_eq!(after - before, 3, "swap credits one write per row");
    }

    /// Builds a file-backed DB that looks like a pre-proxy v0.9.3 database:
    /// `source` CHECK without 'proxy', so the next `init_schema` triggers
    /// `migrate_source_check` — the exact path that used to drop the
    /// `memories_canonical_ai` trigger without recreating it.
    fn seed_pre_proxy_db() -> NamedTempFile {
        let file = NamedTempFile::new().expect("tempfile");
        let conn = Connection::open(file.path()).expect("open");
        init_sqlite_vec();
        conn.execute_batch(
            "CREATE TABLE memories (
                 id TEXT PRIMARY KEY NOT NULL,
                 layer TEXT NOT NULL,
                 topic TEXT NOT NULL,
                 summary TEXT NOT NULL,
                 content TEXT NOT NULL,
                 keywords TEXT NOT NULL DEFAULT '[]',
                 importance TEXT NOT NULL,
                 source TEXT NOT NULL CHECK(source IN ('manual','hook','migration','supermemory')),
                 strength REAL NOT NULL,
                 decay_lambda REAL NOT NULL,
                 access_count INTEGER NOT NULL DEFAULT 0,
                 superseded_by TEXT,
                 related_ids TEXT NOT NULL DEFAULT '[]',
                 created_at TEXT NOT NULL,
                 updated_at TEXT NOT NULL,
                 last_accessed TEXT NOT NULL,
                 status TEXT NOT NULL DEFAULT 'active',
                 concept_ids TEXT NOT NULL DEFAULT '[]',
                 tier TEXT NOT NULL DEFAULT 'warm',
                 cluster_id INTEGER,
                 needs_vec_dedup INTEGER NOT NULL DEFAULT 0
             );
             INSERT INTO memories (id, layer, topic, summary, content, importance, source,
                 strength, decay_lambda, created_at, updated_at, last_accessed)
             VALUES ('legacy-1', 'LTM', 't', 's', 'c', 'medium', 'manual',
                 1.0, 0.0, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');",
        )
        .expect("seed");
        file
    }

    /// Regression test for the v0.21.0 migration-trigger bug:
    /// after `migrate_source_check` drops+recreates `memories`, every trigger
    /// on the table must still fire. Previously only FTS triggers were
    /// recreated, so `memories_canonical_ai` was silently lost and
    /// `memory_canonical_state` rows for new inserts were never created.
    #[test]
    fn migrate_source_check_recreates_canonical_trigger() {
        let file = seed_pre_proxy_db();
        let conn = Connection::open(file.path()).unwrap();
        // Running init_schema triggers migrate_source_check on a file-backed
        // DB whose `source` CHECK doesn't allow 'proxy'.
        init_schema(&conn, 4).expect("init_schema after migration");

        // Dump post-migration schema — any object whose SQL still references
        // `memories_old` is a dangling reference that will explode on the
        // next INSERT into `memories`.
        let dangling: Vec<(String, String, String)> = {
            let mut stmt = conn
                .prepare(
                    "SELECT type, name, sql FROM sqlite_master \
                      WHERE sql LIKE '%memories_old%'",
                )
                .unwrap();
            stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
                .unwrap()
                .filter_map(|r| r.ok())
                .collect()
        };
        assert!(
            dangling.is_empty(),
            "schema objects still reference memories_old after migration: {:?}",
            dangling
        );

        // A fresh insert post-migration must populate memory_canonical_state
        // via the canonical_ai trigger — this is what used to silently fail.
        conn.execute_batch(
            "INSERT INTO memories (id, layer, topic, summary, content, importance, source,
                 strength, decay_lambda, created_at, updated_at, last_accessed)
             VALUES ('post-mig-1', 'LTM', 't', 's', 'c', 'medium', 'proxy',
                 1.0, 0.0, '2026-04-20T00:00:00Z', '2026-04-20T00:00:00Z', '2026-04-20T00:00:00Z');",
        )
        .unwrap();

        let canonical: Option<String> = conn
            .query_row(
                "SELECT canonical_id FROM memory_canonical_state WHERE memory_id = 'post-mig-1'",
                [],
                |r| r.get(0),
            )
            .ok();
        assert_eq!(
            canonical.as_deref(),
            Some("post-mig-1"),
            "memories_canonical_ai trigger must fire on post-migration inserts"
        );

        // Pre-existing rows carried through the migration are backfilled.
        let backfilled: Option<String> = conn
            .query_row(
                "SELECT canonical_id FROM memory_canonical_state WHERE memory_id = 'legacy-1'",
                [],
                |r| r.get(0),
            )
            .ok();
        assert_eq!(backfilled.as_deref(), Some("legacy-1"));

        // FTS triggers must still be intact too — sanity check against future regressions.
        let fts_hit: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM memories_fts WHERE id = 'post-mig-1'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            fts_hit, 1,
            "memories_ai trigger must also survive migration"
        );
    }

    #[test]
    fn init_schema_creates_oauth_tables_and_initial_signing_key() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("init schema");

        for table in [
            "oauth_clients",
            "oauth_auth_codes",
            "oauth_grants",
            "oauth_signing_keys",
        ] {
            let count: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?1",
                    [table],
                    |row| row.get(0),
                )
                .expect("query sqlite_master");
            assert_eq!(count, 1, "{table} should exist");
        }

        let key_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM oauth_signing_keys", [], |row| {
                row.get(0)
            })
            .expect("query signing keys");
        assert_eq!(key_count, 1, "schema init should create one signing key");

        let secret_hex: String = conn
            .query_row(
                "SELECT secret_hex FROM oauth_signing_keys LIMIT 1",
                [],
                |row| row.get(0),
            )
            .expect("query signing key secret");
        assert_eq!(secret_hex.len(), 64, "secret should be 32 random bytes hex");
    }

    /// Replace the freshly created `oauth_clients` with the legacy shape
    /// that carried `UNIQUE` on `client_name`, at oauth schema version 1,
    /// with one client that has a grant and an auth code.
    fn seed_legacy_unique_oauth_clients(conn: &Connection) {
        conn.execute_batch(
            "PRAGMA foreign_keys = OFF;
             DROP TABLE oauth_clients;
             CREATE TABLE oauth_clients (
                client_id TEXT PRIMARY KEY,
                client_secret_hash TEXT,
                client_name TEXT NOT NULL UNIQUE,
                redirect_uris TEXT NOT NULL,
                grant_types TEXT NOT NULL,
                token_endpoint_auth_method TEXT NOT NULL CHECK(token_endpoint_auth_method IN ('none', 'client_secret_basic')),
                registered_at INTEGER NOT NULL,
                last_used_at INTEGER,
                revoked_at INTEGER
             );
             INSERT INTO oauth_clients (
                client_id, client_secret_hash, client_name, redirect_uris, grant_types,
                token_endpoint_auth_method, registered_at, last_used_at, revoked_at
             ) VALUES ('old-client', 'hash', 'Claude', '[\"https://a.example/cb\"]',
                       '[\"authorization_code\"]', 'client_secret_basic', 7, 8, NULL);
             INSERT INTO oauth_grants (
                grant_id, client_id, access_token_jti, access_expires_at,
                refresh_token_hash, refresh_token_fingerprint,
                refresh_expires_at, issued_at, revoked_at
             ) VALUES ('g1', 'old-client', 'jti1', 999999, 'rh', 'fp', 999999, 1, NULL);
             INSERT INTO oauth_auth_codes (
                code, client_id, redirect_uri, code_challenge, code_challenge_method,
                issued_at, expires_at, consumed_at
             ) VALUES ('code1', 'old-client', 'https://a.example/cb', 'ch', 'S256', 1, 2, NULL);
             UPDATE schema_migrations SET version = 1 WHERE name = 'oauth';
             PRAGMA foreign_keys = ON;",
        )
        .expect("seed legacy oauth_clients");
    }

    fn insert_oauth_client_named(
        conn: &Connection,
        id: &str,
        name: &str,
    ) -> rusqlite::Result<usize> {
        conn.execute(
            "INSERT INTO oauth_clients (
                client_id, client_secret_hash, client_name, redirect_uris, grant_types,
                token_endpoint_auth_method, registered_at, last_used_at, revoked_at
             ) VALUES (?1, NULL, ?2, '[]', '[]', 'none', 1, NULL, NULL)",
            [id, name],
        )
    }

    // A database whose `oauth_clients` carries UNIQUE on `client_name`
    // rejects every second registration under the same name (claude.ai
    // registers every connector as "Claude"); opening it rebuilds the table
    // (GitHub #6).
    #[test]
    fn legacy_unique_client_name_is_rebuilt_on_open() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("init schema");
        seed_legacy_unique_oauth_clients(&conn);
        assert!(
            insert_oauth_client_named(&conn, "dup", "Claude").is_err(),
            "the seeded legacy table must reproduce the UNIQUE failure"
        );

        init_schema(&conn, 4).expect("reopen heals the legacy table");

        insert_oauth_client_named(&conn, "new-1", "Claude").expect("same name registers");
        insert_oauth_client_named(&conn, "new-2", "Claude").expect("same name registers again");

        // The existing client and its children survive, column for column.
        let kept: (String, String, String, i64, Option<i64>) = conn
            .query_row(
                "SELECT client_secret_hash, redirect_uris, token_endpoint_auth_method,
                        registered_at, last_used_at
                 FROM oauth_clients WHERE client_id = 'old-client'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .expect("old client kept");
        assert_eq!(
            kept,
            (
                "hash".to_string(),
                "[\"https://a.example/cb\"]".to_string(),
                "client_secret_basic".to_string(),
                7,
                Some(8)
            )
        );
        let children: (i64, i64) = conn
            .query_row(
                "SELECT (SELECT COUNT(*) FROM oauth_grants WHERE client_id = 'old-client'),
                        (SELECT COUNT(*) FROM oauth_auth_codes WHERE client_id = 'old-client')",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(children, (1, 1));

        // Foreign keys are back on, intact, and still enforced.
        let fk_on: i64 = conn
            .query_row("PRAGMA foreign_keys", [], |r| r.get(0))
            .unwrap();
        assert_eq!(fk_on, 1);
        let violations: i64 = conn
            .query_row("SELECT COUNT(*) FROM pragma_foreign_key_check", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(violations, 0);
        assert!(
            conn.execute(
                "INSERT INTO oauth_grants (
                    grant_id, client_id, access_token_jti, access_expires_at,
                    refresh_token_hash, refresh_token_fingerprint,
                    refresh_expires_at, issued_at, revoked_at
                 ) VALUES ('g2', 'no-such-client', 'jti2', 1, 'rh', 'fp', 1, 1, NULL)",
                [],
            )
            .is_err(),
            "grants must still reference a real client"
        );
        let leftovers: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE name LIKE 'oauth_clients_%'
                    OR sql LIKE '%oauth_clients_new%'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(leftovers, 0);

        let version: i64 = conn
            .query_row(
                "SELECT version FROM schema_migrations WHERE name = 'oauth'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(version, OAUTH_SCHEMA_VERSION);

        // A further open is a no-op.
        init_schema(&conn, 4).expect("third open");
        let clients: i64 = conn
            .query_row("SELECT COUNT(*) FROM oauth_clients", [], |r| r.get(0))
            .unwrap();
        assert_eq!(clients, 3);
    }

    // A database that has never been through baseline bring-up and already
    // holds the legacy table: bring-up must not record the OAuth tables as
    // current and so hide the constraint from the heal.
    #[test]
    fn legacy_unique_client_name_is_rebuilt_on_first_open_of_a_pre_baseline_db() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        conn.execute_batch(
            "CREATE TABLE oauth_clients (
                client_id TEXT PRIMARY KEY,
                client_secret_hash TEXT,
                client_name TEXT NOT NULL UNIQUE,
                redirect_uris TEXT NOT NULL,
                grant_types TEXT NOT NULL,
                token_endpoint_auth_method TEXT NOT NULL CHECK(token_endpoint_auth_method IN ('none', 'client_secret_basic')),
                registered_at INTEGER NOT NULL,
                last_used_at INTEGER,
                revoked_at INTEGER
             );",
        )
        .expect("legacy table before any bring-up");
        insert_oauth_client_named(&conn, "old", "Claude").unwrap();

        init_schema(&conn, 4).expect("first open");

        insert_oauth_client_named(&conn, "new", "Claude").expect("same name registers");
        let version: i64 = conn
            .query_row(
                "SELECT version FROM schema_migrations WHERE name = 'oauth'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(version, OAUTH_SCHEMA_VERSION);
    }

    // A version-1 database without the legacy constraint is only stamped.
    #[test]
    fn oauth_v1_without_unique_client_name_is_stamped_untouched() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("init schema");
        insert_oauth_client_named(&conn, "a", "Claude").unwrap();
        let sql_before: String = conn
            .query_row(
                "SELECT sql FROM sqlite_master WHERE name = 'oauth_clients'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        conn.execute(
            "UPDATE schema_migrations SET version = 1 WHERE name = 'oauth'",
            [],
        )
        .unwrap();

        init_schema(&conn, 4).expect("reopen");

        let (sql_after, version): (String, i64) = conn
            .query_row(
                "SELECT (SELECT sql FROM sqlite_master WHERE name = 'oauth_clients'),
                        (SELECT version FROM schema_migrations WHERE name = 'oauth')",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(sql_after, sql_before);
        assert_eq!(version, OAUTH_SCHEMA_VERSION);
        insert_oauth_client_named(&conn, "b", "Claude").unwrap();
    }

    #[test]
    fn oauth_migration_revokes_legacy_grants_without_refresh_fingerprint() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        conn.execute_batch(
            "
            CREATE TABLE oauth_clients (
                client_id TEXT PRIMARY KEY,
                client_secret_hash TEXT,
                client_name TEXT NOT NULL,
                redirect_uris TEXT NOT NULL,
                grant_types TEXT NOT NULL,
                token_endpoint_auth_method TEXT NOT NULL,
                registered_at INTEGER NOT NULL,
                last_used_at INTEGER,
                revoked_at INTEGER
            );
            CREATE TABLE oauth_grants (
                grant_id TEXT PRIMARY KEY,
                client_id TEXT NOT NULL REFERENCES oauth_clients(client_id),
                access_token_jti TEXT NOT NULL UNIQUE,
                access_expires_at INTEGER NOT NULL,
                refresh_token_hash TEXT NOT NULL,
                refresh_expires_at INTEGER NOT NULL,
                issued_at INTEGER NOT NULL,
                revoked_at INTEGER
            );
            INSERT INTO oauth_clients (
                client_id, client_secret_hash, client_name, redirect_uris, grant_types,
                token_endpoint_auth_method, registered_at, last_used_at, revoked_at
            ) VALUES (
                'legacy-client', NULL, 'legacy', '[]', '[]', 'none', 1, NULL, NULL
            );
            INSERT INTO oauth_grants (
                grant_id, client_id, access_token_jti, access_expires_at,
                refresh_token_hash, refresh_expires_at, issued_at, revoked_at
            ) VALUES (
                'legacy-grant', 'legacy-client', 'legacy-jti', 999999,
                'legacy-hash', 999999, 1, NULL
            );
            ",
        )
        .expect("create legacy oauth schema");

        migrate_oauth_tables(&conn).expect("migrate oauth tables");

        let has_fingerprint: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM pragma_table_info('oauth_grants') WHERE name='refresh_token_fingerprint'",
                [],
                |row| row.get(0),
            )
            .expect("query migrated column");
        assert_eq!(has_fingerprint, 1);

        let index_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name='idx_oauth_grants_refresh_fingerprint'",
                [],
                |row| row.get(0),
            )
            .expect("query migrated index");
        assert_eq!(index_count, 1);

        let revoked_at: Option<i64> = conn
            .query_row(
                "SELECT revoked_at FROM oauth_grants WHERE grant_id = 'legacy-grant'",
                [],
                |row| row.get(0),
            )
            .expect("query legacy grant");
        assert!(
            revoked_at.is_some(),
            "legacy unindexed refresh grants must be revoked instead of kept on the slow path"
        );
    }

    // v0.31 candidate (Agent F4 / A-H2) — regression: re-running
    // `migrate_oauth_tables` after the initial run must be a fast no-op via
    // the `schema_migrations` version gate.  The strict assertion is that
    // re-runs do not perform an `UPDATE oauth_grants ... WHERE
    // refresh_token_fingerprint IS NULL` (which scaled linearly with grant
    // count under the v0.30.x path).
    #[test]
    fn oauth_migration_is_idempotent_via_version_gate() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");

        // First migration: bootstraps everything.
        migrate_oauth_tables(&conn).expect("first migrate");
        let version_after_first: i64 = conn
            .query_row(
                "SELECT version FROM schema_migrations WHERE name = 'oauth'",
                [],
                |row| row.get(0),
            )
            .expect("query schema version");
        assert_eq!(version_after_first, OAUTH_SCHEMA_VERSION);

        // Insert a valid grant (with fingerprint) so that re-runs would, in
        // the absence of the version gate, still execute the COUNT/UPDATE.
        conn.execute(
            "INSERT INTO oauth_clients (
                client_id, client_secret_hash, client_name, redirect_uris, grant_types,
                token_endpoint_auth_method, registered_at, last_used_at, revoked_at
            ) VALUES ('c', NULL, 'c', '[]', '[]', 'none', 1, NULL, NULL)",
            [],
        )
        .expect("insert client");
        conn.execute(
            "INSERT INTO oauth_grants (
                grant_id, client_id, access_token_jti, access_expires_at,
                refresh_token_hash, refresh_token_fingerprint,
                refresh_expires_at, issued_at, revoked_at
            ) VALUES ('g', 'c', 'jti', 999999, 'hash', 'fp', 999999, 1, NULL)",
            [],
        )
        .expect("insert grant");

        // Re-run a few times.  Each call must short-circuit via the version
        // gate.  We assert the grant's revoked_at stays NULL (no spurious
        // UPDATE) and the signing-key table has exactly one row.
        for _ in 0..5 {
            migrate_oauth_tables(&conn).expect("re-migrate");
        }
        let revoked_at: Option<i64> = conn
            .query_row(
                "SELECT revoked_at FROM oauth_grants WHERE grant_id = 'g'",
                [],
                |row| row.get(0),
            )
            .expect("query grant");
        assert!(
            revoked_at.is_none(),
            "fingerprint-backfill UPDATE must not run on re-migration"
        );
        let key_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM oauth_signing_keys", [], |row| {
                row.get(0)
            })
            .expect("query signing keys");
        assert_eq!(key_count, 1, "signing key must not be regenerated");
    }

    // v0.31 candidate (Agent F4 / A-H2) — perf stub.  Real coverage would
    // assert "1000 re-runs complete in < 100 ms" against a grants table of
    // ~10k rows, demonstrating the version-gate short-circuit.  Marked
    // `#[ignore]` because per-CI perf gates require coordinated infra
    // (warm-up, statistical bounds) — leave to Codex audit reviewer to
    // decide whether to wire into a `cargo bench` harness instead.
    #[test]
    #[ignore]
    fn oauth_migration_idempotent_replay_under_100ms() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        migrate_oauth_tables(&conn).expect("initial migrate");
        let start = std::time::Instant::now();
        for _ in 0..1000 {
            migrate_oauth_tables(&conn).expect("replay migrate");
        }
        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(100),
            "1000 idempotent re-migrations should complete in < 100ms; took {elapsed:?}"
        );
    }

    // ====================================================================
    // v0.38 schema-versioning framework (user_version + forward migrations)
    // ====================================================================

    fn column_exists(conn: &Connection, table: &str, col: &str) -> bool {
        conn.query_row(
            &format!("SELECT COUNT(*) FROM pragma_table_info('{table}') WHERE name = ?1"),
            [col],
            |r| r.get::<_, i64>(0),
        )
        .unwrap_or(0)
            > 0
    }

    #[test]
    fn fresh_db_stamps_baseline_version() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        assert_eq!(schema_user_version(&conn).unwrap(), 0);
        init_schema(&conn, 4).expect("init schema");
        assert_eq!(
            schema_user_version(&conn).unwrap(),
            max_known_schema_version(MIGRATIONS),
            "a fresh DB must be stamped at the highest known version \
             (baseline bring-up + every forward migration applied)"
        );
    }

    #[test]
    fn legacy_episodes_table_without_source_session_id_still_opens() {
        init_sqlite_vec();
        let file = tempfile::NamedTempFile::new().expect("tempfile");
        let conn = Connection::open(file.path()).expect("open");
        // The v0.4-era episodes table: no source_session_id (and none of the
        // later JSON columns either).
        conn.execute_batch(
            "CREATE TABLE episodes (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                outcome TEXT NOT NULL DEFAULT '',
                decisions TEXT NOT NULL DEFAULT '[]',
                concept_ids TEXT NOT NULL DEFAULT '[]',
                memory_ids TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            );",
        )
        .expect("legacy episodes table");
        init_schema(&conn, 4).expect("init schema must add the column before indexing it");
        assert!(column_exists(&conn, "episodes", "source_session_id"));
        let idx: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name='idx_episodes_source_session'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(idx, 1);
    }

    #[test]
    fn half_applied_column_groups_are_completed_on_the_next_open() {
        init_sqlite_vec();
        let file = tempfile::NamedTempFile::new().expect("tempfile");
        let conn = Connection::open(file.path()).expect("open");
        init_schema(&conn, 4).expect("fresh schema");
        // Simulate a crash that landed only the FIRST column of each group.
        conn.execute_batch(
            "ALTER TABLE memories DROP COLUMN archival_claim_token;
             ALTER TABLE memories DROP COLUMN needs_archival_summary;
             ALTER TABLE concepts DROP COLUMN living_summary_source_revision;
             ALTER TABLE concept_links DROP COLUMN valid_until;
             PRAGMA user_version = 0;",
        )
        .expect("drop second columns");
        init_schema(&conn, 4).expect("reopen");
        for (table, column) in [
            ("memories", "archival_claim_token"),
            ("memories", "needs_archival_summary"),
            ("concepts", "living_summary_source_revision"),
            ("concept_links", "valid_until"),
        ] {
            assert!(
                column_exists(&conn, table, column),
                "{table}.{column} must be re-added even though its group's probe column exists"
            );
        }
    }

    #[test]
    fn legacy_db_brings_up_and_stamps_baseline() {
        let file = seed_pre_proxy_db();
        let conn = Connection::open(file.path()).expect("open");
        assert_eq!(
            schema_user_version(&conn).unwrap(),
            0,
            "a pre-framework DB starts at user_version 0"
        );
        init_schema(&conn, 4).expect("init schema on legacy db");
        assert_eq!(
            schema_user_version(&conn).unwrap(),
            max_known_schema_version(MIGRATIONS),
            "legacy bring-up must stamp baseline then apply every forward migration"
        );
        // The bring-up actually ran (migrate_source_check widened the source
        // CHECK), so a 'proxy'-sourced insert is now accepted.
        conn.execute_batch(
            "INSERT INTO memories (id, layer, topic, summary, content, importance, source,
                 strength, decay_lambda, created_at, updated_at, last_accessed)
             VALUES ('proxy-1', 'LTM', 't', 's', 'c', 'medium', 'proxy',
                 1.0, 0.0, '2026-04-20T00:00:00Z', '2026-04-20T00:00:00Z', '2026-04-20T00:00:00Z');",
        )
        .expect("proxy source must be allowed after bring-up");
    }

    /// THE discriminating test for the whole framework: a column dropped by a
    /// forward migration must NOT be silently re-added by `init_schema`'s
    /// legacy probe-then-ALTER bring-up on the next open. If this fails, the
    /// resurrection-safety invariant is broken and rename/type-change/drop
    /// migrations are unsafe.
    #[test]
    fn migration_drop_column_is_not_resurrected() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");

        fn drop_cluster_id(c: &Connection) -> ReinResult<()> {
            c.execute_batch("ALTER TABLE memories DROP COLUMN cluster_id")?;
            Ok(())
        }
        let migrations = &[Migration {
            version: BASELINE_SCHEMA_VERSION + 1,
            name: "drop_cluster_id",
            up: drop_cluster_id,
            idempotent: false, // DROP COLUMN — must be serialized.
        }];

        // First open: bring up to baseline (which creates `cluster_id`), then
        // the forward migration drops it.
        init_schema_with_migrations(&conn, 4, migrations).expect("first open");
        assert_eq!(
            schema_user_version(&conn).unwrap(),
            BASELINE_SCHEMA_VERSION + 1
        );
        assert!(
            !column_exists(&conn, "memories", "cluster_id"),
            "forward migration should have dropped cluster_id"
        );

        // Second open on the same DB: bring-up is gated out (>= baseline). The
        // dropped column must stay gone.
        init_schema_with_migrations(&conn, 4, migrations).expect("second open");
        assert!(
            !column_exists(&conn, "memories", "cluster_id"),
            "init_schema must NOT resurrect a column dropped by a forward migration"
        );
    }

    /// Snapshot every core (non-shadow) table and its column set for a fresh
    /// baseline DB. FTS5/vec0 auto-shadow tables are excluded — their internal
    /// DDL is sqlite-version dependent.
    #[cfg(test)]
    fn baseline_schema_snapshot(conn: &Connection) -> String {
        let mut names: Vec<String> = conn
            .prepare("SELECT name FROM sqlite_master WHERE type IN ('table') AND name NOT LIKE 'sqlite_%'")
            .unwrap()
            .query_map([], |r| r.get::<_, String>(0))
            .unwrap()
            .filter_map(|r| r.ok())
            .filter(|n| !n.contains("_fts") && !n.starts_with("vec_"))
            .collect();
        names.sort();
        let mut out = String::new();
        for t in &names {
            let mut cols: Vec<String> = conn
                .prepare(&format!("SELECT name FROM pragma_table_info('{t}')"))
                .unwrap()
                .query_map([], |r| r.get::<_, String>(0))
                .unwrap()
                .filter_map(|r| r.ok())
                .collect();
            cols.sort();
            out.push_str(&format!("{t}: {}\n", cols.join(", ")));
        }
        out
    }

    /// v1.0 SCHEMA FREEZE: the set of core tables and their columns is pinned.
    /// Any column/table add/drop/rename outside a forward `Migration` breaks
    /// this test — enforcing the 1.0 contract that all schema evolution goes
    /// through `MIGRATIONS`. If a change is intentional, author a forward
    /// migration and update `GOLDEN` to match.
    #[test]
    fn baseline_schema_is_frozen() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("init schema");
        let snapshot = baseline_schema_snapshot(&conn);
        // Frozen at v1.0 (2026-05-30). Update ONLY alongside a forward Migration.
        const GOLDEN: &str = "\
cluster_centroids: centroid, cluster_id, cluster_version, dims
cold_archive: archived_at, content, memory_id
concept_links: created_at, id, relation, source_id, target_id, valid_from, valid_until, weight
concept_revisions: concept_id, confidence, created_at, definition, episode_id, id, labels, revision, source_memory_ids
concept_summary_instances: concept_id, refreshed_at, summary_id, summary_text
concepts: confidence, created_at, definition, id, labels, last_episode_id, living_summary, living_summary_id, living_summary_source_revision, living_summary_updated_at, memoir_id, name, revision, source_memory_ids, updated_at
consumer_offsets: consumer, last_event_id, updated_at
cron_claims: claim_token, claimed_at, event_type, stamp_hash, surface_id
dedup_decisions: canonical_id, confidence, conflict_detected, created_at, embedding_score, id, lexical_score, loser_id, merged_summary, novel_facts, operator, payload, reason, relation, reversible, winner_id
embed_cache: created_at, embedding, query_hash
episodes: concept_ids, created_at, decisions, id, important_paths, involved_agents, memory_ids, outcome, primary_topics, source_session_id, tags, temporal_keywords, title
feedback_events: concept_id, event_type, id, memory_id, payload, query, query_type, request_id, topic, ts
hub_audit: action, at, device_id, origin_id, rev, seq
hub_devices: created_at, device_id, last_push_at, name, revoked_at, token_hash
hub_groups: group_key, memory_id
hub_outbox: enqueued_at, forgotten, memory_id, seq, supersedes
hub_sent: content_hash, memory_id, sent_at
hub_state: key, value
hub_upload_contributors: agent, device_id, first_seen, last_seen, origin, origin_id, project
hub_uploads: content, created_at, device_id, group_key, importance, keywords, origin_id, received_at, removed_at, rev, source, state, summary, topic, updated_at
judge_call_ledger: id, status, ts
memoirs: created_at, description, id, name, updated_at
memories: access_count, archival_claim_token, archival_summary, archival_summary_at, archival_summary_version, cluster_id, concept_ids, content, created_at, decay_lambda, id, importance, in_progress_archival_summary_at, in_progress_resummerize_at, keywords, last_accessed, last_resummarized_at, last_too_large_at, layer, needs_archival_summary, needs_resummerize, needs_vec_dedup, related_ids, source, status, strength, summary, superseded_by, tier, topic, updated_at
memory_canonical_state: canonical_id, contradiction_score, dedup_confidence, last_merged_at, memory_id, merge_count, source_diversity, support_count
memory_evidence: canonical_id, content, created_at, id, imported_at, keywords, memory_id, source, source_topic, summary
memory_provenance: agent, first_seen, last_seen, memory_id, origin, project
memory_triple_meta: content_hash, extracted_at, extractor_version, memory_id
memory_triples: confidence, created_at, memory_id, object, predicate, subject
metadata: key, value
oauth_auth_codes: client_id, code, code_challenge, code_challenge_method, consumed_at, expires_at, issued_at, redirect_uri
oauth_clients: client_id, client_name, client_secret_hash, grant_types, last_used_at, redirect_uris, registered_at, revoked_at, token_endpoint_auth_method
oauth_grants: access_expires_at, access_token_jti, client_id, grant_id, issued_at, refresh_expires_at, refresh_token_fingerprint, refresh_token_hash, revoked_at
oauth_signing_keys: created_at, kid, rotated_at, secret_hex
pending_grayzone_jobs: candidate_id, created_at, id, result_id, sim
resummerize_runs: canonical_id, created_at, error, finished_at, id, input_canonical_chars, input_evidence_count, llm_backend, output_chars, output_hash, status, target_bytes, violations
schema_migrations: applied_at, name, version
session_artifacts: artifact_kind, created_at, ended_at, episode_id, id, is_subagent, schema_version, session_id, source_agent, source_label, started_at, summary, title, transcript_json, transcript_text, turn_count";
        assert_eq!(
            snapshot.trim(),
            GOLDEN.trim(),
            "v1.0 schema changed outside a Migration. If intentional, author a \
             forward Migration and update GOLDEN.\nACTUAL:\n{snapshot}"
        );
    }

    /// A migration that fails mid-way must roll back BOTH its DDL and the
    /// `user_version` bump — they share one transaction.
    #[test]
    fn failed_migration_rolls_back_ddl_and_version_together() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");

        fn half_then_fail(c: &Connection) -> ReinResult<()> {
            c.execute_batch("CREATE TABLE migration_partial (x INTEGER)")?;
            Err(ReinError::Config("simulated migration failure".into()))
        }
        let migrations = &[Migration {
            version: BASELINE_SCHEMA_VERSION + 1,
            name: "half_then_fail",
            up: half_then_fail,
            idempotent: false,
        }];

        let result = init_schema_with_migrations(&conn, 4, migrations);
        assert!(
            result.is_err(),
            "a failing migration must surface the error"
        );
        assert_eq!(
            schema_user_version(&conn).unwrap(),
            BASELINE_SCHEMA_VERSION,
            "user_version must NOT advance when the migration fails"
        );
        let leaked: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='migration_partial'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            leaked, 0,
            "DDL from a failed migration must roll back with the version bump"
        );
    }

    #[test]
    fn downgrade_guard_refuses_newer_database() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("init schema");
        // Simulate a DB stamped by a future rein build.
        set_schema_user_version(&conn, max_known_schema_version(MIGRATIONS) + 5).unwrap();
        match init_schema(&conn, 4) {
            Err(ReinError::Config(msg)) => assert!(
                msg.contains("newer than this rein build"),
                "unexpected downgrade error message: {msg}"
            ),
            other => panic!("expected a Config downgrade error, got {other:?}"),
        }
    }

    #[test]
    fn forward_migration_applies_exactly_once() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");

        // No IF NOT EXISTS: a second application would error "table already
        // exists", so a clean second open proves the runner ran it once.
        fn create_marker(c: &Connection) -> ReinResult<()> {
            c.execute_batch("CREATE TABLE migration_marker (x INTEGER)")?;
            Ok(())
        }
        let migrations = &[Migration {
            version: BASELINE_SCHEMA_VERSION + 1,
            name: "create_marker",
            up: create_marker,
            idempotent: false,
        }];

        init_schema_with_migrations(&conn, 4, migrations).expect("first open");
        init_schema_with_migrations(&conn, 4, migrations)
            .expect("second open must skip the already-applied migration");
        assert_eq!(
            schema_user_version(&conn).unwrap(),
            BASELINE_SCHEMA_VERSION + 1
        );
        let marker: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='migration_marker'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(marker, 1, "migration table must exist exactly once");
    }

    #[test]
    fn add_column_idempotent_swallows_duplicate_but_propagates_real_errors() {
        let conn = Connection::open_in_memory().expect("open memory db");
        conn.execute_batch("CREATE TABLE t (a INTEGER)").unwrap();

        // New column → succeeds.
        add_column_idempotent(&conn, "ALTER TABLE t ADD COLUMN b INTEGER").unwrap();
        // Same column again → "duplicate column name" → benign, swallowed.
        add_column_idempotent(&conn, "ALTER TABLE t ADD COLUMN b INTEGER")
            .expect("duplicate-column race must be swallowed");
        // A genuine error (missing table) must fail loud, NOT be swallowed.
        assert!(
            add_column_idempotent(&conn, "ALTER TABLE no_such_table ADD COLUMN z INTEGER").is_err(),
            "non-duplicate ALTER errors must propagate"
        );
    }

    /// A migration at or below the DB's current `user_version` must never have
    /// its `up` re-run — covers the idempotent-skip path and guards the
    /// double-checked-lock recheck added for concurrent first-open (a peer that
    /// applied the migration between our pre-lock read and the write lock).
    #[test]
    fn already_applied_migration_is_not_reapplied() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("init schema");

        // Stamp the DB as if version BASELINE+1 was already applied.
        set_schema_user_version(&conn, BASELINE_SCHEMA_VERSION + 1).unwrap();

        // `up` always errors; a correct skip never calls it.
        fn poison(_c: &Connection) -> ReinResult<()> {
            Err(ReinError::Config(
                "migration up must not run when already applied".into(),
            ))
        }
        let migrations = &[Migration {
            version: BASELINE_SCHEMA_VERSION + 1,
            name: "poison",
            up: poison,
            idempotent: false,
        }];

        apply_migrations(&conn, migrations)
            .expect("an already-applied migration must be skipped, not re-run");
        assert_eq!(
            schema_user_version(&conn).unwrap(),
            BASELINE_SCHEMA_VERSION + 1
        );
    }

    /// File-backed DB exercises the `MigrationLock` flock path (the in-memory
    /// tests skip it: `:memory:` takes no lock). First open stamps baseline and
    /// drops the lock cleanly; the sidecar exists; a second open is a clean
    /// no-op (re-acquire + release, version unchanged).
    #[test]
    fn file_db_init_schema_takes_and_releases_migration_lock() {
        init_sqlite_vec();
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = dir.path().join("rein-miglock-test.db");
        {
            let conn = Connection::open(&db).expect("open file db");
            init_schema(&conn, 4).expect("first init on a file db");
            assert_eq!(
                schema_user_version(&conn).unwrap(),
                max_known_schema_version(MIGRATIONS)
            );
        }
        let lock = std::path::PathBuf::from(format!("{}.migrate.lock", db.display()));
        assert!(
            lock.exists(),
            "migration lock sidecar should exist next to a file-backed DB"
        );
        // Second open: the lock is re-acquired and released, bring-up is skipped
        // (version already at baseline), and no error surfaces.
        let conn2 = Connection::open(&db).expect("reopen file db");
        init_schema(&conn2, 4).expect("second init must be a clean no-op");
        assert_eq!(
            schema_user_version(&conn2).unwrap(),
            max_known_schema_version(MIGRATIONS)
        );
    }

    /// Drives the REAL `MIGRATIONS` const (not a synthetic slice): the first
    /// forward migration (v2) must create `memory_triples` and stamp
    /// user_version to the max known version. Fails loudly if v2 is unwired.
    #[test]
    fn migration_creates_memory_triples_and_stamps_v2() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("init schema with real MIGRATIONS");
        assert!(
            max_known_schema_version(MIGRATIONS) >= 2,
            "the v2 memory_triples migration must be wired into MIGRATIONS"
        );
        assert_eq!(
            schema_user_version(&conn).unwrap(),
            max_known_schema_version(MIGRATIONS),
            "init must stamp the max known version after applying forward migrations"
        );
        let table: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='memory_triples'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(table, 1, "memory_triples table must exist after migration");
        let idx: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name='idx_memory_triples_subject'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(idx, 1, "the subject index must exist after migration");
    }

    /// Drives the REAL `MIGRATIONS` const: the v3 forward migration must
    /// create `memory_triple_meta` (the #A5 reuse-reader stamp table) and the
    /// stamped version must reach at least 3. Also exercises the v2→v3
    /// upgrade path: a DB stamped at v2 (one release behind) must come out of
    /// `init_schema` with the meta table and the max known version.
    #[test]
    fn migration_v3_creates_triple_meta_and_upgrades_v2_db() {
        init_sqlite_vec();
        assert!(
            max_known_schema_version(MIGRATIONS) >= 3,
            "the v3 memory_triple_meta migration must be wired into MIGRATIONS"
        );

        // Fresh DB: both forward migrations apply in order.
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("init schema with real MIGRATIONS");
        let table: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='memory_triple_meta'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(table, 1, "memory_triple_meta must exist after migration");

        // v2-era DB (v1.0/v1.1 release): wind the stamp back to 2 and drop the
        // meta table to simulate, then re-open — only v3 should apply.
        conn.execute_batch("DROP TABLE memory_triple_meta").unwrap();
        set_schema_user_version(&conn, 2).unwrap();
        init_schema(&conn, 4).expect("re-init on a v2-stamped DB");
        assert_eq!(
            schema_user_version(&conn).unwrap(),
            max_known_schema_version(MIGRATIONS),
            "v2→v3 upgrade must stamp the max known version"
        );
        let table: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='memory_triple_meta'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(table, 1, "v2→v3 upgrade must create memory_triple_meta");
    }

    /// `(memory_id, agent, project, first_seen, last_seen)` of every row.
    /// Everything these tests read was written by the backfill, so each row
    /// must say so.
    fn provenance_rows(conn: &Connection) -> Vec<(String, String, String, String, String)> {
        conn.prepare(
            "SELECT memory_id, agent, project, first_seen, last_seen, origin \
             FROM memory_provenance ORDER BY memory_id, agent, project",
        )
        .unwrap()
        .query_map([], |r| {
            let origin: String = r.get(5)?;
            assert_eq!(origin, "backfill");
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
        })
        .unwrap()
        .map(|r| r.unwrap())
        .collect()
    }

    fn insert_memory_with_keywords(conn: &Connection, id: &str, created_at: &str, keywords: &str) {
        conn.execute(
            "INSERT INTO memories (id, layer, topic, summary, content, keywords, importance, \
             source, decay_lambda, created_at, updated_at, last_accessed) \
             VALUES (?1, 'LTM', 't', 's', 'c', ?2, 'medium', 'manual', 0.02, ?3, ?3, ?3)",
            rusqlite::params![id, keywords, created_at],
        )
        .expect("insert memory");
    }

    fn insert_evidence_with_keywords(
        conn: &Connection,
        id: &str,
        canonical_id: &str,
        created_at: &str,
        keywords: &str,
    ) {
        conn.execute(
            "INSERT INTO memory_evidence (id, canonical_id, source_topic, summary, content, \
             keywords, source, created_at, imported_at) \
             VALUES (?1, ?2, 't', 's', 'c', ?3, 'hook', ?4, ?4)",
            rusqlite::params![id, canonical_id, keywords, created_at],
        )
        .expect("insert evidence");
    }

    /// A v4 database (rein 1.5.x) carries agent labels only as `agent:<label>`
    /// keywords. The v5 migration must turn them into provenance rows, survive
    /// keyword columns that are not a JSON array, and leave existing rows
    /// alone when it runs again.
    #[test]
    fn provenance_backfill_reads_agent_keywords_from_memories_and_evidence() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema_with_migrations(&conn, 4, &MIGRATIONS[..3]).expect("initialize through v4");
        assert_eq!(schema_user_version(&conn).unwrap(), 4);

        let t1 = "2026-01-01T00:00:00+00:00";
        let t2 = "2026-02-01T00:00:00+00:00";
        insert_memory_with_keywords(
            &conn,
            "m1",
            t1,
            r#"["rust","agent:codex","agent:claude-code:Explore@a5521bf0"]"#,
        );
        insert_evidence_with_keywords(&conn, "e1", "m1", t2, r#"["agent:grok-build"]"#);
        // The same label again on a later evidence row widens last_seen only.
        insert_evidence_with_keywords(&conn, "e2", "m1", t2, r#"["agent:Codex@run7"]"#);
        // Rows the backfill must skip without failing the migration.
        insert_memory_with_keywords(&conn, "bad-json", t1, "agent:codex, not json");
        insert_memory_with_keywords(&conn, "object", t1, r#"{"k":"agent:codex"}"#);
        insert_memory_with_keywords(&conn, "scalar", t1, r#""agent:codex""#);
        insert_memory_with_keywords(
            &conn,
            "odd-elements",
            t1,
            r#"[7, null, ["agent:nested"], "agent:", "agent:unknown-agent", "Agent:upper", "xagent:codex"]"#,
        );
        insert_evidence_with_keywords(&conn, "e3", "m1", t2, "{broken");

        init_schema(&conn, 4).expect("apply v5");
        assert_eq!(
            schema_user_version(&conn).unwrap(),
            max_known_schema_version(MIGRATIONS)
        );
        let row = |agent: &str, first: &str, last: &str| {
            (
                "m1".to_string(),
                agent.to_string(),
                String::new(),
                first.to_string(),
                last.to_string(),
            )
        };
        let expected = vec![
            row("claude-code:explore", t1, t1),
            row("codex", t1, t2),
            row("grok-build", t2, t2),
        ];
        assert_eq!(provenance_rows(&conn), expected);

        // Running the migration body again changes nothing, including a row
        // a live write has moved since.
        conn.execute(
            "UPDATE memory_provenance SET last_seen = '2026-03-01T00:00:00+00:00' \
             WHERE memory_id = 'm1' AND agent = 'grok-build'",
            [],
        )
        .unwrap();
        create_memory_provenance(&conn).expect("second run of the migration body");
        let mut expected_after = expected.clone();
        expected_after[2].4 = "2026-03-01T00:00:00+00:00".to_string();
        assert_eq!(provenance_rows(&conn), expected_after);

        // Same through the open path with the version wound back to 4.
        set_schema_user_version(&conn, 4).unwrap();
        init_schema(&conn, 4).expect("re-apply v5");
        assert_eq!(provenance_rows(&conn), expected_after);
        let triggers: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master \
                 WHERE type = 'trigger' AND name = 'memory_provenance_memories_ad'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(triggers, 1);
    }

    fn insert_canonical_pointer(conn: &Connection, memory_id: &str, canonical_id: Option<&str>) {
        conn.execute(
            "INSERT INTO memory_canonical_state (memory_id, canonical_id) VALUES (?1, ?2) \
             ON CONFLICT(memory_id) DO UPDATE SET canonical_id = excluded.canonical_id",
            rusqlite::params![memory_id, canonical_id],
        )
        .expect("insert canonical state");
    }

    /// A memory superseded before v5 keeps its `agent:` keyword on its own
    /// row; the canonical that replaced it never received the label. The
    /// backfill must carry it to the canonical, through unflattened chains
    /// too, and a second run must change nothing.
    #[test]
    fn provenance_backfill_carries_superseded_labels_to_the_canonical() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema_with_migrations(&conn, 4, &MIGRATIONS[..3]).expect("initialize through v4");
        assert_eq!(schema_user_version(&conn).unwrap(), 4);

        let t1 = "2026-01-01T00:00:00+00:00";
        let t2 = "2026-02-01T00:00:00+00:00";
        let t3 = "2026-03-01T00:00:00+00:00";
        // A superseded by B.
        insert_memory_with_keywords(&conn, "a", t1, r#"["agent:codex"]"#);
        insert_memory_with_keywords(&conn, "b", t2, r#"["agent:claude-code"]"#);
        insert_canonical_pointer(&conn, "a", Some("b"));
        // Evidence that still hangs off the superseded row follows it.
        insert_evidence_with_keywords(&conn, "e1", "a", t3, r#"["agent:grok-build"]"#);
        // A chain written before supersede chains were flattened:
        // x -> y -> z, each pointing one hop on. Both carry the same label
        // as z at different times.
        insert_memory_with_keywords(&conn, "x", t1, r#"["agent:codex"]"#);
        insert_memory_with_keywords(&conn, "y", t2, r#"["agent:cursor"]"#);
        insert_memory_with_keywords(&conn, "z", t3, r#"["agent:codex"]"#);
        insert_canonical_pointer(&conn, "x", Some("y"));
        insert_canonical_pointer(&conn, "y", Some("z"));
        // Pointers that must not copy anything: to itself, to nothing.
        insert_memory_with_keywords(&conn, "self", t1, r#"["agent:codex"]"#);
        insert_canonical_pointer(&conn, "self", Some("self"));
        insert_memory_with_keywords(&conn, "loose", t1, r#"["agent:codex"]"#);
        insert_canonical_pointer(&conn, "loose", None);
        // A two-row cycle must not hang the migration.
        insert_memory_with_keywords(&conn, "p", t1, r#"["agent:codex"]"#);
        insert_memory_with_keywords(&conn, "q", t2, r#"["agent:cursor"]"#);
        insert_canonical_pointer(&conn, "p", Some("q"));
        insert_canonical_pointer(&conn, "q", Some("p"));

        init_schema(&conn, 4).expect("apply v5");

        let row = |id: &str, agent: &str, first: &str, last: &str| {
            (
                id.to_string(),
                agent.to_string(),
                String::new(),
                first.to_string(),
                last.to_string(),
            )
        };
        let expected = vec![
            row("a", "codex", t1, t1),
            row("a", "grok-build", t3, t3),
            row("b", "claude-code", t2, t2),
            row("b", "codex", t1, t1),
            row("b", "grok-build", t3, t3),
            row("loose", "codex", t1, t1),
            row("p", "codex", t1, t1),
            row("p", "cursor", t2, t2),
            row("q", "codex", t1, t1),
            row("q", "cursor", t2, t2),
            row("self", "codex", t1, t1),
            row("x", "codex", t1, t1),
            row("y", "codex", t1, t1),
            row("y", "cursor", t2, t2),
            row("z", "codex", t1, t3),
            row("z", "cursor", t2, t2),
        ];
        assert_eq!(provenance_rows(&conn), expected);

        create_memory_provenance(&conn).expect("second run of the migration body");
        assert_eq!(provenance_rows(&conn), expected);
        set_schema_user_version(&conn, 4).unwrap();
        init_schema(&conn, 4).expect("re-apply v5");
        assert_eq!(provenance_rows(&conn), expected);
    }

    fn set_superseded_by(conn: &Connection, memory_id: &str, superseded_by: &str) {
        let rows = conn
            .execute(
                "UPDATE memories SET superseded_by = ?2 WHERE id = ?1",
                rusqlite::params![memory_id, superseded_by],
            )
            .expect("set superseded_by");
        assert_eq!(rows, 1);
    }

    /// Not every superseded row has a canonical-state pointer: older
    /// releases wrote only `memories.superseded_by`, or left the state row
    /// NULL or pointing at itself. The backfill must follow that link too.
    #[test]
    fn provenance_backfill_follows_superseded_by_without_a_canonical_pointer() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema_with_migrations(&conn, 4, &MIGRATIONS[..3]).expect("initialize through v4");
        assert_eq!(schema_user_version(&conn).unwrap(), 4);

        let t1 = "2026-01-01T00:00:00+00:00";
        let t2 = "2026-02-01T00:00:00+00:00";
        let t3 = "2026-03-01T00:00:00+00:00";
        // The only link is `superseded_by`: no state row at all.
        insert_memory_with_keywords(&conn, "a", t1, r#"["agent:codex"]"#);
        insert_memory_with_keywords(&conn, "b", t2, r#"["agent:claude-code"]"#);
        set_superseded_by(&conn, "a", "b");
        // State row present but NULL.
        insert_memory_with_keywords(&conn, "c", t1, r#"["agent:cursor"]"#);
        insert_memory_with_keywords(&conn, "d", t2, "[]");
        set_superseded_by(&conn, "c", "d");
        insert_canonical_pointer(&conn, "c", None);
        // State row pointing at the row itself.
        insert_memory_with_keywords(&conn, "e", t1, r#"["agent:grok-build"]"#);
        insert_memory_with_keywords(&conn, "f", t2, "[]");
        set_superseded_by(&conn, "e", "f");
        insert_canonical_pointer(&conn, "e", Some("e"));
        // A real canonical pointer wins over `superseded_by`.
        insert_memory_with_keywords(&conn, "g", t1, r#"["agent:codex"]"#);
        insert_memory_with_keywords(&conn, "h", t2, "[]");
        insert_memory_with_keywords(&conn, "i", t3, "[]");
        set_superseded_by(&conn, "g", "h");
        insert_canonical_pointer(&conn, "g", Some("i"));
        // A chain held together by `superseded_by` alone: x -> y -> z.
        insert_memory_with_keywords(&conn, "x", t1, r#"["agent:codex"]"#);
        insert_memory_with_keywords(&conn, "y", t2, r#"["agent:cursor"]"#);
        insert_memory_with_keywords(&conn, "z", t3, "[]");
        set_superseded_by(&conn, "x", "y");
        set_superseded_by(&conn, "y", "z");
        // A `superseded_by` cycle, a self link and a dangling link must not
        // hang or fail the migration.
        insert_memory_with_keywords(&conn, "p", t1, r#"["agent:codex"]"#);
        insert_memory_with_keywords(&conn, "q", t2, r#"["agent:cursor"]"#);
        set_superseded_by(&conn, "p", "q");
        set_superseded_by(&conn, "q", "p");
        insert_memory_with_keywords(&conn, "self", t1, r#"["agent:codex"]"#);
        set_superseded_by(&conn, "self", "self");
        insert_memory_with_keywords(&conn, "dangling", t1, r#"["agent:codex"]"#);
        set_superseded_by(&conn, "dangling", "no-such-memory");

        init_schema(&conn, 4).expect("apply v5");

        let row = |id: &str, agent: &str, first: &str, last: &str| {
            (
                id.to_string(),
                agent.to_string(),
                String::new(),
                first.to_string(),
                last.to_string(),
            )
        };
        let expected = vec![
            row("a", "codex", t1, t1),
            row("b", "claude-code", t2, t2),
            row("b", "codex", t1, t1),
            row("c", "cursor", t1, t1),
            row("d", "cursor", t1, t1),
            row("dangling", "codex", t1, t1),
            row("e", "grok-build", t1, t1),
            row("f", "grok-build", t1, t1),
            row("g", "codex", t1, t1),
            row("i", "codex", t1, t1),
            row("p", "codex", t1, t1),
            row("p", "cursor", t2, t2),
            row("q", "codex", t1, t1),
            row("q", "cursor", t2, t2),
            row("self", "codex", t1, t1),
            row("x", "codex", t1, t1),
            row("y", "codex", t1, t1),
            row("y", "cursor", t2, t2),
            row("z", "codex", t1, t1),
            row("z", "cursor", t2, t2),
        ];
        assert_eq!(provenance_rows(&conn), expected);

        create_memory_provenance(&conn).expect("second run of the migration body");
        assert_eq!(provenance_rows(&conn), expected);
        set_schema_user_version(&conn, 4).unwrap();
        init_schema(&conn, 4).expect("re-apply v5");
        assert_eq!(provenance_rows(&conn), expected);
    }

    fn hub_trigger_sql(conn: &Connection) -> Vec<(String, String)> {
        conn.prepare(
            "SELECT name, sql FROM sqlite_master \
             WHERE type = 'trigger' AND name LIKE 'hub_outbox_%' ORDER BY name",
        )
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .map(|r| r.unwrap())
        .collect()
    }

    fn hub_rows(conn: &Connection) -> Vec<String> {
        let mut out = Vec::new();
        for sql in [
            "SELECT key || '=' || value FROM hub_state ORDER BY key",
            "SELECT memory_id || '|' || seq || '|' || forgotten || '|' || supersedes \
             || '|' || enqueued_at FROM hub_outbox ORDER BY memory_id",
            "SELECT memory_id || '|' || content_hash || '|' || sent_at \
             FROM hub_sent ORDER BY memory_id",
        ] {
            out.extend(
                conn.prepare(sql)
                    .unwrap()
                    .query_map([], |r| r.get::<_, String>(0))
                    .unwrap()
                    .map(|r| r.unwrap()),
            );
        }
        out
    }

    /// The v6 migration creates the hub tables, the outbox index and the
    /// four marking triggers on a v5 database that already holds memories,
    /// marks nothing while doing so, and changes nothing when it runs again.
    #[test]
    fn hub_outbox_migration_creates_tables_and_triggers_and_is_idempotent() {
        init_sqlite_vec();
        // Through v6 only: the tables of later versions are not this
        // migration's.
        let through_v6 = &MIGRATIONS[..5];
        assert_eq!(max_known_schema_version(through_v6), 6);
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema_with_migrations(&conn, 4, &MIGRATIONS[..4]).expect("initialize through v5");
        assert_eq!(schema_user_version(&conn).unwrap(), 5);
        insert_memory_with_keywords(&conn, "m1", "2026-01-01T00:00:00+00:00", "[]");

        init_schema_with_migrations(&conn, 4, through_v6).expect("apply v6");
        assert_eq!(schema_user_version(&conn).unwrap(), 6);
        let objects = |kind: &str, pattern: &str| -> Vec<String> {
            conn.prepare(
                "SELECT name FROM sqlite_master WHERE type = ?1 AND name LIKE ?2 ORDER BY name",
            )
            .unwrap()
            .query_map(rusqlite::params![kind, pattern], |r| r.get(0))
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
        };
        assert_eq!(
            objects("table", "hub_%"),
            ["hub_outbox", "hub_sent", "hub_state"]
        );
        assert_eq!(objects("index", "idx_hub_%"), ["idx_hub_outbox_seq_id"]);
        assert_eq!(
            objects("trigger", "hub_%"),
            [
                "hub_outbox_memories_ad",
                "hub_outbox_memories_ai",
                "hub_outbox_memories_au",
                "hub_outbox_provenance_ai",
            ]
        );
        assert!(
            hub_rows(&conn).is_empty(),
            "the migration itself marks nothing and sets no state"
        );

        // Trigger SQL carries no conflict clause and no upsert, and every
        // trigger is gated on the switch.
        let triggers = hub_trigger_sql(&conn);
        for (name, sql) in &triggers {
            let upper = sql.to_uppercase();
            for banned in [
                "OR IGNORE",
                "OR REPLACE",
                "ON CONFLICT",
                "OR ABORT",
                "OR FAIL",
            ] {
                assert!(!upper.contains(banned), "{name} contains {banned}");
            }
            assert!(
                sql.contains("(SELECT value FROM hub_state WHERE key = 'enabled') = '1'"),
                "{name} is not gated on the switch"
            );
        }

        // Rows written since survive a second run of the body and a replay
        // through the open path with the version wound back.
        conn.execute_batch(
            "INSERT INTO hub_state (key, value) VALUES ('enabled', '1'), ('rev', '17');
             INSERT INTO hub_sent (memory_id, content_hash, sent_at) VALUES ('m1', 'h', 't');",
        )
        .unwrap();
        insert_memory_with_keywords(&conn, "m2", "2026-01-01T00:00:00+00:00", "[]");
        conn.execute(
            "UPDATE hub_outbox SET forgotten = 1, supersedes = '[\"m1\"]' WHERE memory_id = 'm2'",
            [],
        )
        .unwrap();
        let rows = hub_rows(&conn);
        assert_eq!(rows.len(), 4, "{rows:?}");

        create_hub_outbox(&conn).expect("second run of the migration body");
        assert_eq!(hub_rows(&conn), rows);
        set_schema_user_version(&conn, 5).unwrap();
        init_schema_with_migrations(&conn, 4, through_v6).expect("re-apply v6");
        assert_eq!(schema_user_version(&conn).unwrap(), 6);
        assert_eq!(hub_rows(&conn), rows);
        assert_eq!(hub_trigger_sql(&conn), triggers);
    }

    fn hub_server_rows(conn: &Connection) -> Vec<String> {
        let mut out = Vec::new();
        for sql in [
            "SELECT device_id || '|' || name || '|' || token_hash FROM hub_devices",
            "SELECT device_id || '|' || origin_id || '|' || rev || '|' || state \
             || '|' || COALESCE(content, '-') FROM hub_uploads ORDER BY origin_id",
            "SELECT device_id || '|' || origin_id || '|' || agent FROM hub_upload_contributors",
            "SELECT group_key || '|' || memory_id FROM hub_groups",
            "SELECT seq || '|' || action || '|' || COALESCE(origin_id, '-') FROM hub_audit",
        ] {
            out.extend(
                conn.prepare(sql)
                    .unwrap()
                    .query_map([], |r| r.get::<_, String>(0))
                    .unwrap()
                    .map(|r| r.unwrap()),
            );
        }
        out
    }

    /// The v7 migration adds the five hub server tables and their index to
    /// a v6 database, adds no trigger, leaves the device-side hub tables
    /// and their rows as they were, and changes nothing when it runs again.
    #[test]
    fn hub_server_migration_creates_tables_keeps_device_tables_and_is_idempotent() {
        init_sqlite_vec();
        assert_eq!(MIGRATIONS[5].version, 7);
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema_with_migrations(&conn, 4, &MIGRATIONS[..5]).expect("initialize through v6");
        assert_eq!(schema_user_version(&conn).unwrap(), 6);
        conn.execute_batch(
            "INSERT INTO hub_state (key, value) VALUES ('enabled', '1'), ('rev', '17');
             INSERT INTO hub_sent (memory_id, content_hash, sent_at) VALUES ('m0', 'h', 't');",
        )
        .unwrap();
        insert_memory_with_keywords(&conn, "m1", "2026-01-01T00:00:00+00:00", "[]");
        let device_rows = hub_rows(&conn);
        assert_eq!(device_rows.len(), 4, "{device_rows:?}");
        let objects = |kind: &str| -> Vec<String> {
            conn.prepare("SELECT name FROM sqlite_master WHERE type = ?1 ORDER BY name")
                .unwrap()
                .query_map(rusqlite::params![kind], |r| r.get(0))
                .unwrap()
                .map(|r| r.unwrap())
                .collect()
        };
        let triggers = objects("trigger");
        let tables_before = objects("table");

        init_schema_with_migrations(&conn, 4, &MIGRATIONS[..6]).expect("apply v7");
        assert_eq!(schema_user_version(&conn).unwrap(), 7);
        let added: Vec<String> = objects("table")
            .into_iter()
            .filter(|name| !tables_before.contains(name) && !name.starts_with("sqlite_"))
            .collect();
        assert_eq!(added, HUB_SERVER_TABLES);
        assert!(hub_object_exists(&conn, "index", "idx_hub_uploads_group"));
        assert_eq!(
            objects("trigger"),
            triggers,
            "the migration adds no trigger"
        );
        assert_eq!(hub_rows(&conn), device_rows);
        assert!(hub_server_rows(&conn).is_empty());
        let columns: Vec<String> = conn
            .prepare("SELECT name FROM pragma_table_info('hub_groups') ORDER BY name")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(columns, ["group_key", "memory_id"]);

        // What the table definitions refuse and allow.
        conn.execute_batch(
            "INSERT INTO hub_devices (device_id, name, token_hash, created_at)
                 VALUES ('d1', 'laptop', 'hash', 't');
             INSERT INTO hub_uploads (device_id, origin_id, rev, state, group_key, content,
                                      received_at)
                 VALUES ('d1', 'o1', 3, 'held', 'g', 'text', 't');
             INSERT INTO hub_uploads (device_id, origin_id, rev, state, received_at, removed_at)
                 VALUES ('d1', 'o2', 4, 'forgotten', 't', 't');
             INSERT INTO hub_upload_contributors
                 VALUES ('d1', 'o1', 'codex', 'app', 'hook', 't', 't');
             INSERT INTO hub_groups (group_key, memory_id) VALUES ('g', 'mem');
             INSERT INTO hub_audit (at, device_id, origin_id, action, rev)
                 VALUES ('t', 'd1', 'o2', 'forget', 4);
             INSERT INTO hub_audit (at, device_id, action) VALUES ('t', 'd1', 'add');",
        )
        .expect("rows the schema allows");
        for refused in [
            // An unknown state.
            "INSERT INTO hub_uploads (device_id, origin_id, rev, state, received_at)
                 VALUES ('d1', 'o3', 1, 'gone', 't')",
            // Held without text.
            "INSERT INTO hub_uploads (device_id, origin_id, rev, state, received_at)
                 VALUES ('d1', 'o3', 1, 'held', 't')",
            // Removed with text.
            "INSERT INTO hub_uploads (device_id, origin_id, rev, state, content, received_at)
                 VALUES ('d1', 'o3', 1, 'withdrawn', 'text', 't')",
            // A second device under the same name, and under the same token.
            "INSERT INTO hub_devices (device_id, name, token_hash, created_at)
                 VALUES ('d2', 'laptop', 'other', 't')",
            "INSERT INTO hub_devices (device_id, name, token_hash, created_at)
                 VALUES ('d2', 'desk', 'hash', 't')",
            // A second group on the same memory.
            "INSERT INTO hub_groups (group_key, memory_id) VALUES ('g2', 'mem')",
        ] {
            assert!(conn.execute(refused, []).is_err(), "{refused}");
        }
        let rows = hub_server_rows(&conn);
        assert_eq!(rows.len(), 7, "{rows:?}");

        // A second run of the body, and a replay through the open path
        // with the version wound back, keep every row.
        create_hub_server_tables(&conn).expect("second run of the migration body");
        assert_eq!(hub_server_rows(&conn), rows);
        set_schema_user_version(&conn, 6).unwrap();
        init_schema_with_migrations(&conn, 4, &MIGRATIONS[..6]).expect("re-apply v7");
        assert_eq!(schema_user_version(&conn).unwrap(), 7);
        assert_eq!(hub_server_rows(&conn), rows);
        assert_eq!(hub_rows(&conn), device_rows);
        assert_eq!(objects("trigger"), triggers);
    }

    fn hub_object_exists(conn: &Connection, kind: &str, name: &str) -> bool {
        conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM sqlite_master WHERE type = ?1 AND name = ?2)",
            rusqlite::params![kind, name],
            |r| r.get(0),
        )
        .unwrap()
    }

    fn hub_state_value(conn: &Connection, key: &str) -> Option<String> {
        conn.query_row(
            "SELECT value FROM hub_state WHERE key = ?1",
            rusqlite::params![key],
            |r| r.get(0),
        )
        .optional()
        .unwrap()
    }

    /// Migration 6 is stamped, so nothing else recreates a hub table that
    /// went missing: the next open does, and the outbox index with it.
    #[test]
    fn a_missing_hub_table_is_recreated_by_the_next_open() {
        init_sqlite_vec();
        for table in ["hub_state", "hub_outbox", "hub_sent"] {
            let conn = Connection::open_in_memory().expect("open memory db");
            init_schema(&conn, 4).expect("first open");
            conn.execute_batch(&format!("DROP TABLE {table}")).unwrap();
            assert!(!hub_object_exists(&conn, "table", table));

            init_schema(&conn, 4).expect("second open");
            assert_eq!(
                schema_user_version(&conn).unwrap(),
                max_known_schema_version(MIGRATIONS)
            );
            for name in ["hub_state", "hub_outbox", "hub_sent"] {
                assert!(hub_object_exists(&conn, "table", name), "{table}: {name}");
            }
            assert!(
                hub_object_exists(&conn, "index", "idx_hub_outbox_seq_id"),
                "{table}"
            );
            // And a write to `memories` goes through again.
            insert_memory_with_keywords(&conn, "m1", "2026-01-01T00:00:00+00:00", "[]");
        }
    }

    /// The outbox index alone is recreated too, and that resets nothing.
    #[test]
    fn a_missing_outbox_index_is_recreated_without_a_reconciliation() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("first open");
        conn.execute_batch(
            "INSERT INTO hub_state (key, value)
             VALUES ('ever_enabled', '1'), ('last_reconcile_at', 'then');
             DROP INDEX idx_hub_outbox_seq_id;",
        )
        .unwrap();
        init_schema(&conn, 4).expect("second open");
        assert!(hub_object_exists(&conn, "index", "idx_hub_outbox_seq_id"));
        assert_eq!(
            hub_state_value(&conn, "last_reconcile_at").as_deref(),
            Some("then")
        );
    }

    /// A recreated `hub_sent` or `hub_outbox` is empty and says less than
    /// the hub holds or than was pending: once the hub was ever enabled the
    /// heal clears the reconciliation time, so the next push reconciles. A
    /// database that never enabled the hub, and an open that finds nothing
    /// missing, keep the time.
    #[test]
    fn a_healed_hub_table_makes_the_next_push_reconcile() {
        init_sqlite_vec();
        for table in ["hub_outbox", "hub_sent"] {
            for (ever, expected) in [
                (Some("'1'"), None),
                (Some("x'ff00'"), None),
                (Some("'0'"), Some("then")),
                (None, Some("then")),
            ] {
                let conn = Connection::open_in_memory().expect("open memory db");
                init_schema(&conn, 4).expect("first open");
                conn.execute_batch(
                    "INSERT INTO hub_state (key, value) VALUES ('last_reconcile_at', 'then')",
                )
                .unwrap();
                if let Some(value) = ever {
                    conn.execute_batch(&format!(
                        "INSERT INTO hub_state (key, value) VALUES ('ever_enabled', {value})"
                    ))
                    .unwrap();
                }
                init_schema(&conn, 4).expect("an open that finds nothing missing");
                assert_eq!(
                    hub_state_value(&conn, "last_reconcile_at").as_deref(),
                    Some("then"),
                    "{table} {ever:?}"
                );

                conn.execute_batch(&format!("DROP TABLE {table}")).unwrap();
                init_schema(&conn, 4).expect("the healing open");
                assert!(hub_object_exists(&conn, "table", table));
                // The row is removed, not emptied: a reader sees no value.
                assert_eq!(
                    hub_state_value(&conn, "last_reconcile_at").as_deref(),
                    expected,
                    "{table} {ever:?}"
                );
            }
        }
        // A switch that is on says the hub is in use although the
        // `ever_enabled` row is gone.
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("first open");
        conn.execute_batch(
            "INSERT INTO hub_state (key, value)
             VALUES ('last_reconcile_at', 'then'), ('enabled', '1');
             DROP TABLE hub_sent;",
        )
        .unwrap();
        init_schema(&conn, 4).expect("the healing open");
        assert_eq!(hub_state_value(&conn, "last_reconcile_at"), None);
    }

    fn hub_state_rows(conn: &Connection) -> Vec<String> {
        let mut stmt = conn
            .prepare("SELECT key FROM hub_state ORDER BY key")
            .unwrap();
        let keys = stmt
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<Result<Vec<String>, _>>()
            .unwrap();
        keys
    }

    /// An open that recreates a hub table records when, in `hub_state`, in
    /// the transaction that recreates it: `rein doctor` reports the marker
    /// until `rein hub enable` removes it. A recreated `hub_state` holds
    /// nothing else. An open that finds every table writes none.
    #[test]
    fn a_recreated_hub_table_leaves_a_marker() {
        init_sqlite_vec();
        for table in ["hub_state", "hub_outbox", "hub_sent"] {
            let conn = Connection::open_in_memory().expect("open memory db");
            init_schema(&conn, 4).expect("first open");
            conn.execute_batch("INSERT INTO hub_state (key, value) VALUES ('hub_url', 'u')")
                .unwrap();
            init_schema(&conn, 4).expect("an open that finds nothing missing");
            assert_eq!(hub_state_value(&conn, "healed_at"), None, "{table}");

            conn.execute_batch(&format!("DROP TABLE {table}")).unwrap();
            init_schema(&conn, 4).expect("the healing open");
            let at = hub_state_value(&conn, "healed_at").expect("the marker");
            assert!(
                chrono::DateTime::parse_from_rfc3339(&at).is_ok(),
                "{table}: {at}"
            );
            let expected: &[&str] = if table == "hub_state" {
                &["healed_at"]
            } else {
                &["healed_at", "hub_url"]
            };
            assert_eq!(hub_state_rows(&conn), expected, "{table}");
            // The marker stays as it is on the opens that follow.
            init_schema(&conn, 4).expect("a later open");
            assert_eq!(hub_state_value(&conn, "healed_at"), Some(at), "{table}");
        }
    }

    /// A dropped hub trigger comes back on the next open, with the DDL
    /// migration 6 runs. No table was recreated: no marker, and the
    /// reconciliation time stays.
    #[test]
    fn a_dropped_hub_trigger_is_recreated_by_the_next_open() {
        init_sqlite_vec();
        for trigger in [
            "hub_outbox_memories_ai",
            "hub_outbox_memories_au",
            "hub_outbox_memories_ad",
            "hub_outbox_provenance_ai",
        ] {
            let conn = Connection::open_in_memory().expect("open memory db");
            init_schema(&conn, 4).expect("first open");
            let triggers = hub_trigger_sql(&conn);
            conn.execute_batch(&format!(
                "INSERT INTO hub_state (key, value)
                 VALUES ('enabled', '1'), ('last_reconcile_at', 'then');
                 DROP TRIGGER {trigger};"
            ))
            .unwrap();
            assert!(!hub_object_exists(&conn, "trigger", trigger));

            init_schema(&conn, 4).expect("second open");
            assert_eq!(hub_trigger_sql(&conn), triggers, "{trigger}");
            assert_eq!(hub_state_value(&conn, "healed_at"), None, "{trigger}");
            assert_eq!(
                hub_state_value(&conn, "last_reconcile_at").as_deref(),
                Some("then"),
                "{trigger}"
            );
            // And it marks again.
            insert_memory_with_keywords(&conn, "m1", "2026-01-01T00:00:00+00:00", "[]");
            conn.execute("DELETE FROM memories WHERE id = 'm1'", [])
                .unwrap();
            let marked: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM hub_outbox WHERE memory_id = 'm1'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(marked, 1, "{trigger}");
        }
    }

    /// Development builds of this branch created an index on `seq` alone;
    /// the index on `(seq, memory_id)` replaced it. An open drops the old
    /// one, and that is no recreated table.
    #[test]
    fn the_superseded_outbox_index_is_dropped_by_the_next_open() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("first open");
        conn.execute_batch("CREATE INDEX idx_hub_outbox_seq ON hub_outbox(seq)")
            .unwrap();
        init_schema(&conn, 4).expect("second open");
        assert!(!hub_object_exists(&conn, "index", "idx_hub_outbox_seq"));
        assert!(hub_object_exists(&conn, "index", "idx_hub_outbox_seq_id"));
        assert_eq!(hub_state_value(&conn, "healed_at"), None);
    }

    /// The heal opens a transaction of its own, which it cannot do inside
    /// the caller's: there it does nothing, and the open does not fail for
    /// it. The next open in autocommit mode heals.
    #[test]
    fn a_heal_inside_an_open_transaction_does_nothing_and_does_not_fail() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("first open");
        conn.execute_batch("BEGIN; DROP TABLE hub_sent;").unwrap();
        init_schema(&conn, 4).expect("an open inside a transaction");
        assert!(!conn.is_autocommit(), "the caller's transaction stays open");
        assert!(!hub_object_exists(&conn, "table", "hub_sent"));
        assert_eq!(hub_state_value(&conn, "healed_at"), None);
        conn.execute_batch("COMMIT").unwrap();
        init_schema(&conn, 4).expect("an open in autocommit mode");
        assert!(hub_object_exists(&conn, "table", "hub_sent"));
        assert!(hub_state_value(&conn, "healed_at").is_some());
    }

    /// Two connections that find a hub table missing at the same moment
    /// both heal without an error: one recreates it, the other waits for
    /// the write lock, reads again under it and finds nothing to do. The
    /// same through the real open, which the migration lock serializes.
    #[test]
    fn two_opens_of_a_database_with_a_missing_hub_table_both_succeed() {
        init_sqlite_vec();
        for table in ["hub_state", "hub_outbox", "hub_sent"] {
            for through_the_open in [false, true] {
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("memories.db");
                {
                    let conn = Connection::open(&path).unwrap();
                    conn.execute_batch("PRAGMA journal_mode=WAL").unwrap();
                    init_schema(&conn, 4).expect("first open");
                    conn.execute_batch(&format!("DROP TABLE {table}")).unwrap();
                }
                let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
                let opens: Vec<_> = (0..2)
                    .map(|_| {
                        let path = path.clone();
                        let barrier = std::sync::Arc::clone(&barrier);
                        std::thread::spawn(move || -> ReinResult<()> {
                            let conn = Connection::open(&path)?;
                            conn.busy_timeout(std::time::Duration::from_secs(5))?;
                            barrier.wait();
                            if through_the_open {
                                init_schema(&conn, 4)
                            } else {
                                heal_hub_tables(&conn)
                            }
                        })
                    })
                    .collect();
                for open in opens {
                    open.join()
                        .unwrap()
                        .unwrap_or_else(|e| panic!("{table}, open {through_the_open}: {e}"));
                }
                let conn = Connection::open(&path).unwrap();
                assert!(hub_object_exists(&conn, "table", table));
                assert!(hub_state_value(&conn, "healed_at").is_some(), "{table}");
                insert_memory_with_keywords(&conn, "m1", "2026-01-01T00:00:00+00:00", "[]");
            }
        }
    }

    /// With nothing missing the heal only reads: it returns while another
    /// connection holds the write lock, without waiting for it.
    #[test]
    fn a_heal_that_finds_nothing_missing_takes_no_write_lock() {
        init_sqlite_vec();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memories.db");
        let writer = Connection::open(&path).unwrap();
        writer.execute_batch("PRAGMA journal_mode=WAL").unwrap();
        init_schema(&writer, 4).expect("first open");
        let reader = Connection::open(&path).unwrap();
        reader.busy_timeout(std::time::Duration::ZERO).unwrap();
        writer.execute_batch("BEGIN IMMEDIATE").unwrap();
        heal_hub_tables(&reader).expect("reads only");
        // With something missing it needs the lock, and says so.
        writer
            .execute_batch("DROP INDEX idx_hub_outbox_seq_id; COMMIT; BEGIN IMMEDIATE;")
            .unwrap();
        assert!(heal_hub_tables(&reader).is_err());
        assert!(reader.is_autocommit());
        writer.execute_batch("COMMIT").unwrap();
        heal_hub_tables(&reader).expect("heals");
        assert!(hub_object_exists(&reader, "index", "idx_hub_outbox_seq_id"));
    }

    /// The heal says so once, and names no table path or value.
    #[test]
    fn a_healed_hub_table_is_logged_once_at_warn() {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("first open");
        conn.execute_batch("DROP TABLE hub_sent; DROP TABLE hub_outbox;")
            .unwrap();
        let captured = crate::hub::tests::Captured::default();
        let capture = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::WARN)
                .with_ansi(false)
                .with_writer(captured.clone())
                .finish(),
        );
        // A second dispatcher keeps the statements enabled for this thread
        // (see the note in the hub push tests).
        let _second = tracing::Dispatch::new(tracing_subscriber::registry());
        tracing::dispatcher::with_default(&capture, || {
            init_schema(&conn, 4).expect("the healing open");
            init_schema(&conn, 4).expect("an open that finds nothing missing");
        });
        let log = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
        assert_eq!(
            log.matches("a missing hub table was recreated").count(),
            1,
            "{log}"
        );
    }

    /// A migration lock that cannot be created is reported without
    /// the path of the database.
    #[cfg(unix)]
    #[test]
    fn a_migration_lock_that_cannot_be_created_is_logged_without_its_path() {
        use std::os::unix::fs::PermissionsExt;
        init_sqlite_vec();
        let dir = tempfile::TempDir::new().unwrap();
        let inner = dir.path().join("zq-private-dir");
        std::fs::create_dir(&inner).unwrap();
        let db = inner.join("memories.db");
        drop(Connection::open(&db).unwrap());
        std::fs::set_permissions(&inner, std::fs::Permissions::from_mode(0o555)).unwrap();
        let conn =
            Connection::open_with_flags(&db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
        let captured = crate::hub::tests::Captured::default();
        let capture = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::INFO)
                .with_ansi(false)
                .with_writer(captured.clone())
                .finish(),
        );
        let _second = tracing::Dispatch::new(tracing_subscriber::registry());
        let failed = tracing::dispatcher::with_default(&capture, || {
            matches!(MigrationLock::acquire(&conn), MigrationLock::Failed)
        });
        std::fs::set_permissions(&inner, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(
            failed,
            "the lock file cannot be created in a read-only directory"
        );
        let log = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
        assert!(log.contains("WARN"), "{log}");
        assert!(!log.contains("zq-private-dir"), "{log}");
        assert!(!log.contains("memories.db"), "{log}");
    }

    // ── v8: the full-text delete of the `memories` triggers ──────────────

    /// The triggers as every version before v8 created them.
    const OLD_FTS_TRIGGERS_SQL: &str = "\
        DROP TRIGGER IF EXISTS memories_au; \
        DROP TRIGGER IF EXISTS memories_ad; \
        CREATE TRIGGER memories_au AFTER UPDATE ON memories \
            WHEN old.content != new.content OR old.topic != new.topic \
              OR old.summary != new.summary OR old.keywords != new.keywords \
        BEGIN \
            DELETE FROM memories_fts WHERE id = old.id; \
            INSERT INTO memories_fts(id, topic, summary, content, keywords) \
            VALUES (new.id, new.topic, new.summary, new.content, new.keywords); \
        END; \
        CREATE TRIGGER memories_ad AFTER DELETE ON memories BEGIN \
            DELETE FROM memories_fts WHERE id = old.id; \
        END;";

    /// Ids of every shape a memory id can have: what rein draws, and what
    /// only a careless import would write. Ids that are a part of another
    /// (as text, and as a run of tokens), ids without one letter or digit,
    /// ids that are full-text query syntax, ids with quotes, and ids with
    /// a NUL byte.
    fn awkward_ids() -> Vec<String> {
        let mut ids: Vec<String> = [
            "01KP0000000000000000000001",
            "01KP0000000000000000000002",
            "a",
            "a b",
            "b a",
            "a b c",
            "a-b",
            "a.b",
            "A B",
            "b",
            "x",
            "",
            " ",
            "-",
            "---",
            "()",
            "*",
            "\"",
            "\"\"",
            "\"a\"",
            "a\"b",
            "a\" OR \"b",
            "'",
            "a'b",
            "a AND b",
            "a OR b",
            "NOT a",
            "NEAR(a b)",
            "a*",
            "^a",
            "id:a",
            "id : a",
            "topic:a",
            "{id topic}:a",
            "a + b",
            "über",
            "uber",
            "记忆",
            "记忆 a",
            "ａ",
            "mem-1",
            "mem-10",
            "mem-1-1",
            "1",
            "%",
            "_",
            "a\\b",
            "a\nb",
            "a\tb",
        ]
        .iter()
        .map(|id| id.to_string())
        .collect();
        ids.push("a\0b".to_string());
        ids.push("\0".to_string());
        ids.push("\0a".to_string());
        ids.push("a\0".to_string());
        ids.push("a\0\"".to_string());
        ids.push(format!("long-{}", "z".repeat(5000)));
        ids
    }

    /// A database whose `memories` triggers are in the given form, holding
    /// one memory per awkward id and, for some of them, further rows of
    /// the full-text table under the same id (which nothing in rein
    /// writes, and the old trigger removed with the rest).
    fn fts_fixture(old_form: bool) -> Connection {
        init_sqlite_vec();
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema(&conn, 4).expect("init schema");
        if old_form {
            conn.execute_batch(OLD_FTS_TRIGGERS_SQL).unwrap();
        }
        for (n, id) in awkward_ids().iter().enumerate() {
            conn.execute(
                "INSERT INTO memories (id, layer, topic, summary, content, keywords, importance, \
                 source, decay_lambda, created_at, updated_at, last_accessed) \
                 VALUES (?1, 'LTM', ?2, 's', ?3, '[]', 'medium', 'manual', 0.02, 't', 't', 't')",
                rusqlite::params![id, format!("topic{n}"), format!("content{n} of {id}")],
            )
            .expect("insert memory");
            if n % 3 == 0 {
                for copy in 0..2 {
                    conn.execute(
                        "INSERT INTO memories_fts (id, topic, summary, content, keywords) \
                         VALUES (?1, ?2, 's', 'c', '[]')",
                        rusqlite::params![id, format!("copy{copy}of{n}")],
                    )
                    .unwrap();
                }
            }
        }
        // Rows whose text names other ids, in every column: found by a
        // full-text match for those ids, and not theirs.
        conn.execute_batch(
            "INSERT INTO memories_fts (id, topic, summary, content, keywords) \
             VALUES ('decoy', 'a b', 'mem-1', '01KP0000000000000000000001', 'a'); \
             INSERT INTO memories_fts (id, topic, summary, content, keywords) \
             VALUES ('a b decoy', 'x', 'x', 'x', 'x'); \
             INSERT INTO memories_fts (id, topic, summary, content, keywords) \
             VALUES ('decoy a b', 'x', 'x', 'x', 'x');",
        )
        .unwrap();
        // Ids that are text and not UTF-8, which only SQL can write.
        conn.execute_batch(
            "INSERT INTO memories (id, layer, topic, summary, content, keywords, importance, \
             source, decay_lambda, created_at, updated_at, last_accessed) \
             VALUES (CAST(x'61ff62' AS TEXT), 'LTM', 'badutf8a', 's', 'c', '[]', 'medium', \
                     'manual', 0.02, 't', 't', 't'), \
                    (CAST(x'61c362' AS TEXT), 'LTM', 'badutf8b', 's', 'c', '[]', 'medium', \
                     'manual', 0.02, 't', 't', 't'), \
                    (CAST(x'ff' AS TEXT), 'LTM', 'badutf8c', 's', 'c', '[]', 'medium', \
                     'manual', 0.02, 't', 't', 't');",
        )
        .unwrap();
        // A memory without an id, and one whose id is not text.
        conn.execute_batch(
            "INSERT INTO memories (id, layer, topic, summary, content, keywords, importance, \
             source, decay_lambda, created_at, updated_at, last_accessed) \
             VALUES (NULL, 'LTM', 'nullid', 's', 'c', '[]', 'medium', 'manual', 0.02, 't', 't', 't'); \
             INSERT INTO memories (id, layer, topic, summary, content, keywords, importance, \
             source, decay_lambda, created_at, updated_at, last_accessed) \
             VALUES (X'6162', 'LTM', 'blobid', 's', 'c', '[]', 'medium', 'manual', 0.02, 't', 't', 't');",
        )
        .unwrap();
        conn
    }

    /// Every row of the full-text table, as bytes where a value is not
    /// plain text.
    fn fts_rows(conn: &Connection) -> Vec<String> {
        let mut stmt = conn
            .prepare(
                "SELECT rowid, quote(CAST(id AS BLOB)), typeof(id), topic, content \
                   FROM memories_fts ORDER BY rowid",
            )
            .unwrap();
        let rows = stmt
            .query_map([], |r| {
                Ok(format!(
                    "{}|{}|{}|{}|{}",
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?
                ))
            })
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        rows
    }

    /// The v8 triggers remove from the full-text table exactly the
    /// rows the old ones removed, for a delete and for an update, whatever
    /// the id is: checked after every single statement against a database
    /// that has the old triggers.
    #[test]
    fn the_v8_fts_triggers_remove_exactly_the_rows_the_old_ones_removed() {
        let old = fts_fixture(true);
        let new = fts_fixture(false);
        let trigger: String = new
            .query_row(
                "SELECT sql FROM sqlite_master WHERE name = 'memories_ad'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert!(
            trigger.contains("MATCH"),
            "the new form is installed: {trigger}"
        );
        assert_eq!(fts_rows(&old), fts_rows(&new), "the fixtures are the same");
        let before = fts_rows(&new).len();

        // Updates first, of every second id, then deletes of all.
        for (n, id) in awkward_ids().iter().enumerate() {
            if n % 2 == 0 {
                for conn in [&old, &new] {
                    let changed = conn
                        .execute(
                            "UPDATE memories SET content = content || ' edited' WHERE id = ?1",
                            rusqlite::params![id],
                        )
                        .unwrap_or_else(|e| panic!("update of {id:?}: {e}"));
                    assert_eq!(changed, 1, "{id:?}");
                }
                assert_eq!(fts_rows(&old), fts_rows(&new), "after the update of {id:?}");
            }
        }
        for id in awkward_ids() {
            for conn in [&old, &new] {
                let deleted = conn
                    .execute("DELETE FROM memories WHERE id = ?1", rusqlite::params![id])
                    .unwrap_or_else(|e| panic!("delete of {id:?}: {e}"));
                assert_eq!(deleted, 1, "{id:?}");
            }
            assert_eq!(fts_rows(&old), fts_rows(&new), "after the delete of {id:?}");
        }
        for topic in ["badutf8a", "badutf8b", "badutf8c"] {
            for conn in [&old, &new] {
                let changed = conn
                    .execute(
                        "UPDATE memories SET content = 'edited' WHERE topic = ?1",
                        rusqlite::params![topic],
                    )
                    .unwrap_or_else(|e| panic!("update of {topic}: {e}"));
                assert_eq!(changed, 1, "{topic}");
            }
            assert_eq!(
                fts_rows(&old),
                fts_rows(&new),
                "after the update of {topic}"
            );
            for conn in [&old, &new] {
                // The edit changed the topic in the full-text row only.
                let deleted = conn
                    .execute(
                        "DELETE FROM memories WHERE topic = ?1",
                        rusqlite::params![topic],
                    )
                    .unwrap_or_else(|e| panic!("delete of {topic}: {e}"));
                assert_eq!(deleted, 1, "{topic}");
            }
            assert_eq!(
                fts_rows(&old),
                fts_rows(&new),
                "after the delete of {topic}"
            );
        }
        for conn in [&old, &new] {
            conn.execute_batch(
                "UPDATE memories SET content = 'edited' WHERE id IS NULL; \
                 UPDATE memories SET content = 'edited' WHERE topic = 'blobid'; \
                 DELETE FROM memories WHERE id IS NULL; \
                 DELETE FROM memories WHERE topic = 'blobid';",
            )
            .unwrap();
        }
        assert_eq!(fts_rows(&old), fts_rows(&new), "ids that are not text");
        let left = fts_rows(&new);
        assert!(left.len() < before);
        // Only what no memory with a text id stood behind is left: the
        // three decoys, and the rows of the memory without an id, which
        // neither form removes (`id = NULL` is never true).
        assert_eq!(
            left.iter().filter(|row| row.contains("|text|")).count(),
            3,
            "{left:?}"
        );
        assert!(
            left.iter()
                .all(|row| row.contains("|text|") || row.contains("|null|")),
            "{left:?}"
        );
    }

    /// With the full-text table set to remove entries on delete
    /// (`secure-delete`, which a hub sets), a delete through the v8
    /// trigger leaves no term of the row in the index and none of its
    /// bytes in the index's pages, like the old trigger. Without the
    /// setting the bytes stay, which is what shows the search for them
    /// would find them.
    #[test]
    fn the_v8_fts_triggers_keep_secure_delete() {
        for (old_form, secure) in [(true, true), (false, true), (true, false), (false, false)] {
            let conn = fts_fixture(old_form);
            conn.execute_batch(&format!(
                "INSERT INTO memories_fts(memories_fts, rank) VALUES('secure-delete', {}); \
                 CREATE VIRTUAL TABLE temp.terms USING fts5vocab(main, memories_fts, 'row'); \
                 INSERT INTO memories (id, layer, topic, summary, content, keywords, importance, \
                 source, decay_lambda, created_at, updated_at, last_accessed) \
                 VALUES ('01KPSECURE', 'LTM', 't', 's', 'quokkaword', '[]', 'medium', 'manual', \
                         0.02, 't', 't', 't');",
                i32::from(secure)
            ))
            .unwrap();
            let terms = |term: &str| -> i64 {
                conn.query_row(
                    "SELECT COUNT(*) FROM temp.terms WHERE term = ?1",
                    rusqlite::params![term],
                    |r| r.get(0),
                )
                .unwrap()
            };
            // Pages of the index that hold the bytes of `text`.
            let pages_with = |text: &str| -> i64 {
                conn.query_row(
                    "SELECT COUNT(*) FROM memories_fts_data
                      WHERE instr(block, CAST(?1 AS BLOB)) > 0",
                    rusqlite::params![text],
                    |r| r.get(0),
                )
                .unwrap()
            };
            let arm = format!("old form: {old_form}, secure-delete: {secure}");
            assert_eq!(terms("quokkaword"), 1, "{arm}");
            assert_eq!(terms("01kpsecure"), 1, "{arm}");
            assert!(pages_with("quokkaword") > 0, "{arm}");
            conn.execute("DELETE FROM memories WHERE id = '01KPSECURE'", [])
                .unwrap();
            if secure {
                assert_eq!(terms("quokkaword"), 0, "{arm}");
                assert_eq!(terms("01kpsecure"), 0, "{arm}");
                assert_eq!(pages_with("quokkaword"), 0, "{arm}");
                assert_eq!(pages_with("01kpsecure"), 0, "{arm}");
            } else {
                assert!(
                    pages_with("quokkaword") > 0,
                    "{arm}: without the setting the bytes stay"
                );
            }
        }
    }

    /// v8 replaces the two triggers on a database of any earlier version,
    /// changes no row, and a second open changes nothing.
    #[test]
    fn the_v8_migration_replaces_the_fts_triggers_and_is_idempotent() {
        init_sqlite_vec();
        assert_eq!(max_known_schema_version(MIGRATIONS), 8);
        let conn = Connection::open_in_memory().expect("open memory db");
        init_schema_with_migrations(&conn, 4, &MIGRATIONS[..6]).expect("initialize through v7");
        assert_eq!(schema_user_version(&conn).unwrap(), 7);
        insert_memory_with_keywords(&conn, "m1", "2026-01-01T00:00:00+00:00", "[]");
        let trigger_sql = |conn: &Connection| -> Vec<(String, String)> {
            conn.prepare("SELECT name, sql FROM sqlite_master WHERE type = 'trigger' ORDER BY name")
                .unwrap()
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
                .unwrap()
                .map(|r| r.unwrap())
                .collect()
        };
        let before = trigger_sql(&conn);
        let fts_before = fts_rows(&conn);
        assert!(before
            .iter()
            .all(|(_, sql)| !sql.contains("memories_fts MATCH")));

        init_schema(&conn, 4).expect("apply v8");
        assert_eq!(schema_user_version(&conn).unwrap(), 8);
        let after = trigger_sql(&conn);
        assert_eq!(
            after.iter().map(|(name, _)| name).collect::<Vec<_>>(),
            before.iter().map(|(name, _)| name).collect::<Vec<_>>(),
            "the same triggers"
        );
        for ((name, was), (_, is)) in before.iter().zip(&after) {
            let replaced = name == "memories_ad" || name == "memories_au";
            assert_eq!(was != is, replaced, "{name}");
            assert_eq!(is.contains("memories_fts MATCH"), replaced, "{name}");
        }
        assert_eq!(fts_rows(&conn), fts_before, "no row changed");

        init_schema(&conn, 4).expect("reopen");
        assert_eq!(trigger_sql(&conn), after);
        // A new database ends with the same triggers.
        let fresh = Connection::open_in_memory().expect("open memory db");
        init_schema(&fresh, 4).expect("init schema");
        assert_eq!(trigger_sql(&fresh), after);
    }
}
