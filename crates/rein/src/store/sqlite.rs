use chrono::{DateTime, Utc};
use rusqlite::Connection;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use crate::extract::intelligent_merge::{InsertionVerdict, VerdictResult};
use crate::extract::DedupAction;
use crate::types::*;

use super::{fts, pool, schema, vec};

#[cfg(test)]
thread_local! {
    // Makes the batch write to Tantivy on this thread answer that nothing
    // was written, as it does while the index writer stays locked.
    pub(crate) static FAIL_TANTIVY_BATCH: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    // The same for the batch removal from HNSW.
    pub(crate) static FAIL_HNSW_BATCH: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    // How many batch writes to Tantivy this thread asked for.
    pub(crate) static TANTIVY_BATCHES: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    // Called once on this thread by the next batch removal from HNSW that
    // found something to remove, before it takes the index's lock: for the
    // test that writes a vector at that moment.
    pub(crate) static BEFORE_HNSW_REMOVAL: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

/// What [`SqliteStore::with_hnsw_lock_waiting`] did.
enum HnswLocked<R> {
    /// The index was opened under its lock, `f` ran, and it was saved.
    Done(R),
    /// Another holder has the lock, and the caller did not want to wait.
    Busy,
    /// No index to work on: a database in memory, a lock file that could
    /// not be made or locked, an index that could not be opened (marked
    /// dirty then). Also when `f` ran but the index could not be saved
    /// (marked dirty then): what `f` did is not on disk.
    Unavailable,
}

/// Byte cap on canonical `content` after a `MergeInto` append.
///
/// Semantics: compared against `String::len()` (UTF-8 byte count), **not**
/// `.chars().count()`. Downstream resummerize targets (`target_bytes` +
/// `MAX_RESUMMERIZE_TARGET`) and the contract's `length_bounded` gate are
/// all byte-based to match this, so a CJK-heavy compressed canonical
/// cannot pass the contract and then immediately blow this cap on the
/// next merge. If this constant moves, audit every downstream that
/// derives from it.
pub const MERGE_CONTENT_CAP: usize = 10_000;

/// Report from store_knowledge_units().
#[derive(Debug, Default)]
pub struct KnowledgeStoreReport {
    pub memoirs_created: usize,
    pub concepts_added: usize,
    pub concepts_refined: usize,
    pub links_added: usize,
}

/// SQLite-backed memory store with FTS5 and vector search.
///
/// Wraps `rusqlite::Connection` which is `!Send`. All database access should
/// happen on the thread that created the connection. The MCP server uses
/// per-request connections with `SQLITE_OPEN_FULL_MUTEX` (serialized mode).
pub struct SqliteStore {
    pub(crate) conn: Connection,
    db_path: PathBuf,
    pub(crate) dims: usize,
    /// Embedding model this handle writes vectors with; checked against the
    /// store's `vec_rows_provenance` stamp on every vector write.
    embedding_model: String,
    /// Cached Tantivy index — avoids reopening + allocating 15MB IndexWriter per operation.
    tantivy_cache: std::cell::RefCell<Option<super::tantivy_fts::TantivyFts>>,
    /// v0.22 P1 optional pool reference. When set, recall's background
    /// channels (Vec / KG) check this out instead of opening a fresh
    /// `SqliteStore::new(db_path)` per thread — saves ~1-2ms per
    /// channel per recall (schema init + model check elided).
    pool: Option<std::sync::Arc<super::pool::ConnPool>>,
    /// v0.27 R9 P2 fix: deferred non-transactional side-index scrub queue.
    /// Loser ids accumulated by `apply_n_merge` are stashed here while
    /// inside the outer `BEGIN IMMEDIATE`; `store_with_dedup` drains the
    /// queue AFTER `COMMIT` succeeds (and clears it on `ROLLBACK`), so
    /// Tantivy/HNSW removal is bounded to durable DB state.
    pub(crate) pending_index_scrub: std::cell::RefCell<Vec<String>>,
    /// How many guarded memory writes are running on this handle, one
    /// inside the other ([`SqliteStore::guard_memory_write`]).
    memory_write_depth: std::cell::Cell<u32>,
}

/// Held by a memory write for as long as it runs; see
/// [`SqliteStore::guard_memory_write`].
pub(crate) struct MemoryWriteScope<'a> {
    depth: &'a std::cell::Cell<u32>,
}

impl Drop for MemoryWriteScope<'_> {
    fn drop(&mut self) {
        self.depth.set(self.depth.get().saturating_sub(1));
    }
}

pub(crate) const MEMORY_SELECT_COLUMNS: &str = "m.id, m.layer, m.topic, m.summary, m.content, \
    m.keywords, m.importance, m.source, m.strength, m.decay_lambda, m.access_count, \
    m.superseded_by, COALESCE(cs.canonical_id, m.id) AS canonical_id, \
    COALESCE(cs.support_count, 1) AS support_count, COALESCE(cs.merge_count, 0) AS merge_count, \
    COALESCE(cs.dedup_confidence, 1.0) AS dedup_confidence, \
    COALESCE(cs.source_diversity, 1.0) AS source_diversity, \
    COALESCE(cs.contradiction_score, 0.0) AS contradiction_score, \
    m.related_ids, m.concept_ids, m.status, m.tier, m.cluster_id, \
    m.archival_summary, m.archival_summary_at, m.archival_summary_version, \
    m.created_at, m.updated_at, m.last_accessed";

pub(crate) fn memory_select_base() -> String {
    format!(
        "SELECT {MEMORY_SELECT_COLUMNS} FROM memories m \
         LEFT JOIN memory_canonical_state cs ON cs.memory_id = m.id"
    )
}

fn dedup_threshold_changed(left: f32, right: f32) -> bool {
    left.to_bits() != right.to_bits()
}

impl SqliteStore {
    /// `"<model>:<dims>"` of this handle, compared with `vec_rows_provenance`
    /// on every vector write.
    pub(crate) fn vector_provenance(&self) -> String {
        format!("{}:{}", self.embedding_model, self.dims)
    }

    /// Codex round-23 P1: the cache is keyed by model, and the vector this
    /// returns is written under `vector_provenance()` — the model this store
    /// was opened with. Reading the model from the live config instead would,
    /// after a config edit, fetch a model-B vector and label it model A.
    fn cached_embedding_for_memory(&self, memory: &Memory) -> Option<Vec<f32>> {
        let enriched =
            crate::embed::prepend_metadata(&memory.topic, &memory.summary, &memory.content);
        crate::embed::EmbedCache::get(self.conn(), &enriched, &self.embedding_model)
            .ok()
            .flatten()
    }

    fn infer_cluster_from_cache(&self, memory: &Memory) -> Option<u32> {
        // Same model discipline as `cached_embedding_for_memory`: cluster
        // geometry lives in this store's embedding space.
        let enriched =
            crate::embed::prepend_metadata(&memory.topic, &memory.summary, &memory.content);
        let embedding =
            crate::embed::EmbedCache::get(self.conn(), &enriched, &self.embedding_model)
                .ok()
                .flatten()?;

        // Prefer centroid-based assignment (accurate, no N+1 queries).
        // Pass embedding dims so stale centroids from a prior model are automatically rejected.
        let centroids =
            crate::store::adaptive::load_cluster_centroids(self.conn(), embedding.len());
        if !centroids.is_empty() {
            return crate::store::adaptive::assign_to_nearest_centroid(&centroids, &embedding);
        }

        // Fallback: nearest-neighbor heuristic (used before first full HDBSCAN run).
        crate::store::vec::search_vec(self.conn(), &embedding, None, 8)
            .ok()?
            .into_iter()
            .find_map(|(id, _)| self.get(&id).ok().and_then(|m| m.cluster_id))
    }

    /// v0.39 #A5: persist rule-based `(subject, predicate, object)` triples for
    /// a memory into the durable `memory_triples` table.
    ///
    /// Gated by `[dedup].persist_triples` (default off → early return, no rows
    /// written → behavior bit-identical to prior releases). DELETE-then-INSERT
    /// so a content rewrite (MergeInto / intelligent-merge / resummerize) fully
    /// REPLACES stale facts rather than accumulating phantoms. Rule-based
    /// extraction only — never an LLM call — because this runs inside the
    /// caller's `BEGIN IMMEDIATE` write lock. Callers invoke it WITHOUT `?`
    /// (best-effort, like the side-index updates) so a triple failure never
    /// aborts the memory write.
    ///
    /// NOTE: v1.2 wires the read side — `cached_triples_if_valid` serves the
    /// dedup gray-zone consumer, validated by the `memory_triple_meta` stamp
    /// this writer maintains (content hash + extractor version + backfill
    /// marker). Any validation miss falls back to in-flight recompute.
    ///
    /// `pub(crate)` so `ops::resummerize::apply_resummerize` — the one
    /// content-mutation path that bypasses `store()`/`update()` via direct SQL
    /// — can refresh triples inside its own CAS transaction.
    pub(crate) fn maybe_persist_triples(&self, memory_id: &str, content: &str) -> ReinResult<()> {
        let persist = crate::config::ReinConfig::load()
            .map(|c| c.dedup.persist_triples)
            .unwrap_or(false);
        if !persist {
            return Ok(());
        }
        let triples = crate::extract::triples::extract_triples_rule_based(content);
        self.persist_triples_replacing(memory_id, content, &triples)
    }

    /// v1.2 #A5: flag-gated variant for the dedup reuse reader's miss path,
    /// reusing triples the caller already recomputed (avoids a second
    /// extraction). Same gate + same write body as `maybe_persist_triples`.
    pub(crate) fn maybe_persist_triples_precomputed(
        &self,
        memory_id: &str,
        content: &str,
        triples: &[crate::extract::triples::Triple],
    ) -> ReinResult<()> {
        let persist = crate::config::ReinConfig::load()
            .map(|c| c.dedup.persist_triples)
            .unwrap_or(false);
        if !persist {
            return Ok(());
        }
        self.persist_triples_replacing(memory_id, content, triples)
    }

    /// Shared write body: full-replace the persisted triple set + stamp
    /// `memory_triple_meta`, atomically.
    ///
    /// ATOMICITY IS LOAD-BEARING (codex v1.2 R1 P2). Some callers run inside
    /// their own `BEGIN IMMEDIATE`, but others may reach this on a bare
    /// connection where each statement would autocommit — two connections
    /// refreshing the same memory could then interleave and commit a
    /// `memory_triple_meta` stamp for one content's hash over `memory_triples`
    /// rows from the other, and `cached_triples_if_valid` would trust a
    /// non-equivalent fact set. The SAVEPOINT makes replace+stamp one atomic
    /// unit on both paths (it nests inside an outer transaction; on a bare
    /// connection it opens one — same pattern as `mark_superseded`).
    ///
    /// ORDERING IS ALSO LOAD-BEARING, as defense in depth. The meta stamp is
    /// deleted FIRST and re-inserted LAST: if any future caller bypasses the
    /// rollback (or a partial set otherwise reaches disk), the rows carry no
    /// stamp, the reuse reader treats them as never-extracted, and recomputes.
    /// A partial candidate set must never be served as valid — dropping
    /// non-overlapping triples SHRINKS the Jaccard union while preserving the
    /// intersection, INFLATING `triple_overlap_score` toward a false merge
    /// (= permanent data loss).
    fn persist_triples_replacing(
        &self,
        memory_id: &str,
        content: &str,
        triples: &[crate::extract::triples::Triple],
    ) -> ReinResult<()> {
        self.conn.execute("SAVEPOINT triple_replace", [])?;
        let result: ReinResult<()> = (|| {
            self.conn.execute(
                "DELETE FROM memory_triple_meta WHERE memory_id = ?1",
                rusqlite::params![memory_id],
            )?;
            // Full replace: purge any prior-content triples for this memory
            // first, so a content rewrite cannot leave phantom facts behind.
            self.conn.execute(
                "DELETE FROM memory_triples WHERE memory_id = ?1",
                rusqlite::params![memory_id],
            )?;
            let now = chrono::Utc::now().to_rfc3339();
            if !triples.is_empty() {
                let mut stmt = self.conn.prepare(
                    "INSERT OR IGNORE INTO memory_triples
                     (memory_id, subject, predicate, object, confidence, created_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                )?;
                for t in triples {
                    stmt.execute(rusqlite::params![
                        memory_id,
                        t.subject,
                        t.predicate,
                        t.object,
                        t.confidence,
                        now,
                    ])?;
                }
            }
            // Stamp LAST — row presence means "extraction completed under
            // (content_hash, extractor_version)". Written even for an empty
            // triple set: the stamp is what lets the reader distinguish
            // "genuinely zero facts" (valid cache hit) from "never extracted"
            // (cold-start miss → recompute).
            self.conn.execute(
                "INSERT INTO memory_triple_meta
                 (memory_id, content_hash, extractor_version, extracted_at)
                 VALUES (?1, ?2, ?3, ?4)",
                rusqlite::params![
                    memory_id,
                    crate::extract::triples::content_hash_hex(content),
                    crate::extract::triples::TRIPLE_EXTRACTOR_VERSION,
                    now,
                ],
            )?;
            Ok(())
        })();
        match result {
            Ok(()) => match self.conn.execute("RELEASE triple_replace", []) {
                Ok(_) => Ok(()),
                // codex v1.2 R2 P2: on a bare connection RELEASE is the
                // commit; if it fails (SQLITE_FULL / I/O / busy) the savepoint
                // — and its implicit transaction — can stay open. Callers
                // intentionally swallow triple-persistence errors, so without
                // an unwind here the long-lived store connection would keep
                // holding write locks and fail every later write. Roll the
                // savepoint back before surfacing the error.
                Err(e) => {
                    let _ = self.conn.execute("ROLLBACK TO triple_replace", []);
                    let _ = self.conn.execute("RELEASE triple_replace", []);
                    Err(e.into())
                }
            },
            Err(e) => {
                let _ = self.conn.execute("ROLLBACK TO triple_replace", []);
                let _ = self.conn.execute("RELEASE triple_replace", []);
                Err(e)
            }
        }
    }

    /// v1.2 #A5 reuse reader: the persisted triple set for a memory, IFF it is
    /// verdict-equivalent to recomputing `extract_triples_rule_based` on
    /// `current_content` right now. This is a verdict-equivalent CACHE — any
    /// doubt returns `None` and the caller recomputes (fail-safe direction:
    /// a spurious miss costs one re-extraction; a spurious hit can flip a
    /// dedup verdict).
    ///
    /// Returns `None` (recompute) when:
    ///   * `[dedup].persist_triples` is off — feature gate; with the writer
    ///     off, rows no longer track content;
    ///   * no `memory_triple_meta` stamp — never extracted: pre-v1.2 rows,
    ///     or an OFF→ON config flip (cold-start backfill marker);
    ///   * `content_hash` mismatch — content rewritten since extraction;
    ///   * `extractor_version` ≠ `TRIPLE_EXTRACTOR_VERSION` — extractor
    ///     semantics changed; the dedup new-content side always recomputes
    ///     under CURRENT semantics, and mixed-semantics overlap could flip
    ///     the verdict;
    ///   * any SQL error — never serve a possibly-partial set.
    ///
    /// Returns `Some(vec![])` for a validly-stamped zero-fact memory — a
    /// cache HIT (recompute would also return nothing), not a miss.
    pub(crate) fn cached_triples_if_valid(
        &self,
        memory_id: &str,
        current_content: &str,
    ) -> Option<Vec<crate::extract::triples::Triple>> {
        use rusqlite::OptionalExtension;
        let persist = crate::config::ReinConfig::load()
            .map(|c| c.dedup.persist_triples)
            .unwrap_or(false);
        if !persist {
            return None;
        }
        let meta: Option<(String, i64)> = self
            .conn
            .query_row(
                "SELECT content_hash, extractor_version
                 FROM memory_triple_meta WHERE memory_id = ?1",
                rusqlite::params![memory_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .ok()?;
        let (content_hash, extractor_version) = meta?;
        if extractor_version != crate::extract::triples::TRIPLE_EXTRACTOR_VERSION
            || content_hash != crate::extract::triples::content_hash_hex(current_content)
        {
            return None;
        }
        let mut stmt = self
            .conn
            .prepare(
                "SELECT subject, predicate, object, confidence
                 FROM memory_triples WHERE memory_id = ?1",
            )
            .ok()?;
        let rows = stmt
            .query_map(rusqlite::params![memory_id], |r| {
                Ok(crate::extract::triples::Triple {
                    subject: r.get(0)?,
                    predicate: r.get(1)?,
                    object: r.get(2)?,
                    source_memory_id: Some(memory_id.to_string()),
                    confidence: r.get(3)?,
                })
            })
            .ok()?;
        let mut out = Vec::new();
        for t in rows {
            // Any row error → miss; never return a partial set.
            out.push(t.ok()?);
        }
        Some(out)
    }

    /// Open or create a database at the given path.
    /// Uses SQLITE_OPEN_FULL_MUTEX for thread-safe access via serialized mode.
    /// `model` and `dims` track the embedding model; if changed, vector index is rebuilt.
    pub fn new(path: &Path, model: &str, dims: usize) -> ReinResult<Self> {
        schema::init_sqlite_vec();
        let conn = Connection::open_with_flags(
            path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE
                | rusqlite::OpenFlags::SQLITE_OPEN_CREATE
                | rusqlite::OpenFlags::SQLITE_OPEN_FULL_MUTEX,
        )?;
        // Apply the full pragma set (WAL + NORMAL sync + 5s busy_timeout + FK).
        // Recall's pool-saturation fallbacks open conns via this path under
        // contention; without busy_timeout they throw SQLITE_BUSY immediately.
        pool::apply_rein_pragmas(&conn)?;
        schema::init_schema(&conn, dims)?;

        // Check if embedding model changed since last run (warn only, don't auto-rebuild)
        if schema::check_embedding_model(&conn, model, dims)? {
            eprintln!("rein: WARNING — embedding model changed to '{model}' ({dims}d).");
            eprintln!(
                "rein: Existing vectors are incompatible. Run 'rein migrate --reindex' to rebuild."
            );
            eprintln!("rein: FTS search still works. Vector search may return incorrect results.");
        }

        Ok(Self {
            conn,
            db_path: path.to_path_buf(),
            dims,
            embedding_model: model.to_string(),
            tantivy_cache: std::cell::RefCell::new(None),
            pool: None,
            pending_index_scrub: std::cell::RefCell::new(Vec::new()),
            memory_write_depth: std::cell::Cell::new(0),
        })
    }

    /// Create an in-memory database for testing (default 3072 dims).
    /// The embedding model this store writes vectors under
    /// (`config.embedding_model()` of the process that opened it).
    pub fn embedding_model(&self) -> &str {
        &self.embedding_model
    }

    pub fn in_memory() -> ReinResult<Self> {
        schema::init_sqlite_vec();
        let conn = Connection::open_in_memory()?;
        // Apply the full pragma set so in-memory test conns share the
        // production busy_timeout / synchronous semantics. WAL is a no-op
        // for `:memory:` but is harmless and keeps the helper idempotent.
        pool::apply_rein_pragmas(&conn)?;
        schema::init_schema(&conn, 3072)?;
        Ok(Self {
            conn,
            db_path: PathBuf::from(":memory:"),
            dims: 3072,
            embedding_model: crate::config::ReinConfig::default().embedding_model(),
            tantivy_cache: std::cell::RefCell::new(None),
            pool: None,
            pending_index_scrub: std::cell::RefCell::new(Vec::new()),
            memory_write_depth: std::cell::Cell::new(0),
        })
    }

    /// Build a `SqliteStore` around a pre-opened `Connection` — the v0.22
    /// pool path. Caller is responsible for having already applied the
    /// full pragma set (`store::pool::apply_rein_pragmas`: WAL +
    /// `synchronous=NORMAL` + `busy_timeout=5000` + `foreign_keys=ON`)
    /// and for returning the `Connection` to the pool via `into_conn()`
    /// after use. Use `from_conn_checked` if you need a defensive
    /// re-apply of the pragmas plus schema/embedding-model verification.
    ///
    /// Unlike `new()`, this constructor does **not** call `init_schema` —
    /// the schema is assumed to exist (the pool opens against an already
    /// migrated DB). It also does **not** warn on embedding-model change,
    /// since the pool path targets hot recall where that check would add
    /// per-request latency. Run `rein doctor` or `rein migrate --reindex`
    /// if the embedding model changed.
    ///
    /// `embedding_model` is the configured model (`config.embedding_model()`):
    /// it becomes the writer provenance of every vector this store writes, so
    /// a pooled store for an OMLX or custom Google model must not fall back
    /// to the compiled default (codex round-17 P2).
    pub fn from_conn(
        conn: Connection,
        db_path: PathBuf,
        dims: usize,
        embedding_model: &str,
    ) -> Self {
        Self {
            conn,
            db_path,
            dims,
            embedding_model: embedding_model.to_string(),
            tantivy_cache: std::cell::RefCell::new(None),
            pool: None,
            pending_index_scrub: std::cell::RefCell::new(Vec::new()),
            memory_write_depth: std::cell::Cell::new(0),
        }
    }

    /// Extract the underlying `Connection`, consuming the store. Used by
    /// the pool path to return the conn to the pool after a request
    /// finishes. The per-store `tantivy_cache` is dropped here, but that
    /// only releases the cached `Index`/`IndexReader` handle — the
    /// underlying Tantivy index directory is shared, and no
    /// `IndexWriter` is held across operations (writers are opened per
    /// commit and dropped immediately), so concurrent stores see no
    /// disruption.
    pub fn into_conn(self) -> Connection {
        self.conn
    }

    /// Like `from_conn`, but also runs `init_schema` (idempotent) and
    /// surfaces a warning if the embedding model recorded on disk no
    /// longer matches the caller's expected `model`/`dims`. Use this
    /// when you're constructing a pool-sourced store for a code path
    /// that must respect the embedding-model-drift diagnostic (e.g. the
    /// MCP tool entry point). Hot inner recall loops can keep using the
    /// unchecked `from_conn` for latency reasons.
    ///
    /// **Caller contract**: `conn` must already have rein's standard
    /// pragmas applied (WAL + `synchronous=NORMAL` + `busy_timeout=5000`
    /// + `foreign_keys=ON`). Pool conns from `pool::open_conn` satisfy
    /// this; raw `Connection::open(...)` does not. As a defensive
    /// no-op, this constructor re-applies the pragma set on the way in
    /// — applying the same pragmas twice is idempotent and cheap.
    pub fn from_conn_checked(
        conn: Connection,
        db_path: PathBuf,
        model: &str,
        dims: usize,
    ) -> ReinResult<Self> {
        pool::apply_rein_pragmas(&conn)?;
        schema::init_schema(&conn, dims)?;
        if schema::check_embedding_model(&conn, model, dims)? {
            eprintln!(
                "rein: WARNING — embedding model changed to '{model}' ({dims}d). \
                 Existing vectors may be incompatible. Run 'rein migrate --reindex' to rebuild."
            );
        }
        Ok(Self {
            conn,
            db_path,
            dims,
            embedding_model: model.to_string(),
            tantivy_cache: std::cell::RefCell::new(None),
            pool: None,
            pending_index_scrub: std::cell::RefCell::new(Vec::new()),
            memory_write_depth: std::cell::Cell::new(0),
        })
    }
    /// Access the underlying SQLite connection (for direct queries).
    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    /// The path to the database file (or ":memory:" for in-memory databases).
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Attach a process-level connection pool. When set, `recall`'s
    /// background channels (Vec / KG) check out from this pool instead
    /// of opening a fresh `SqliteStore::new(db_path)` per std::thread,
    /// eliminating the schema-init + model-check overhead per channel
    /// per recall. Consumes self; returns by value — builder style.
    ///
    /// The pool is expected to target the same `db_path` as this store;
    /// rein does not enforce this. A mismatched pool would serve
    /// connections for a different database and silently break recall.
    pub fn with_pool(mut self, pool: std::sync::Arc<super::pool::ConnPool>) -> Self {
        self.pool = Some(pool);
        self
    }

    /// Access the attached pool, if any. Used by recall.rs to decide
    /// whether to use the v0.22 pool path or fall back to the pre-v0.22
    /// `std::thread::spawn + SqliteStore::new` path.
    pub fn pool(&self) -> Option<&std::sync::Arc<super::pool::ConnPool>> {
        self.pool.as_ref()
    }

    /// The guard every write entry point for `memories` and their text
    /// passes: on a hub (`hub::server::is_hub_for_write`) it fails with
    /// `hub::server::write_refusal`, since a hub's memories are derived
    /// from its upload records and only the hub's own replace path
    /// (`store/derived.rs`) writes them.
    ///
    /// The question is asked once per outermost write: while the returned
    /// scope is alive, the guarded functions it calls on this handle
    /// (`store_with_dedup_*` calling `store`, `update`, `mark_superseded`)
    /// do not ask again. So an ordinary database pays one statement per
    /// memory write. Hold the scope until the write is finished.
    pub(crate) fn guard_memory_write(&self) -> ReinResult<MemoryWriteScope<'_>> {
        if self.memory_write_depth.get() == 0 {
            crate::hub::server::refuse_memory_write(&self.conn)?;
        }
        self.memory_write_depth
            .set(self.memory_write_depth.get() + 1);
        Ok(MemoryWriteScope {
            depth: &self.memory_write_depth,
        })
    }

    /// Fails with `hub::server::write_refusal` on a hub. For the entry
    /// points above the store (ops, workers) that must refuse before they
    /// read a transcript, call a model or queue a job; the store's own
    /// writes go through [`Self::guard_memory_write`].
    pub fn refuse_on_hub(&self) -> ReinResult<()> {
        crate::hub::server::refuse_memory_write(&self.conn)
    }

    pub fn collapse_to_canonicals(
        &self,
        memories: Vec<Memory>,
        limit: usize,
    ) -> ReinResult<Vec<Memory>> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for memory in memories {
            // v0.26.2 R6 F1: skip ONLY terminal-deprecated rows here.
            // Superseded rows (`superseded_by IS NOT NULL`, status still
            // Active) MUST flow to `canonical_id_for` so the supersede
            // chain resolves to the live canonical successor — otherwise
            // FTS-only evidence-text hits whose canonical is still live
            // get silently dropped. The final live check below guards the
            // canonical row so a stale chain (canonical itself dead) is
            // still excluded.
            if matches!(memory.status, MemoryStatus::Deprecated) {
                continue;
            }
            let canonical_id = self
                .canonical_id_for(&memory.id)
                .unwrap_or_else(|_| memory.id.clone());
            if !seen.insert(canonical_id.clone()) {
                continue;
            }
            let canonical = if canonical_id == memory.id {
                memory
            } else {
                self.get(&canonical_id).unwrap_or(memory)
            };
            if canonical.superseded_by.is_none()
                && matches!(
                    canonical.status,
                    MemoryStatus::Active | MemoryStatus::Updated
                )
            {
                out.push(canonical);
            }
            if out.len() >= limit {
                break;
            }
        }
        Ok(out)
    }

    pub fn get_canonical(&self, id: &str) -> ReinResult<Memory> {
        let canonical_id = self.canonical_id_for(id)?;
        self.get(&canonical_id)
    }

    /// Get all memories in a topic (for dedup scanning).
    pub fn get_by_topic(&self, topic: &str) -> ReinResult<Vec<Memory>> {
        let sql = format!("{} WHERE m.topic = ?1", memory_select_base());
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params![topic], |row| {
            row_to_memory(row).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    0,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })
        })?;
        Ok(rows
            .filter_map(|r| match r {
                Ok(m) => Some(m),
                Err(e) => {
                    tracing::warn!("failed to deserialize memory row: {e}");
                    None
                }
            })
            .collect())
    }

    /// Batch-get memories by IDs. Returns found memories (skips missing ones).
    /// More efficient than calling get() in a loop — single query with WHERE id IN (...).
    pub fn get_batch(&self, ids: &[String]) -> Vec<Memory> {
        if ids.is_empty() {
            return vec![];
        }
        // SQLite doesn't support array parameters, so build a parameterized IN clause
        let placeholders: Vec<String> = (1..=ids.len()).map(|i| format!("?{i}")).collect();
        let sql = format!(
            "{} WHERE m.id IN ({})",
            memory_select_base(),
            placeholders.join(",")
        );
        let params: Vec<&dyn rusqlite::types::ToSql> = ids
            .iter()
            .map(|id| id as &dyn rusqlite::types::ToSql)
            .collect();
        let mut stmt = match self.conn.prepare(&sql) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let rows = match stmt.query_map(params.as_slice(), |row| {
            row_to_memory(row).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    0,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })
        }) {
            Ok(r) => r,
            Err(_) => return vec![],
        };
        rows.filter_map(|r| r.ok()).collect()
    }

    /// The most recently created live canonical memories, newest first.
    /// Deprecated rows, superseded revisions and non-canonical revisions are
    /// excluded in SQL, before the LIMIT, so a burst of merges or deletions
    /// cannot crowd out older live memories or surface an old canonical
    /// (reached through a freshly merged loser) ahead of a newer one.
    pub fn recent(&self, limit: usize) -> ReinResult<Vec<Memory>> {
        let sql = format!(
            "{} WHERE m.superseded_by IS NULL AND COALESCE(cs.canonical_id, m.id) = m.id \
             AND m.status IN ('active', 'updated') \
             ORDER BY m.created_at DESC LIMIT ?1",
            memory_select_base()
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params![limit], |row| {
            row_to_memory(row).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    0,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })
        })?;
        let memories: Vec<Memory> = rows
            .filter_map(|r| match r {
                Ok(m) => Some(m),
                Err(e) => {
                    tracing::warn!("failed to deserialize memory row: {e}");
                    None
                }
            })
            .collect();
        self.collapse_to_canonicals(memories, limit)
    }

    pub fn get_by_cluster(&self, cluster_id: u32, limit: usize) -> ReinResult<Vec<Memory>> {
        let sql = format!(
            "{} WHERE m.cluster_id = ?1 AND m.superseded_by IS NULL \
             AND m.status IN ('active', 'updated') \
             ORDER BY m.updated_at DESC LIMIT ?2",
            memory_select_base()
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params![cluster_id, limit as i64], |row| {
            row_to_memory(row).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    0,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    pub fn add_memory_evidence(&self, evidence: MemoryEvidence) -> ReinResult<String> {
        let _hub = self.guard_memory_write()?;
        let id = if evidence.id.is_empty() {
            ulid::Ulid::new().to_string()
        } else {
            evidence.id.clone()
        };
        self.conn.execute(
            "INSERT INTO memory_evidence (
                id, canonical_id, memory_id, source_topic, summary, content, keywords, source, created_at, imported_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            rusqlite::params![
                &id,
                evidence.canonical_id,
                evidence.memory_id,
                evidence.source_topic,
                evidence.summary,
                evidence.content,
                serde_json::to_string(&evidence.keywords)?,
                evidence.source.as_str(),
                evidence.created_at.to_rfc3339(),
                evidence.imported_at.to_rfc3339(),
            ],
        )?;
        Ok(id)
    }

    pub fn snapshot_memory_as_evidence(
        &self,
        canonical_id: &str,
        memory: &Memory,
    ) -> ReinResult<String> {
        let id = self.add_memory_evidence(MemoryEvidence {
            id: String::new(),
            canonical_id: canonical_id.to_string(),
            memory_id: Some(memory.id.clone()),
            source_topic: memory.topic.clone(),
            summary: memory.summary.clone(),
            content: memory.content.clone(),
            keywords: memory.keywords.clone(),
            source: memory.source,
            created_at: memory.created_at,
            imported_at: Utc::now(),
        })?;
        let _ = self.refresh_canonical_state(canonical_id);
        Ok(id)
    }

    pub fn list_memory_evidence(
        &self,
        canonical_id: &str,
        limit: usize,
    ) -> ReinResult<Vec<MemoryEvidence>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM memory_evidence WHERE canonical_id = ?1 ORDER BY imported_at DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(rusqlite::params![canonical_id, limit as i64], |row| {
            row_to_memory_evidence(row).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    0,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    /// Un-truncated row count for a canonical's evidence. Used by
    /// `get_memory` so the GUI can display an honest total ("Showing N of
    /// M") even when the inline preview is capped. Uses the
    /// `idx_memory_evidence_canonical` index, so cost is O(log n).
    ///
    /// Excludes the canonical's own row (`memory_id = canonical_id`),
    /// matching the filter `get_memory` applies to `list_memory_evidence`
    /// before returning to the UI. Without this exclusion `evidence_total`
    /// would always be off-by-one against the rendered list.
    pub fn count_memory_evidence(&self, canonical_id: &str) -> ReinResult<usize> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM memory_evidence \
             WHERE canonical_id = ?1 AND (memory_id IS NULL OR memory_id <> ?1)",
            rusqlite::params![canonical_id],
            |row| row.get(0),
        )?;
        Ok(count.max(0) as usize)
    }

    /// Full evidence history for a canonical, ordered oldest-first. No
    /// LIMIT — the caller (e.g. `ops/resummerize.rs`) needs every row so the
    /// Lossless Compression Contract's `no_new_facts` check sees the entire
    /// input corpus and `build_prompt` renders evidence in chronological
    /// order. The v0.23.0-rc1 bug was that resummerize used
    /// `list_memory_evidence(id, 1_000)`, which silently truncated long
    /// histories and returned them newest-first despite the prompt text
    /// claiming "oldest first — newer merges appear later".
    pub fn list_all_memory_evidence_oldest_first(
        &self,
        canonical_id: &str,
    ) -> ReinResult<Vec<MemoryEvidence>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM memory_evidence WHERE canonical_id = ?1 ORDER BY imported_at ASC",
        )?;
        let rows = stmt.query_map(rusqlite::params![canonical_id], |row| {
            row_to_memory_evidence(row).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    0,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    pub fn record_dedup_decision(&self, decision: DedupDecision) -> ReinResult<String> {
        let id = if decision.id.is_empty() {
            ulid::Ulid::new().to_string()
        } else {
            decision.id.clone()
        };
        self.conn.execute(
            "INSERT INTO dedup_decisions (
                id, winner_id, loser_id, canonical_id, lexical_score, embedding_score,
                relation, confidence, reason, operator, reversible, merged_summary,
                novel_facts, conflict_detected, payload, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
            rusqlite::params![
                &id,
                decision.winner_id,
                decision.loser_id,
                decision.canonical_id,
                decision.lexical_score,
                decision.embedding_score,
                decision.relation.as_str(),
                decision.confidence,
                decision.reason,
                decision.operator,
                if decision.reversible { 1 } else { 0 },
                decision.merged_summary,
                serde_json::to_string(&decision.novel_facts)?,
                if decision.conflict_detected { 1 } else { 0 },
                decision.payload.map(|value| value.to_string()),
                decision.created_at.to_rfc3339(),
            ],
        )?;
        Ok(id)
    }

    pub fn list_dedup_decisions(
        &self,
        canonical_id: Option<&str>,
        limit: usize,
    ) -> ReinResult<Vec<DedupDecision>> {
        self.list_dedup_decisions_filtered(canonical_id, None, limit)
    }

    /// Like [`list_dedup_decisions`] but supports an additional optional
    /// `operator` filter (e.g. `"llm_verdict"` or `"auto"`).
    pub fn list_dedup_decisions_filtered(
        &self,
        canonical_id: Option<&str>,
        operator: Option<&str>,
        limit: usize,
    ) -> ReinResult<Vec<DedupDecision>> {
        let map_err = |e: ReinError| {
            rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(e))
        };
        let decisions = match (canonical_id, operator) {
            (Some(cid), Some(op)) => {
                let mut stmt = self.conn.prepare(
                    "SELECT * FROM dedup_decisions \
                     WHERE canonical_id = ?1 AND operator = ?2 \
                     ORDER BY created_at DESC LIMIT ?3",
                )?;
                let rows = stmt.query_map(rusqlite::params![cid, op, limit as i64], |row| {
                    row_to_dedup_decision(row).map_err(map_err)
                })?;
                rows.filter_map(|r| r.ok()).collect()
            }
            (Some(cid), None) => {
                let mut stmt = self.conn.prepare(
                    "SELECT * FROM dedup_decisions WHERE canonical_id = ?1 \
                     ORDER BY created_at DESC LIMIT ?2",
                )?;
                let rows = stmt.query_map(rusqlite::params![cid, limit as i64], |row| {
                    row_to_dedup_decision(row).map_err(map_err)
                })?;
                rows.filter_map(|r| r.ok()).collect()
            }
            (None, Some(op)) => {
                let mut stmt = self.conn.prepare(
                    "SELECT * FROM dedup_decisions WHERE operator = ?1 \
                     ORDER BY created_at DESC LIMIT ?2",
                )?;
                let rows = stmt.query_map(rusqlite::params![op, limit as i64], |row| {
                    row_to_dedup_decision(row).map_err(map_err)
                })?;
                rows.filter_map(|r| r.ok()).collect()
            }
            (None, None) => {
                let mut stmt = self
                    .conn
                    .prepare("SELECT * FROM dedup_decisions ORDER BY created_at DESC LIMIT ?1")?;
                let rows = stmt.query_map(rusqlite::params![limit as i64], |row| {
                    row_to_dedup_decision(row).map_err(map_err)
                })?;
                rows.filter_map(|r| r.ok()).collect()
            }
        };
        Ok(decisions)
    }

    pub fn list_canonical_memories(&self, limit: usize) -> ReinResult<Vec<Memory>> {
        let sql = format!(
            "{} WHERE m.superseded_by IS NULL AND COALESCE(cs.canonical_id, m.id) = m.id \
             AND m.status IN ('active', 'updated') \
             ORDER BY m.updated_at DESC LIMIT ?1",
            memory_select_base()
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params![limit as i64], |row| {
            row_to_memory(row).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    0,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    /// Persist a raw session artifact separately from derived memories.
    pub fn store_session_artifact(&self, mut artifact: SessionArtifact) -> ReinResult<String> {
        let id = if artifact.id.is_empty() {
            ulid::Ulid::new().to_string()
        } else {
            artifact.id.clone()
        };
        artifact.id = id.clone();
        let created_at = if artifact.created_at.timestamp() == 0 {
            Utc::now()
        } else {
            artifact.created_at
        };

        self.conn.execute(
            "INSERT INTO session_artifacts (
                id, schema_version, artifact_kind, session_id, title, summary, source_agent,
                source_label, is_subagent, started_at, ended_at, turn_count, transcript_text,
                transcript_json, episode_id, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
            rusqlite::params![
                &artifact.id,
                artifact.schema_version,
                artifact.artifact_kind,
                artifact.session_id,
                artifact.title,
                artifact.summary,
                artifact.source_agent,
                artifact.source_label,
                if artifact.is_subagent { 1 } else { 0 },
                artifact.started_at.map(|dt| dt.to_rfc3339()),
                artifact.ended_at.map(|dt| dt.to_rfc3339()),
                artifact.turn_count,
                artifact.transcript_text,
                artifact.transcript_json,
                artifact.episode_id,
                created_at.to_rfc3339(),
            ],
        )?;

        Ok(id)
    }

    /// Link a raw session artifact to the episode created from it.
    pub fn link_session_artifact_episode(
        &self,
        artifact_id: &str,
        episode_id: &str,
    ) -> ReinResult<()> {
        let rows = self.conn.execute(
            "UPDATE session_artifacts SET episode_id = ?1 WHERE id = ?2",
            rusqlite::params![episode_id, artifact_id],
        )?;
        if rows == 0 {
            return Err(ReinError::NotFound(format!(
                "session artifact '{}' not found",
                artifact_id
            )));
        }
        Ok(())
    }
}

/// Map a rusqlite Row to a Memory struct.
///
/// Expected column order matches `SELECT * FROM memories`:
/// id, layer, topic, summary, content, keywords, importance, source,
/// strength, decay_lambda, access_count, superseded_by, related_ids,
/// created_at, updated_at, last_accessed
pub fn row_to_memory(row: &rusqlite::Row) -> ReinResult<Memory> {
    let id: String = row.get("id").map_err(ReinError::Database)?;
    let layer_str: String = row.get("layer").map_err(ReinError::Database)?;
    let topic: String = row.get("topic").map_err(ReinError::Database)?;
    let summary: String = row.get("summary").map_err(ReinError::Database)?;
    let content: String = row.get("content").map_err(ReinError::Database)?;
    let keywords_json: String = row.get("keywords").map_err(ReinError::Database)?;
    let importance_str: String = row.get("importance").map_err(ReinError::Database)?;
    let source_str: String = row.get("source").map_err(ReinError::Database)?;
    let strength: f64 = row.get("strength").map_err(ReinError::Database)?;
    let decay_lambda: f64 = row.get("decay_lambda").map_err(ReinError::Database)?;
    let access_count: u32 = row.get("access_count").map_err(ReinError::Database)?;
    let superseded_by: Option<String> = row.get("superseded_by").map_err(ReinError::Database)?;
    let canonical_id: Option<String> = row.get("canonical_id").unwrap_or(None);
    let support_count: u32 = row.get("support_count").unwrap_or(1);
    let merge_count: u32 = row.get("merge_count").unwrap_or(0);
    let dedup_confidence: f32 = row.get("dedup_confidence").unwrap_or(1.0);
    let source_diversity: f32 = row.get("source_diversity").unwrap_or(1.0);
    let contradiction_score: f32 = row.get("contradiction_score").unwrap_or(0.0);
    let related_ids_json: String = row.get("related_ids").map_err(ReinError::Database)?;
    let concept_ids_json: String = row.get("concept_ids").unwrap_or_else(|_| "[]".to_string());
    let status_str: String = row
        .get::<_, String>("status")
        .unwrap_or_else(|_| "active".to_string());
    // v0.26 Cap C: archival summary fields are optional and may be absent from
    // SELECTs that don't project them (e.g. `SELECT * FROM memories WHERE topic`
    // on a pre-migration DB). `unwrap_or(None)` mirrors `canonical_id` above —
    // a missing column reads as `None`, never as an error.
    let archival_summary: Option<String> = row.get("archival_summary").unwrap_or(None);
    let archival_summary_at: Option<i64> = row.get("archival_summary_at").unwrap_or(None);
    let archival_summary_version: Option<u32> = row.get("archival_summary_version").unwrap_or(None);
    let created_at_str: String = row.get("created_at").map_err(ReinError::Database)?;
    let updated_at_str: String = row.get("updated_at").map_err(ReinError::Database)?;
    let last_accessed_str: String = row.get("last_accessed").map_err(ReinError::Database)?;

    let layer = MemoryLayer::from_str(&layer_str).map_err(ReinError::Config)?;
    let importance = Importance::from_str(&importance_str).map_err(ReinError::Config)?;
    let source = Source::from_str(&source_str).map_err(ReinError::Config)?;
    let status = MemoryStatus::from_str(&status_str).unwrap_or_default();

    let keywords: Vec<String> = serde_json::from_str(&keywords_json)?;
    let related_ids: Vec<String> = serde_json::from_str(&related_ids_json)?;
    let concept_ids: Vec<String> = serde_json::from_str(&concept_ids_json).unwrap_or_default();

    let created_at = DateTime::parse_from_rfc3339(&created_at_str)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|e| ReinError::Config(format!("invalid created_at: {e}")))?;
    let updated_at = DateTime::parse_from_rfc3339(&updated_at_str)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|e| ReinError::Config(format!("invalid updated_at: {e}")))?;
    let last_accessed = DateTime::parse_from_rfc3339(&last_accessed_str)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|e| ReinError::Config(format!("invalid last_accessed: {e}")))?;

    Ok(Memory {
        id,
        layer,
        topic,
        summary,
        content,
        keywords,
        importance,
        source,
        strength,
        decay_lambda,
        access_count,
        superseded_by,
        canonical_id,
        support_count,
        merge_count,
        dedup_confidence,
        source_diversity,
        contradiction_score,
        related_ids,
        concept_ids,
        status,
        embedding: None,
        tier: row
            .get::<_, String>("tier")
            .unwrap_or_else(|_| "warm".to_string())
            .parse()
            .unwrap_or_default(),
        cluster_id: row.get::<_, Option<u32>>("cluster_id").unwrap_or(None),
        archival_summary,
        archival_summary_at,
        archival_summary_version,
        created_at,
        updated_at,
        last_accessed,
    })
}

fn row_to_memory_evidence(row: &rusqlite::Row) -> ReinResult<MemoryEvidence> {
    let created_at: String = row.get("created_at").map_err(ReinError::Database)?;
    let imported_at: String = row.get("imported_at").map_err(ReinError::Database)?;
    let keywords_json: String = row.get("keywords").map_err(ReinError::Database)?;
    Ok(MemoryEvidence {
        id: row.get("id").map_err(ReinError::Database)?,
        canonical_id: row.get("canonical_id").map_err(ReinError::Database)?,
        memory_id: row.get("memory_id").unwrap_or(None),
        source_topic: row.get("source_topic").map_err(ReinError::Database)?,
        summary: row.get("summary").map_err(ReinError::Database)?,
        content: row.get("content").map_err(ReinError::Database)?,
        keywords: serde_json::from_str(&keywords_json).unwrap_or_default(),
        source: Source::from_str(
            &row.get::<_, String>("source")
                .map_err(ReinError::Database)?,
        )
        .map_err(ReinError::Config)?,
        created_at: DateTime::parse_from_rfc3339(&created_at)
            .map(|dt| dt.with_timezone(&Utc))
            .map_err(|e| ReinError::Config(format!("invalid evidence created_at: {e}")))?,
        imported_at: DateTime::parse_from_rfc3339(&imported_at)
            .map(|dt| dt.with_timezone(&Utc))
            .map_err(|e| ReinError::Config(format!("invalid evidence imported_at: {e}")))?,
    })
}

fn row_to_dedup_decision(row: &rusqlite::Row) -> ReinResult<DedupDecision> {
    let novel_facts_json: String = row
        .get::<_, String>("novel_facts")
        .unwrap_or_else(|_| "[]".to_string());
    let created_at: String = row.get("created_at").map_err(ReinError::Database)?;
    let payload_str: Option<String> = row.get("payload").unwrap_or(None);
    Ok(DedupDecision {
        id: row.get("id").map_err(ReinError::Database)?,
        winner_id: row.get("winner_id").unwrap_or(None),
        loser_id: row.get("loser_id").unwrap_or(None),
        canonical_id: row.get("canonical_id").unwrap_or(None),
        lexical_score: row.get("lexical_score").unwrap_or(None),
        embedding_score: row.get("embedding_score").unwrap_or(None),
        relation: row
            .get::<_, String>("relation")
            .map_err(ReinError::Database)?
            .parse()
            .map_err(ReinError::Config)?,
        confidence: row.get::<_, f32>("confidence").unwrap_or(0.0),
        reason: row.get("reason").map_err(ReinError::Database)?,
        operator: row
            .get::<_, String>("operator")
            .unwrap_or_else(|_| "auto".to_string()),
        reversible: row.get::<_, i64>("reversible").unwrap_or(1) != 0,
        merged_summary: row.get("merged_summary").unwrap_or(None),
        novel_facts: serde_json::from_str(&novel_facts_json).unwrap_or_default(),
        conflict_detected: row.get::<_, i64>("conflict_detected").unwrap_or(0) != 0,
        payload: payload_str.and_then(|value| serde_json::from_str(&value).ok()),
        created_at: DateTime::parse_from_rfc3339(&created_at)
            .map(|dt| dt.with_timezone(&Utc))
            .map_err(|e| ReinError::Config(format!("invalid dedup_decision created_at: {e}")))?,
    })
}

impl MemoryStore for SqliteStore {
    fn store(&self, mut memory: Memory) -> ReinResult<String> {
        // Normalize topic to prevent fragmentation (case, hyphen, underscore variants)
        memory.topic = crate::ops::normalize_topic_name(&memory.topic);

        let id = if memory.id.is_empty() {
            ulid::Ulid::new().to_string()
        } else {
            memory.id.clone()
        };
        memory.id = id.clone();
        let now = Utc::now();
        memory.created_at = now;
        memory.updated_at = now;
        memory.last_accessed = now;

        let keywords_json = serde_json::to_string(&memory.keywords)?;
        let related_ids_json = serde_json::to_string(&memory.related_ids)?;
        let concept_ids_json = serde_json::to_string(&memory.concept_ids)?;

        // Store layer as uppercase for SQL CHECK constraint
        let layer_db = match memory.layer {
            MemoryLayer::LTM => "LTM",
            MemoryLayer::STM => "STM",
        };

        // Codex round-13 P2: the memory row and its vector are one unit. A
        // failed vector write must not leave an FTS-visible memory behind for
        // callers without an outer transaction (`migrate_from_qmd`), where the
        // INSERT above would otherwise autocommit and a retry would duplicate
        // the row. A provenance refusal is the one non-fatal case: the memory
        // is kept without a vector (see `write_vector_or_flag`).
        self.conn.execute_batch("SAVEPOINT store_memory")?;
        // Asked inside the savepoint, so the answer and the insert are one
        // transaction: a role committed by another process in between
        // fails the insert instead of slipping past.
        let _hub = match self.guard_memory_write() {
            Ok(scope) => scope,
            Err(e) => {
                let _ = self.conn.execute_batch("ROLLBACK TO store_memory");
                let _ = self.conn.execute_batch("RELEASE store_memory");
                return Err(e);
            }
        };
        let vector_written = (|| -> ReinResult<bool> {
            self.conn.execute(
            "INSERT INTO memories (id, layer, topic, summary, content, keywords, importance, source,
             strength, decay_lambda, access_count, superseded_by, related_ids, concept_ids, status,
             tier, cluster_id, created_at, updated_at, last_accessed)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20)",
            rusqlite::params![
                id,
                layer_db,
                memory.topic,
                memory.summary,
                memory.content,
                keywords_json,
                memory.importance.as_str(),
                memory.source.as_str(),
                memory.strength,
                memory.decay_lambda,
                memory.access_count,
                memory.superseded_by,
                related_ids_json,
                concept_ids_json,
                memory.status.to_string(),
                memory.tier.to_string(),
                memory.cluster_id,
                memory.created_at.to_rfc3339(),
                memory.updated_at.to_rfc3339(),
                memory.last_accessed.to_rfc3339(),
            ],
        )?;

            match memory.embedding {
                Some(ref emb) => self.write_vector_or_flag(&id, emb),
                None => Ok(false),
            }
        })();
        let vector_written = match vector_written {
            Ok(written) => {
                if let Err(e) = self.conn.execute_batch("RELEASE store_memory") {
                    let _ = self.conn.execute_batch("ROLLBACK TO store_memory");
                    let _ = self.conn.execute_batch("RELEASE store_memory");
                    return Err(e.into());
                }
                written
            }
            Err(e) => {
                let _ = self.conn.execute_batch("ROLLBACK TO store_memory");
                let _ = self.conn.execute_batch("RELEASE store_memory");
                return Err(e);
            }
        };

        // Update side indexes (reuse keywords_json from above)
        self.update_tantivy(
            &id,
            &memory.topic,
            &memory.summary,
            &memory.content,
            &keywords_json,
        );
        self.update_hnsw(&id, memory.embedding.as_deref().filter(|_| vector_written));
        let _ = self.snapshot_memory_as_evidence(&id, &memory);
        // v0.39 #A5: durable triple persistence (flag-gated, best-effort —
        // never aborts the memory write, mirroring the side-index updates).
        let _ = self.maybe_persist_triples(&id, &memory.content);

        Ok(id)
    }

    fn get(&self, id: &str) -> ReinResult<Memory> {
        let sql = format!("{} WHERE m.id = ?1", memory_select_base());
        let mut stmt = self.conn.prepare(&sql)?;
        let memory = stmt
            .query_row(rusqlite::params![id], |row| {
                row_to_memory(row).map_err(|e| {
                    rusqlite::Error::FromSqlConversionFailure(
                        0,
                        rusqlite::types::Type::Text,
                        Box::new(e),
                    )
                })
            })
            .map_err(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => {
                    ReinError::NotFound(format!("memory {id} not found"))
                }
                other => ReinError::Database(other),
            })?;

        Ok(memory)
    }

    fn update(&self, memory: &Memory) -> ReinResult<()> {
        let _hub = self.guard_memory_write()?;
        let previous = self.get(&memory.id)?;
        let keywords_json = serde_json::to_string(&memory.keywords)?;
        let related_ids_json = serde_json::to_string(&memory.related_ids)?;
        let concept_ids_json = serde_json::to_string(&memory.concept_ids)?;
        let now = Utc::now();
        let semantic_changed = previous.topic != memory.topic
            || previous.summary != memory.summary
            || previous.content != memory.content;

        let layer_db = match memory.layer {
            MemoryLayer::LTM => "LTM",
            MemoryLayer::STM => "STM",
        };

        // Auto-set status to "updated" when content changes
        let status = if memory.status == MemoryStatus::Active {
            MemoryStatus::Updated
        } else {
            memory.status
        };

        // Codex round-13 P2: row update and vector refresh commit together;
        // see `store` for the rationale.
        self.conn.execute_batch("SAVEPOINT update_memory")?;
        let refreshed = (|| -> ReinResult<(Option<Vec<f32>>, bool)> {
            let mut vector_refused = false;
            let rows = self.conn.execute(
                "UPDATE memories SET layer=?1, topic=?2, summary=?3, content=?4, keywords=?5,
             importance=?6, source=?7, strength=?8, decay_lambda=?9, access_count=?10,
             superseded_by=?11, related_ids=?12, concept_ids=?13, status=?14, tier=?15,
             cluster_id=?16, updated_at=?17, last_accessed=?18 WHERE id=?19",
                rusqlite::params![
                    layer_db,
                    memory.topic,
                    memory.summary,
                    memory.content,
                    keywords_json,
                    memory.importance.as_str(),
                    memory.source.as_str(),
                    memory.strength,
                    memory.decay_lambda,
                    memory.access_count,
                    memory.superseded_by,
                    related_ids_json,
                    concept_ids_json,
                    status.to_string(),
                    memory.tier.to_string(),
                    memory.cluster_id,
                    now.to_rfc3339(),
                    memory.last_accessed.to_rfc3339(),
                    memory.id,
                ],
            )?;

            if rows == 0 {
                return Err(ReinError::NotFound(format!(
                    "memory {} not found",
                    memory.id
                )));
            }

            // v0.39 #A5: refresh durable triples when content changed (flag-gated,
            // best-effort). DELETE-then-INSERT keeps the persisted fact set in sync
            // with a rewritten canonical (MergeInto append / intelligent-merge
            // synthesis), so stale facts from prior content cannot accumulate.
            if previous.content != memory.content {
                let _ = self.maybe_persist_triples(&memory.id, &memory.content);
            }

            // v0.26.2 hotfix: when a cold-tier memory's semantic fields (topic /
            // summary / content) change, the previously generated `archival_summary`
            // is now stale and would keep being surfaced by
            // `recall.rs::maybe_archival_summary_for_recall` (its version still
            // matches `ARCHIVAL_SUMMARY_VERSION`). Null the summary fields and
            // re-flag for the cold-archive worker so it regenerates against the
            // current text. Also clear any in-flight claim lease so a stale worker
            // can't finish into the now-invalidated row.
            //
            // Hot/Warm rows with stale archival_summary data are harmless (the
            // recall gate filters by tier first), and a follow-up M5 tier
            // recompute will overwrite needs_archival_summary if the row is no
            // longer cold.
            if semantic_changed {
                // v0.26.2 R2 Codex F2: also clear `archival_summary_at` so the
                // model invariant "timestamp is None iff summary is None" holds.
                // Otherwise the GUI surface and recall metadata would expose a
                // stale generated-at timestamp pointing at content that no longer
                // exists, until the worker regenerates the summary.
                //
                // v0.27.5 R1 — also clear `last_too_large_at`. The backoff stamp
                // is only meaningful while the row's CURRENT content was rejected
                // for being oversized; on semantic_changed the body / summary /
                // topic was rewritten, so the prior verdict no longer applies and
                // the row should compete for a claim slot at full priority again.
                self.conn.execute(
                    "UPDATE memories
                 SET archival_summary = NULL,
                     archival_summary_at = NULL,
                     archival_summary_version = NULL,
                     needs_archival_summary = 1,
                     in_progress_archival_summary_at = NULL,
                     archival_claim_token = NULL,
                     last_too_large_at = NULL
                 WHERE id = ?1",
                    rusqlite::params![memory.id],
                )?;
            }
            // v0.26.2 R7 F1 + R10 F1: drop the `cold_archive` fallback row
            // ONLY when the body actually changed. `semantic_changed` includes
            // topic + summary edits; deleting on those would wipe the only
            // pre-strip full body for cold rows where `memory.content` is
            // already the M5-stripped summary, leaving Cap C's worker with
            // nothing better to compress than the truncated summary itself.
            // Restrict the invalidation to real `content` rewrites — that's
            // the case where the archived body is genuinely stale.
            let content_changed = previous.content != memory.content;
            if content_changed {
                self.conn.execute(
                    "DELETE FROM cold_archive WHERE memory_id = ?1",
                    rusqlite::params![memory.id],
                )?;
            }

            let refreshed_embedding = if let Some(embedding) = memory.embedding.clone() {
                if self.write_vector_or_flag(&memory.id, &embedding)? {
                    Some(embedding)
                } else {
                    vector_refused = true;
                    None
                }
            } else if semantic_changed {
                if let Some(cached) = self.cached_embedding_for_memory(memory) {
                    if self.write_vector_or_flag(&memory.id, &cached)? {
                        Some(cached)
                    } else {
                        vector_refused = true;
                        None
                    }
                } else {
                    // Never leave a stale vector row behind when the semantic
                    // fields changed — and never leave the memory without a
                    // vector for good either: flag it so the deferred
                    // embedding sweep (`run_vec_dedup`, `needs_vec_dedup = 1`)
                    // re-embeds it. Without the flag an edited memory silently
                    // dropped out of vector recall until a full warmup.
                    vec::delete_embedding(&self.conn, &memory.id)?;
                    self.conn.execute(
                        "UPDATE memories SET needs_vec_dedup = 1 WHERE id = ?1",
                        rusqlite::params![memory.id],
                    )?;
                    None
                }
            } else {
                None
            };
            Ok((refreshed_embedding, vector_refused))
        })();
        let (refreshed_embedding, vector_refused) = match refreshed {
            Ok(value) => {
                if let Err(e) = self.conn.execute_batch("RELEASE update_memory") {
                    let _ = self.conn.execute_batch("ROLLBACK TO update_memory");
                    let _ = self.conn.execute_batch("RELEASE update_memory");
                    return Err(e.into());
                }
                value
            }
            Err(e) => {
                let _ = self.conn.execute_batch("ROLLBACK TO update_memory");
                let _ = self.conn.execute_batch("RELEASE update_memory");
                return Err(e);
            }
        };

        // Update side indexes (reuse keywords_json from above)
        self.update_tantivy(
            &memory.id,
            &memory.topic,
            &memory.summary,
            &memory.content,
            &keywords_json,
        );
        if let Some(embedding) = refreshed_embedding.as_deref() {
            self.update_hnsw(&memory.id, Some(embedding));
        } else if semantic_changed || vector_refused {
            self.remove_from_hnsw(&memory.id);
        }

        Ok(())
    }

    fn delete(&self, id: &str) -> ReinResult<()> {
        self.delete_in_transaction(id, |_| Ok(()), false)
    }

    fn search_fts(
        &self,
        query: &str,
        topic: Option<&str>,
        limit: usize,
    ) -> ReinResult<Vec<Memory>> {
        let results = fts::search_fts(&self.conn, query, topic, limit)?;
        let memories = results.into_iter().map(|(m, _)| m).collect();
        self.collapse_to_canonicals(memories, limit)
    }

    fn search_vec(
        &self,
        embedding: &[f32],
        topic: Option<&str>,
        limit: usize,
    ) -> ReinResult<Vec<Memory>> {
        // Fetch more than needed to compensate for topic filtering
        let fetch_limit = if topic.is_some() { limit * 3 } else { limit };
        let results = vec::search_vec(&self.conn, embedding, None, fetch_limit)?;
        let mut memories = Vec::new();
        for (id, _distance) in results {
            match self.get_canonical(&id) {
                Ok(m) => {
                    if let Some(t) = topic {
                        if m.topic == t || crate::extract::topics_are_variants(&m.topic, t) {
                            memories.push(m);
                        }
                    } else {
                        memories.push(m);
                    }
                }
                Err(ReinError::NotFound(_)) => continue,
                Err(e) => return Err(e),
            }
        }
        self.collapse_to_canonicals(memories, limit)
    }

    fn apply_decay(&self) -> ReinResult<u64> {
        // Check if decay was run recently
        let last_decay: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM metadata WHERE key = 'last_decay_at'",
                [],
                |row| row.get(0),
            )
            .ok();

        if let Some(ref last) = last_decay {
            if let Ok(dt) = DateTime::parse_from_rfc3339(last) {
                let hours = (Utc::now() - dt.with_timezone(&Utc)).num_hours();
                if hours < 24 {
                    return Ok(0);
                }
            }
        }

        let now = Utc::now();

        // Fetch all non-critical memories
        let mut stmt = self.conn.prepare(
            "SELECT id, layer, decay_lambda, access_count, last_accessed, strength
             FROM memories WHERE importance != 'critical'",
        )?;

        struct DecayRow {
            id: String,
            new_strength: f64,
            // Snapshot of last_accessed so the UPDATE is a conditional CAS: if another
            // writer (e.g. intelligent_merge, record_access) bumps this row's
            // last_accessed between the SELECT above and the UPDATE below, the WHERE
            // clause misses and the stale decay value is discarded rather than
            // clobbering the fresher strength.
            last_accessed_snapshot: String,
        }

        let updates: Vec<DecayRow> = stmt
            .query_map([], |row| {
                let id: String = row.get(0)?;
                let layer_str: String = row.get(1)?;
                let decay_lambda: f64 = row.get(2)?;
                let access_count: u32 = row.get(3)?;
                let last_accessed_str: String = row.get(4)?;
                let _strength: f64 = row.get(5)?;

                Ok((id, layer_str, decay_lambda, access_count, last_accessed_str))
            })?
            .filter_map(|r| match r {
                Ok(v) => Some(v),
                Err(e) => {
                    tracing::warn!("failed to deserialize memory row: {e}");
                    None
                }
            })
            .filter_map(
                |(id, layer_str, decay_lambda, access_count, last_accessed_str)| {
                    let last_accessed = DateTime::parse_from_rfc3339(&last_accessed_str).ok()?;
                    let days =
                        (now - last_accessed.with_timezone(&Utc)).num_seconds() as f64 / 86400.0;
                    if days <= 0.0 {
                        return None;
                    }

                    let lambda_eff = decay_lambda / (1.0 + access_count as f64 * 0.2);
                    let layer = MemoryLayer::from_str(&layer_str).ok()?;
                    let beta = layer.beta();
                    let new_strength = (-lambda_eff * days.powf(beta)).exp();

                    Some(DecayRow {
                        id,
                        new_strength,
                        last_accessed_snapshot: last_accessed_str,
                    })
                },
            )
            .collect();

        let count = updates.len() as u64;
        // Use SAVEPOINT instead of BEGIN TRANSACTION so this can nest inside
        // an outer SAVEPOINT (e.g., GC dry-run preview).
        self.conn.execute_batch("SAVEPOINT decay_batch")?;
        // Any failure, the RELEASE included, rolls back to the savepoint and
        // releases it, so the connection is not left inside it.
        let result = (|| -> ReinResult<()> {
            for u in &updates {
                self.conn.execute(
                    "UPDATE memories SET strength = ?1 WHERE id = ?2 AND last_accessed = ?3",
                    rusqlite::params![u.new_strength, u.id, u.last_accessed_snapshot],
                )?;
            }
            // Record last decay time inside the savepoint (not after)
            self.conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES ('last_decay_at', ?1)",
                rusqlite::params![now.to_rfc3339()],
            )?;
            self.conn.execute_batch("RELEASE decay_batch")?;
            Ok(())
        })();
        if let Err(e) = result {
            let _ = self.conn.execute_batch("ROLLBACK TO decay_batch");
            let _ = self.conn.execute_batch("RELEASE decay_batch");
            return Err(e);
        }

        Ok(count)
    }

    fn prune(&self, threshold: f64) -> ReinResult<u64> {
        let mem_pruned = self.prune_memories_only(threshold, false)?;
        let concept_pruned = self.prune_low_quality_concepts().unwrap_or(0);
        if concept_pruned > 0 {
            tracing::info!("pruned {concept_pruned} low-quality concepts");
        }
        Ok(mem_pruned + concept_pruned)
    }

    fn list_topics(&self) -> ReinResult<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT topic FROM memories GROUP BY topic ORDER BY COUNT(*) DESC")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    fn consolidate(&self, topic: &str) -> ReinResult<Vec<Memory>> {
        let _hub = self.guard_memory_write()?;
        // Use SAVEPOINT for nesting safety (may be called within an existing transaction)
        self.conn.execute_batch("SAVEPOINT consolidate")?;

        // Collect all memories for the topic
        let memories: Vec<Memory> = {
            let mut stmt = self
                .conn
                .prepare("SELECT * FROM memories WHERE topic = ?1 AND status = 'active' AND superseded_by IS NULL")?;
            let rows = stmt.query_map(rusqlite::params![topic], |row| {
                row_to_memory(row).map_err(|e| {
                    rusqlite::Error::FromSqlConversionFailure(
                        0,
                        rusqlite::types::Type::Text,
                        Box::new(e),
                    )
                })
            })?;
            rows.collect::<Result<Vec<_>, _>>()?
        };

        // Delete all memories for the topic
        if let Err(e) = self.conn.execute(
            "DELETE FROM memories WHERE topic = ?1",
            rusqlite::params![topic],
        ) {
            let _ = self
                .conn
                .execute_batch("ROLLBACK TO consolidate; RELEASE consolidate");
            return Err(e.into());
        }

        // Clean side indexes for deleted memories
        for m in &memories {
            self.remove_from_tantivy(&m.id);
            self.remove_from_hnsw(&m.id);
        }

        self.conn.execute_batch("RELEASE consolidate")?;
        Ok(memories)
    }

    fn stats(&self) -> ReinResult<StoreStats> {
        let total_memories: usize =
            self.conn
                .query_row("SELECT COUNT(*) FROM memories", [], |row| row.get(0))?;
        let ltm_count: usize = self.conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE layer = 'LTM'",
            [],
            |row| row.get(0),
        )?;
        let stm_count: usize = self.conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE layer = 'STM'",
            [],
            |row| row.get(0),
        )?;
        let topic_count: usize =
            self.conn
                .query_row("SELECT COUNT(DISTINCT topic) FROM memories", [], |row| {
                    row.get(0)
                })?;
        let avg_strength: f64 = self.conn.query_row(
            "SELECT COALESCE(AVG(strength), 0.0) FROM memories",
            [],
            |row| row.get(0),
        )?;

        let memoir_count: usize = self
            .conn
            .query_row("SELECT COUNT(*) FROM memoirs", [], |row| row.get(0))
            .unwrap_or(0);
        let concept_count: usize = self
            .conn
            .query_row("SELECT COUNT(*) FROM concepts", [], |row| row.get(0))
            .unwrap_or(0);
        let link_count: usize = self
            .conn
            .query_row("SELECT COUNT(*) FROM concept_links", [], |row| row.get(0))
            .unwrap_or(0);
        let hot_count: usize = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM memories WHERE tier = 'hot'",
                [],
                |row| row.get(0),
            )
            .unwrap_or(0);
        let warm_count: usize = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM memories WHERE tier = 'warm'",
                [],
                |row| row.get(0),
            )
            .unwrap_or(0);
        let cold_count: usize = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM memories WHERE tier = 'cold'",
                [],
                |row| row.get(0),
            )
            .unwrap_or(0);

        Ok(StoreStats {
            total_memories,
            ltm_count,
            stm_count,
            topic_count,
            avg_strength,
            memoir_count,
            concept_count,
            link_count,
            hot_count,
            warm_count,
            cold_count,
        })
    }

    fn health(&self, topic: Option<&str>) -> ReinResult<Vec<HealthReport>> {
        fn parse_health_row(row: &rusqlite::Row) -> rusqlite::Result<HealthReport> {
            let topic: String = row.get(0)?;
            let count: usize = row.get(1)?;
            let avg_strength: f64 = row.get(2)?;
            let stale_count: usize = row.get(3)?;
            Ok(HealthReport {
                topic,
                count,
                avg_strength,
                stale_count,
                needs_consolidation: count > 10,
            })
        }

        let reports = if let Some(t) = topic {
            let mut stmt = self.conn.prepare(
                "SELECT topic, COUNT(*) as cnt, AVG(strength) as avg_s,
                        SUM(CASE WHEN strength < 0.3 THEN 1 ELSE 0 END) as stale
                 FROM memories WHERE topic = ?1
                 GROUP BY topic",
            )?;
            let rows = stmt.query_map(rusqlite::params![t], parse_health_row)?;
            rows.collect::<Result<Vec<_>, _>>()?
        } else {
            let mut stmt = self.conn.prepare(
                "SELECT topic, COUNT(*) as cnt, AVG(strength) as avg_s,
                        SUM(CASE WHEN strength < 0.3 THEN 1 ELSE 0 END) as stale
                 FROM memories
                 GROUP BY topic
                 ORDER BY cnt DESC",
            )?;
            let rows = stmt.query_map([], parse_health_row)?;
            rows.collect::<Result<Vec<_>, _>>()?
        };

        Ok(reports)
    }
}

impl SqliteStore {
    /// SQL-only DELETE for dry-run preview: removes from SQLite but does NOT
    /// touch Tantivy/HNSW side indexes. Intended to run inside a SAVEPOINT
    /// that will be rolled back, so concept evaluation sees the correct state.
    ///
    /// On a hub it deletes nothing, like [`Self::prune_memories_only`].
    pub(crate) fn prune_memories_sql_only(&self, threshold: f64) -> ReinResult<u64> {
        if crate::hub::server::is_hub_for_write(&self.conn)? {
            return Ok(0);
        }
        let rows = self.conn.execute(
            "DELETE FROM memories WHERE layer = 'STM' AND strength < ?1
             AND importance NOT IN ('critical', 'high')",
            rusqlite::params![threshold],
        )?;
        Ok(rows as u64)
    }

    /// Prune weak STM memories only (without concept pruning).
    /// Used by ops::run_gc() to separate memory and concept pruning counts.
    /// When `preview` is true, only counts candidates without deleting or touching side indexes.
    ///
    /// On a hub it deletes nothing and counts nothing, and returns 0
    /// instead of refusing: `rein gc` has to keep working there (decay,
    /// vector backfill), and the memories of a hub are derived rows, which
    /// only the hub's replace path may remove. They are `LTM`, so this
    /// would not select them anyway; the early return makes that hold for
    /// any row a hub database might hold.
    pub(crate) fn prune_memories_only(&self, threshold: f64, preview: bool) -> ReinResult<u64> {
        if crate::hub::server::is_hub_for_write(&self.conn)? {
            return Ok(0);
        }
        if preview {
            let count: u64 = self.conn.query_row(
                "SELECT COUNT(*) FROM memories WHERE layer = 'STM' AND strength < ?1
                 AND importance NOT IN ('critical', 'high')",
                rusqlite::params![threshold],
                |row| row.get(0),
            )?;
            return Ok(count);
        }

        // Acquire a write lock upfront so the SELECT and DELETE operate on the same
        // candidate set.  Without this, another writer can insert or decay a memory
        // between the two statements, making side-index cleanup incorrect.
        self.conn.execute_batch("BEGIN IMMEDIATE")?;
        // Any failure up to and including the COMMIT rolls the transaction
        // back, so the connection is not left inside it.
        let result = (|| -> ReinResult<(Vec<String>, usize)> {
            let ids: Vec<String> = {
                let mut stmt = self.conn.prepare(
                    "SELECT id FROM memories WHERE layer = 'STM' AND strength < ?1
                     AND importance NOT IN ('critical', 'high')",
                )?;
                let result: Vec<String> = stmt
                    .query_map(rusqlite::params![threshold], |row| row.get(0))?
                    .filter_map(|r| r.ok())
                    .collect();
                result
            };

            // v1.2 audit F28 / codex remediation R1 P2: reference scrubbing runs
            // BEFORE the DELETE — clean_memory_refs splices supersede chains by
            // reading the victim's own superseded_by, which requires the row to
            // still exist (mirrors delete()'s clean-then-delete order).
            for id in &ids {
                clean_memory_refs(&self.conn, id)?;
            }

            let rows = self.conn.execute(
                "DELETE FROM memories WHERE layer = 'STM' AND strength < ?1
                 AND importance NOT IN ('critical', 'high')",
                rusqlite::params![threshold],
            )?;

            // sqlite-vec row deletion lives INSIDE the transaction. `vec_memories`
            // is a vec0 virtual table with NO FK cascade — the same invariant the
            // single-row `delete()` path enforces (sqlite.rs ~line 1048). Without
            // this, every pruned STM row leaves a ghost embedding that the vector
            // channel keeps returning forever, growing unboundedly with each prune
            // sweep. On any failure we abort the transaction so DB + side index
            // never diverge.
            for id in &ids {
                vec::delete_embedding(&self.conn, id)?;
            }

            // Remove pruned memory IDs from concept.source_memory_ids in a single pass.
            // We load all concepts once, filter to those with any pruned ID, and update them.
            // This avoids one LIKE full-table scan per pruned memory (O(n*m) → O(m)).
            if !ids.is_empty() {
                let pruned_set: std::collections::HashSet<&str> =
                    ids.iter().map(|s| s.as_str()).collect();
                let all_concepts: Vec<(String, String)> = self
                    .conn
                    .prepare(
                        "SELECT id, source_memory_ids FROM concepts WHERE source_memory_ids != '[]'",
                    )
                    .and_then(|mut stmt| {
                        stmt.query_map([], |row| {
                            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                        })
                        .map(|mapped| mapped.filter_map(|r| r.ok()).collect())
                    })
                    .unwrap_or_default();
                for (concept_id, raw_ids) in all_concepts {
                    if let Ok(mut mids) = serde_json::from_str::<Vec<String>>(&raw_ids) {
                        let before = mids.len();
                        mids.retain(|mid| !pruned_set.contains(mid.as_str()));
                        if mids.len() != before {
                            let updated = serde_json::to_string(&mids).unwrap_or_default();
                            self.conn.execute(
                                "UPDATE concepts SET source_memory_ids = ?1 WHERE id = ?2",
                                rusqlite::params![updated, concept_id],
                            )?;
                        }
                    }
                }

                // (v1.2 audit F28: full reference scrubbing — including chain
                // splicing — runs via clean_memory_refs BEFORE the DELETE above;
                // this batched concepts pass remains as the fast path and is
                // idempotent with it.)
            }

            self.conn.execute_batch("COMMIT")?;
            Ok((ids, rows))
        })();
        let (ids, rows) = match result {
            Ok(done) => done,
            Err(e) => {
                if !self.conn.is_autocommit() {
                    let _ = self.conn.execute_batch("ROLLBACK");
                }
                return Err(e);
            }
        };

        // Side-index cleanup runs outside the transaction (non-SQL, fire-and-forget)
        for id in &ids {
            self.remove_from_tantivy(id);
            self.remove_from_hnsw(id);
        }

        Ok(rows as u64)
    }

    /// Store a memory with deduplication logic.
    ///
    /// Checks for existing similar memories using FTS and Jaccard similarity.
    /// Uses `BEGIN IMMEDIATE` to acquire a write lock upfront, preventing concurrent
    /// requests from both seeing stale state and double-inserting.
    /// - If a similar memory exists within the time window, merges content into it.
    /// - If a similar memory exists but is older, supersedes it with the new memory.
    /// - Otherwise, creates a new memory.
    ///
    /// Records no contributor; server paths that know who is writing use
    /// [`Self::store_with_dedup_from`].
    pub fn store_with_dedup(
        &self,
        memory: Memory,
        similarity_threshold: f32,
        time_window_days: i64,
    ) -> ReinResult<String> {
        self.store_with_dedup_from(
            memory,
            similarity_threshold,
            time_window_days,
            &crate::store::provenance::Provenance::default(),
        )
    }

    /// [`Self::store_with_dedup`], recording `who` as a contributor of the
    /// memory the write resolved to: the new row, or the existing row it was
    /// merged into, ignored in favour of, or that superseded others. The
    /// record is written in the same transaction as the write itself.
    pub fn store_with_dedup_from(
        &self,
        memory: Memory,
        similarity_threshold: f32,
        time_window_days: i64,
        who: &crate::store::provenance::Provenance,
    ) -> ReinResult<String> {
        self.store_with_dedup_from_all(
            memory,
            similarity_threshold,
            time_window_days,
            std::slice::from_ref(who),
        )
    }

    /// [`Self::store_with_dedup_from`] for a write with several contributor
    /// entries (an ingest records its caller and the label the caller
    /// claimed). All of them are written in the transaction of the write; an
    /// empty slice records nobody.
    pub fn store_with_dedup_from_all(
        &self,
        mut memory: Memory,
        similarity_threshold: f32,
        time_window_days: i64,
        who: &[crate::store::provenance::Provenance],
    ) -> ReinResult<String> {
        // Asked before the pre-flight, which may send the text to a model.
        let _hub = self.guard_memory_write()?;
        // Normalize topic to prevent fragmentation (case, hyphen, underscore variants)
        memory.topic = crate::ops::normalize_topic_name(&memory.topic);

        // Pre-flight intelligent classification: run the LLM call BEFORE grabbing
        // the write lock to avoid holding BEGIN IMMEDIATE for 1-2s. If the pre-flight
        // candidate still matches the in-transaction dedup decision, we apply the
        // pre-computed verdict; otherwise we fall back to mechanical behavior.
        let preflight =
            self.preflight_intelligent_classify(&memory, similarity_threshold, time_window_days);

        self.conn.execute_batch("BEGIN IMMEDIATE")?;
        // Third tuple element is the `pending_grayzone_jobs` row id written inside
        // the transaction; the post-COMMIT enqueue deletes this row on success.
        // On crash, startup drains surviving rows back into the file queue.
        let mut pending_grayzone: Option<(String, String, f32)> = None;

        let decision = (|| -> ReinResult<String> {
            let memory = memory;
            let inferred_cluster = memory
                .cluster_id
                .or_else(|| self.infer_cluster_from_cache(&memory));
            let dedup_action = crate::extract::check_dedup(
                self,
                &memory.topic,
                &memory.summary,
                &memory.content,
                similarity_threshold,
                time_window_days,
                inferred_cluster,
            )?;

            // Re-resolve the hard policy inside the transaction so the static
            // config used for the destructive action cannot drift from the
            // outer preview.
            let dedup_action = {
                let loaded_config = crate::config::ReinConfig::load().unwrap_or_default();
                let effective = crate::ops::effective_hard_dedup_threshold_from_conn(
                    &self.conn,
                    &loaded_config,
                )
                .max(similarity_threshold);
                if dedup_threshold_changed(effective, similarity_threshold) {
                    crate::extract::check_dedup(
                        self,
                        &memory.topic,
                        &memory.summary,
                        &memory.content,
                        effective,
                        time_window_days,
                        inferred_cluster,
                    )?
                } else {
                    dedup_action
                }
            };

            // Gray-zone resolution. Apply pre-flight intelligent_merge verdict
            // when its candidate matches the in-transaction candidate; otherwise
            // fall back to the mechanical canonical-anchor → pending-queue chain.
            // Intelligent-merge direct path: when the pre-flight verdict applies,
            // handle Ignore/Update/Merge WITHOUT routing through store_with_dedup_resolved's
            // MergeInto (which mechanically appends unique lines). Ignore means "drop
            // incoming"; Update/Merge means "replace existing content with synthesis".
            // Only CreateNew falls through to the mechanical path.
            let mut im_verdict_for_provenance: Option<(
                String,
                f32,
                InsertionVerdict,
                Option<String>,
            )> = None;
            let mut evidence_snapshot: Option<Memory> = None;
            let mut intelligent_result: Option<String> = None;

            let resolved_action = match dedup_action {
                DedupAction::GrayZone(candidate_id, sim) => {
                    // Race guards: candidate id + content hash match.
                    let applied = preflight.as_ref().and_then(|(pf_id, pf_hash, v)| {
                        if pf_id != &candidate_id {
                            crate::extract::intelligent_merge::note_stale_race();
                            return None;
                        }
                        let current = self.get(&candidate_id).ok()?;
                        if content_hash(&current.content) != *pf_hash {
                            crate::extract::intelligent_merge::note_stale_race();
                            tracing::debug!(
                                candidate_id,
                                "intelligent_merge: stale verdict — content changed since pre-flight"
                            );
                            return None;
                        }
                        Some(v.clone())
                    });

                    if let Some(v) = applied {
                        let existing = self.get(&candidate_id).ok();
                        match v.verdict {
                            InsertionVerdict::Ignore => {
                                // Drop incoming. Bump access_count on existing so the signal
                                // that someone tried to re-state the same fact isn't lost.
                                let _ = self.conn.execute(
                                    "UPDATE memories SET access_count = access_count + 1,
                                     last_accessed = ?1 WHERE id = ?2",
                                    rusqlite::params![
                                        chrono::Utc::now().to_rfc3339(),
                                        &candidate_id
                                    ],
                                );
                                im_verdict_for_provenance = Some((
                                    candidate_id.clone(),
                                    sim,
                                    v.verdict,
                                    v.reasoning.clone(),
                                ));
                                intelligent_result = Some(candidate_id);
                                DedupAction::CreateNew // placeholder; short-circuited below
                            }
                            InsertionVerdict::Update | InsertionVerdict::Merge => {
                                if let Some(synth) = v.synthesized.clone() {
                                    // Go through the full update() path so Tantivy/HNSW
                                    // side indexes, status=Updated, and updated_at are all
                                    // refreshed — otherwise list views and recall ranking
                                    // keep reflecting stale metadata after synthesis.
                                    // summary stays unchanged unless the incoming summary
                                    // is materially different; keeping summary steady avoids
                                    // thrashing summary-based UI labels.
                                    if let Some(existing_mem) = existing.clone() {
                                        let mut updated = existing_mem.clone();
                                        updated.content = synth;
                                        // If incoming has a different/richer summary, adopt it.
                                        if !memory.summary.is_empty()
                                            && memory.summary != existing_mem.summary
                                        {
                                            updated.summary = memory.summary.clone();
                                        }
                                        // Merge keywords (dedup + cap).
                                        for kw in &memory.keywords {
                                            if !updated.keywords.contains(kw)
                                                && updated.keywords.len() < 16
                                            {
                                                updated.keywords.push(kw.clone());
                                            }
                                        }
                                        // v1.2 audit F15: propagate the update
                                        // failure — `let _ =` silently dropped
                                        // the incoming content (the synthesis
                                        // was never applied, the new memory
                                        // never stored anywhere) while the
                                        // caller saw Ok(candidate_id) and a
                                        // dedup_decisions 'update' row
                                        // committed FALSE provenance. `?`
                                        // rolls back the whole decision, like
                                        // the mechanical MergeInto path.
                                        self.update(&updated)?;
                                    } else {
                                        // Existing memory vanished between snapshot and write;
                                        // fall through to mechanical merge to stay safe.
                                        tracing::warn!(
                                            candidate_id,
                                            "intelligent_merge: existing vanished pre-update, falling back"
                                        );
                                        return self.store_with_dedup_resolved(
                                            memory,
                                            DedupAction::MergeInto(candidate_id.clone()),
                                        );
                                    }
                                    evidence_snapshot = existing;
                                    im_verdict_for_provenance = Some((
                                        candidate_id.clone(),
                                        sim,
                                        v.verdict,
                                        v.reasoning.clone(),
                                    ));
                                    intelligent_result = Some(candidate_id);
                                    DedupAction::CreateNew // placeholder; short-circuited below
                                } else {
                                    // LLM returned no synthesis — fall back to mechanical merge.
                                    tracing::warn!(
                                        candidate_id,
                                        verdict = ?v.verdict,
                                        "intelligent_merge: verdict lacks synthesized content, falling back"
                                    );
                                    DedupAction::MergeInto(candidate_id)
                                }
                            }
                            InsertionVerdict::CreateNew => {
                                im_verdict_for_provenance = Some((
                                    candidate_id.clone(),
                                    sim,
                                    v.verdict,
                                    v.reasoning.clone(),
                                ));
                                DedupAction::CreateNew
                            }
                        }
                    } else if let Some(canonical_id) =
                        self.grayzone_canonical_anchor(&candidate_id)?
                    {
                        tracing::debug!(
                            "gray-zone dedup: reusing canonical {canonical_id} for candidate {candidate_id} (sim={sim:.2})"
                        );
                        DedupAction::MergeInto(canonical_id)
                    } else {
                        if self.get(&candidate_id).is_ok() {
                            // Persist inside the transaction so a crash between
                            // COMMIT and the file-queue enqueue cannot lose this
                            // pair silently. The post-COMMIT path deletes the row
                            // on successful enqueue; startup drains any survivors.
                            let job_id = ulid::Ulid::new().to_string();
                            self.conn.execute(
                                "INSERT INTO pending_grayzone_jobs
                                 (id, candidate_id, result_id, sim, created_at)
                                 VALUES (?1, ?2, ?3, ?4, ?5)",
                                rusqlite::params![
                                    &job_id,
                                    &candidate_id,
                                    &memory.id,
                                    sim as f64,
                                    chrono::Utc::now().to_rfc3339(),
                                ],
                            )?;
                            pending_grayzone = Some((job_id, candidate_id, sim));
                        }
                        DedupAction::CreateNew
                    }
                }
                other => other,
            };

            // If the intelligent-merge direct path applied, use its result id;
            // otherwise defer to the mechanical store_with_dedup_resolved.
            let result_id = if let Some(id) = intelligent_result {
                id
            } else {
                self.store_with_dedup_resolved(memory, resolved_action)?
            };

            // (#3) Preserve the pre-merge existing memory as evidence so Update/Merge
            // doesn't discard the prior version — it can be surfaced on demand.
            if let Some(existing) = evidence_snapshot {
                let canonical_id = self
                    .canonical_id_for(&result_id)
                    .unwrap_or(result_id.clone());
                let _ = self.conn.execute(
                    "INSERT OR IGNORE INTO memory_evidence
                     (id, canonical_id, memory_id, source_topic, summary, content,
                      keywords, source, created_at, imported_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                    rusqlite::params![
                        ulid::Ulid::new().to_string(),
                        canonical_id,
                        existing.id,
                        existing.topic,
                        existing.summary,
                        existing.content,
                        serde_json::to_string(&existing.keywords).unwrap_or_else(|_| "[]".into()),
                        match existing.source {
                            crate::types::Source::Manual => "manual",
                            crate::types::Source::Hook => "hook",
                            crate::types::Source::Migration => "migration",
                            crate::types::Source::Supermemory => "supermemory",
                            crate::types::Source::Proxy => "proxy",
                        },
                        existing.created_at.to_rfc3339(),
                        chrono::Utc::now().to_rfc3339(),
                    ],
                );
            }

            // (#2) Provenance: record the LLM verdict in dedup_decisions so future
            // introspection can explain why this canonical exists in its current form.
            if let Some((cand_id, sim, verdict, reasoning)) = im_verdict_for_provenance {
                let (relation, merged_summary, conflict) = match verdict {
                    InsertionVerdict::Ignore => ("duplicate", None, false),
                    InsertionVerdict::Update => {
                        ("update", memory_content_snapshot(self, &result_id), false)
                    }
                    InsertionVerdict::Merge => {
                        ("update", memory_content_snapshot(self, &result_id), false)
                    }
                    InsertionVerdict::CreateNew => ("distinct", None, false),
                };
                let _ = self.conn.execute(
                    "INSERT INTO dedup_decisions
                     (id, winner_id, loser_id, canonical_id, lexical_score, embedding_score,
                      relation, confidence, reason, operator, reversible,
                      merged_summary, novel_facts, conflict_detected, payload, created_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 'llm_verdict', 0,
                             ?10, '[]', ?11, NULL, ?12)",
                    rusqlite::params![
                        ulid::Ulid::new().to_string(),
                        &result_id,
                        &cand_id,
                        self.canonical_id_for(&result_id)
                            .unwrap_or_else(|_| result_id.clone()),
                        Option::<f64>::None,
                        sim as f64,
                        relation,
                        0.8f64,
                        reasoning.as_deref().unwrap_or(""),
                        merged_summary,
                        conflict as i64,
                        chrono::Utc::now().to_rfc3339(),
                    ],
                );
            }

            Ok(result_id)
        })();

        // Whatever the write resolved to — including the early returns
        // above — every contributor is recorded on that memory and, if that
        // memory is itself superseded, on its live tip, still inside the
        // transaction. A failure here rolls the write back with it.
        let decision = decision.and_then(|result_id| {
            for entry in who {
                self.record_provenance_with_tip(&result_id, entry)?;
            }
            Ok(result_id)
        });

        match decision {
            Ok(result) => {
                // v0.27 R12 P2 fix: a COMMIT failure (disk-full, etc.)
                // returns early via `?` and would leave queued loser ids
                // in `pending_index_scrub` — the rollback arm wouldn't
                // run, so a later successful commit on this same store
                // could drain stale ids and remove Tantivy/HNSW entries
                // for rows whose DB changes were never durable. Match
                // explicitly so we can clear the queue on commit failure.
                if let Err(e) = self.conn.execute_batch("COMMIT") {
                    // A failed COMMIT can leave the transaction open.
                    if !self.conn.is_autocommit() {
                        let _ = self.conn.execute_batch("ROLLBACK");
                    }
                    self.pending_index_scrub.borrow_mut().clear();
                    return Err(e.into());
                }
                // v0.27 R9 P2 fix: drain the deferred index-scrub queue
                // ONLY after the outer tx commit succeeds. apply_n_merge
                // populates this queue from inside the savepoint; the
                // non-transactional Tantivy/HNSW removal is bounded to
                // durable DB state.
                {
                    let drained: Vec<String> =
                        std::mem::take(&mut *self.pending_index_scrub.borrow_mut());
                    for id in &drained {
                        self.remove_from_tantivy(id);
                        self.remove_from_hnsw(id);
                    }
                }
                if let Some((pending_row_id, candidate_id, sim)) = pending_grayzone {
                    let config = crate::config::ReinConfig::load().unwrap_or_default();
                    match crate::extract::hooks::queue::queue_dedup_job(
                        &config,
                        candidate_id.clone(),
                        result.clone(),
                        Some(sim),
                        "store_gray_zone",
                    ) {
                        Ok(job_id) => {
                            crate::extract::hooks::queue::spawn_dedup_worker(&config);
                            // File queue took ownership — drop the durable row.
                            let _ = self.conn.execute(
                                "DELETE FROM pending_grayzone_jobs WHERE id = ?1",
                                rusqlite::params![&pending_row_id],
                            );
                            tracing::debug!(
                                "queued dedup job {job_id} for gray-zone pair {} <-> {} (sim={sim:.2})",
                                candidate_id,
                                result
                            );
                        }
                        Err(error) => {
                            // Leave the durable row in place; startup drain will
                            // retry. This is the whole point of the SQLite backing.
                            tracing::warn!(
                                "failed to queue gray-zone dedup job for {} <-> {}: {} (will retry on next drain)",
                                candidate_id,
                                result,
                                error
                            );
                        }
                    }
                }
                Ok(result)
            }
            Err(e) => {
                let _ = self.conn.execute_batch("ROLLBACK");
                // v0.27 R9 P2 fix: drop the deferred scrub queue on
                // rollback — the loser deprecations have been reverted in
                // the DB, so we must NOT remove them from Tantivy/HNSW.
                self.pending_index_scrub.borrow_mut().clear();
                Err(e)
            }
        }
    }

    /// Pre-flight intelligent-merge classification.
    ///
    /// Runs a read-only dedup check outside the write transaction. If the
    /// result is GrayZone AND intelligent_merge is enabled AND an LLM is
    /// reachable, classifies the pair and returns `(candidate_id, verdict)`.
    ///
    /// Keeping this call OUTSIDE `BEGIN IMMEDIATE` prevents the LLM latency
    /// (1-2s) from holding the write lock. The in-transaction path re-checks
    /// dedup and only applies the pre-flight verdict when the candidate id
    /// matches — otherwise it falls back to the mechanical route.
    ///
    /// Returns None when:
    /// - feature disabled
    /// - no gray-zone candidate detected in read-only check
    /// - LLM unreachable, failed, or parse error
    fn preflight_intelligent_classify(
        &self,
        memory: &Memory,
        similarity_threshold: f32,
        time_window_days: i64,
    ) -> Option<(String, u64, VerdictResult)> {
        let config = crate::config::ReinConfig::load().unwrap_or_default();
        if !config.intelligent_merge.enabled {
            return None;
        }

        // Read-only dedup preview using the SAME effective threshold the
        // in-transaction recheck will use — otherwise preflight may classify
        // pairs that later get ruled out (wasted LLM call), or skip pairs
        // that the recheck will reclassify as GrayZone (never gets verdict).
        let inferred_cluster = memory
            .cluster_id
            .or_else(|| self.infer_cluster_from_cache(memory));
        // Keep preflight on the same hard policy as the in-transaction recheck;
        // unlabeled shadow suggestions are not action-authorizing inputs.
        let effective_threshold =
            crate::ops::effective_hard_dedup_threshold_from_conn(&self.conn, &config)
                .max(similarity_threshold);

        let preview = crate::extract::check_dedup(
            self,
            &memory.topic,
            &memory.summary,
            &memory.content,
            effective_threshold,
            time_window_days,
            inferred_cluster,
        )
        .ok()?;

        let DedupAction::GrayZone(candidate_id, _sim) = preview else {
            return None;
        };

        let existing = self.get(&candidate_id).ok()?;
        let existing_hash = content_hash(&existing.content);
        let existing_snippet = crate::extract::intelligent_merge::MemorySnippet::from(&existing);
        let incoming_snippet = crate::extract::intelligent_merge::MemorySnippet {
            topic: memory.topic.clone(),
            summary: memory.summary.clone(),
            content: memory.content.clone(),
        };

        let verdict = crate::extract::intelligent_merge::classify_insertion(
            &config,
            &existing_snippet,
            &incoming_snippet,
        )?;

        // Length only: the model's reasoning quotes memory text (2026-10
        // audit U10 follow-up); the full verdict is kept in the provenance
        // record, not the log.
        tracing::info!(
            candidate_id,
            verdict = ?verdict.verdict,
            reasoning_chars = verdict
                .reasoning
                .as_deref()
                .map_or(0, |reasoning| reasoning.chars().count()),
            "intelligent_merge preflight verdict"
        );
        Some((candidate_id, existing_hash, verdict))
    }

    fn grayzone_canonical_anchor(&self, candidate_id: &str) -> ReinResult<Option<String>> {
        let canonical_id = self.canonical_id_for(candidate_id)?;
        let Some(canonical) = self.get(&canonical_id).ok() else {
            return Ok(None);
        };

        if canonical.superseded_by.is_some()
            || !matches!(
                canonical.status,
                MemoryStatus::Active | MemoryStatus::Updated
            )
        {
            return Ok(None);
        }

        let has_evidence = self
            .conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM memory_evidence WHERE canonical_id = ?1)",
                rusqlite::params![&canonical_id],
                |row| row.get::<_, i64>(0),
            )
            .unwrap_or(0)
            > 0;

        if has_evidence || canonical_id != candidate_id {
            Ok(Some(canonical_id))
        } else {
            Ok(None)
        }
    }

    /// Execute a pre-resolved dedup action within a BEGIN IMMEDIATE transaction.
    fn store_with_dedup_resolved(&self, memory: Memory, action: DedupAction) -> ReinResult<String> {
        match action {
            DedupAction::CreateNew => {
                let id = self.store(memory)?;
                // Mark for deferred embedding-based dedup in GC slow channel
                let _ = self.conn.execute(
                    "UPDATE memories SET needs_vec_dedup = 1 WHERE id = ?1",
                    rusqlite::params![&id],
                );
                Ok(id)
            }
            DedupAction::MergeInto(existing_id) => {
                // Provenance-preserving merge: extract unique lines from new content
                // and append with temporal marker, rather than blind concatenation
                if let Ok(mut existing) = self.get(&existing_id) {
                    let unique =
                        crate::ops::extract_unique_lines(&memory.content, &existing.content);
                    let canonical_id = self.canonical_id_for(&existing_id)?;
                    if !unique.is_empty() {
                        existing.content.push_str(&format!(
                            "\n\n[merged on {}]\n{}",
                            chrono::Utc::now().format("%Y-%m-%d"),
                            unique
                        ));
                    }
                    // Cap content length to prevent unbounded growth from repeated merges.
                    //
                    // Keep the **tail** (newest additions + most recent
                    // `[merged on ...]` marker). Before v0.21.0 this kept the
                    // head, which meant once a canonical reached the cap every
                    // subsequent merge bumped `merge_count` without the new
                    // facts actually landing in `content` — the exact "silent
                    // data loss" Codex 2026-04-12 flagged. Keep-tail reverses
                    // that: the summary (re-derived from `content` below) now
                    // reflects the most recent evidence, and older material
                    // remains available via the `memory_evidence` archive.
                    //
                    // v0.22 will replace this with an LLM-driven resummarize
                    // pass that avoids dropping either end; see project
                    // backlog. Emit a warn so operators can correlate the
                    // event with merge-count drift during the interim.
                    //
                    // `MERGE_CONTENT_CAP` is module-level pub so the
                    // resummerize path (contract + target_bytes + length
                    // gate) can derive from the single source of truth.
                    if existing.content.len() > MERGE_CONTENT_CAP {
                        let original_len = existing.content.len();
                        let skip = original_len - MERGE_CONTENT_CAP;
                        // Walk to the next char boundary at or after `skip`
                        // so we always drop *more* rather than bisecting a
                        // codepoint.
                        let mut split_at = skip;
                        while split_at < original_len
                            && !existing.content.is_char_boundary(split_at)
                        {
                            split_at += 1;
                        }
                        existing.content = existing.content.split_off(split_at);
                        tracing::warn!(
                            canonical_id = %canonical_id,
                            dropped_bytes = split_at,
                            "merge content exceeded cap; oldest bytes dropped (resummerize pending)"
                        );
                        // v0.23: flag canonical for slow-channel resummerize.
                        // The keep-tail above guarantees forward progress; the
                        // resummerize op replaces the truncated content with
                        // LLM-compressed text on a later GC sweep, gated by the
                        // Lossless Compression Contract. On contract failure
                        // the canonical is left untouched and keep-tail remains
                        // the effective state, so this flag is idempotent and
                        // safe to retry.
                        let _ = self.conn.execute(
                            "UPDATE memories SET needs_resummerize = 1 WHERE id = ?1",
                            rusqlite::params![&canonical_id],
                        );
                    }
                    existing.summary = existing
                        .content
                        .chars()
                        .take(crate::types::SUMMARY_MAX_CHARS)
                        .collect();
                    // Merge keywords (deduplicated)
                    for kw in &memory.keywords {
                        if !existing.keywords.contains(kw) {
                            existing.keywords.push(kw.clone());
                        }
                    }
                    // Upgrade importance if new memory is more important
                    if memory.importance > existing.importance {
                        existing.importance = memory.importance;
                        existing.layer = existing.importance.auto_layer();
                        existing.decay_lambda = 0.06 * existing.importance.decay_factor();
                    }
                    existing.strength = (existing.strength + 0.2).min(1.0);
                    existing.updated_at = chrono::Utc::now();
                    self.update(&existing)?;
                    // v1.2 audit F16: re-flag the WINNER for the deferred
                    // re-embed sweep. update() above ran with embedding=None
                    // and an enriched text that can never hit the exact-key
                    // EmbedCache, so it deleted the vec row and evicted the
                    // canonical from HNSW; without this flag nothing ever
                    // re-embeds it (run_vec_dedup scans needs_vec_dedup=1
                    // only, and stdio deployments never run warmup) — the
                    // highest-evidence memory silently vanished from the
                    // vector channel. Mirrors the CreateNew/Supersede flags.
                    let _ = self.conn.execute(
                        "UPDATE memories SET needs_vec_dedup = 1 WHERE id = ?1",
                        rusqlite::params![&existing_id],
                    );
                    let _ = self.snapshot_memory_as_evidence(&canonical_id, &memory);
                    let _ = self.record_dedup_decision(DedupDecision {
                        id: String::new(),
                        winner_id: Some(existing_id.clone()),
                        loser_id: Some(memory.id.clone()),
                        canonical_id: Some(canonical_id.clone()),
                        lexical_score: None,
                        embedding_score: None,
                        relation: DedupRelation::Duplicate,
                        confidence: 0.9,
                        reason: "store_merge".to_string(),
                        operator: "auto".to_string(),
                        reversible: true,
                        merged_summary: Some(existing.summary.clone()),
                        novel_facts: unique
                            .lines()
                            .map(|line| line.trim().to_string())
                            .filter(|line| !line.is_empty())
                            .collect(),
                        conflict_detected: false,
                        payload: None,
                        created_at: Utc::now(),
                    });
                    Ok(existing_id)
                } else {
                    self.store(memory)
                }
            }
            DedupAction::Supersede(old_id) => {
                let new_id = self.store(memory)?;
                // Mark old memory as superseded
                self.mark_superseded(&old_id, &new_id)?;
                let _ = self.record_dedup_decision(DedupDecision {
                    id: String::new(),
                    winner_id: Some(new_id.clone()),
                    loser_id: Some(old_id.clone()),
                    canonical_id: Some(new_id.clone()),
                    lexical_score: None,
                    embedding_score: None,
                    relation: DedupRelation::Update,
                    confidence: 0.9,
                    reason: "store_supersede".to_string(),
                    operator: "auto".to_string(),
                    reversible: true,
                    merged_summary: None,
                    novel_facts: vec![],
                    conflict_detected: false,
                    payload: None,
                    created_at: Utc::now(),
                });
                // Mark new memory for deferred embedding-based dedup
                let _ = self.conn.execute(
                    "UPDATE memories SET needs_vec_dedup = 1 WHERE id = ?1",
                    rusqlite::params![&new_id],
                );
                Ok(new_id)
            }
            DedupAction::GrayZone(_, _) => {
                // GrayZone is always resolved before calling this function
                // (see store_with_dedup which pre-resolves via LLM outside the transaction).
                // Treat as CreateNew as a safe fallback.
                tracing::warn!("unexpected GrayZone in store_with_dedup_resolved, creating new");
                self.store(memory)
            }
            // v0.27 Track 2 #6: N-merge — fold the new memory into the
            // canonical winner via the existing MergeInto path, then mark
            // every additional loser as superseded by the winner inside an
            // atomic apply_evolution-style savepoint. Each loser gets an
            // evidence row written before mark_superseded so provenance is
            // preserved (INV-1/INV-3 of the Lossless Compression Contract).
            //
            // Atomicity: the MergeInto winner-merge writes via
            // `update()` against `self.conn`, which is enrolled in the
            // outer `store_with_dedup` `BEGIN IMMEDIATE` transaction.
            // Propagating an apply_n_merge error with `?` therefore
            // rolls BACK the winner's MergeInto via the outer txn —
            // a partial N-merge can never be observed in committed state.
            DedupAction::MergeIntoMany(winner_id, losers) => {
                // v0.27 R7 P2 fix: do all fallible DB work BEFORE the
                // recursive MergeInto, which fires non-transactional
                // Tantivy/HNSW updates via `update()`. Earlier ordering
                // ran MergeInto first; if `apply_n_merge` then errored,
                // the outer BEGIN IMMEDIATE rolled back the DB but the
                // winner's side-index updates had already landed,
                // leaking uncommitted content into recall.
                if !losers.is_empty() {
                    self.apply_n_merge(&winner_id, &losers).map_err(|e| {
                        tracing::warn!(
                            winner = %winner_id,
                            error = %e,
                            "v0.27 #6: N-merge loser-fold failed; rolling back the entire decision via outer BEGIN IMMEDIATE"
                        );
                        e
                    })?;
                }
                self.store_with_dedup_resolved(memory, DedupAction::MergeInto(winner_id.clone()))
            }
            // v0.27 Track 2 #8: temporal supersede — preserve the old
            // memory as a historical version. Currently degrades to
            // standard Supersede semantics; the full version-chain ledger
            // is deferred to v0.28+ schema work (no DDL in v0.27).
            DedupAction::TemporalSupersede(old_id, version) => {
                tracing::info!(
                    old = %old_id,
                    version = version,
                    "v0.27 #8: TemporalSupersede degrading to Supersede (memory_revisions schema pending v0.28+)"
                );
                self.store_with_dedup_resolved(memory, DedupAction::Supersede(old_id))
            }
        }
    }

    /// Path for the Tantivy FTS index directory (scoped to DB file).
    /// e.g., `~/.rein/memories.db` → `~/.rein/memories.tantivy`
    fn tantivy_path(&self) -> PathBuf {
        self.db_path.with_extension("tantivy")
    }

    /// Path for the HNSW index directory.
    fn hnsw_path(&self) -> PathBuf {
        self.db_path.with_extension("")
    }

    /// Get or lazily initialize cached Tantivy instance (avoids 15MB IndexWriter alloc per op).
    fn with_tantivy<F>(&self, f: F)
    where
        F: FnOnce(&super::tantivy_fts::TantivyFts),
    {
        if self.db_path.to_str() == Some(":memory:") {
            return;
        }
        let mut cache = self.tantivy_cache.borrow_mut();
        if cache.is_none() {
            match super::tantivy_fts::TantivyFts::open(&self.tantivy_path()) {
                Ok(tantivy) => *cache = Some(tantivy),
                Err(error) => {
                    // The error can name the index directory.
                    tracing::debug!(error = %error, "tantivy open failed");
                    tracing::warn!("tantivy open failed; index marked dirty");
                    self.mark_tantivy_dirty();
                }
            }
        }
        if let Some(ref tantivy) = *cache {
            f(tantivy);
        }
    }

    pub(super) fn mark_tantivy_dirty(&self) {
        if self.db_path.to_str() == Some(":memory:") {
            return;
        }
        let dirty_path = crate::search::warmup::tantivy_dirty_path(&self.db_path);
        if let Some(parent) = dirty_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(dirty_path, b"dirty");
    }

    /// Backfill `session_artifacts.episode_id` for rows orphaned by a crash
    /// between `create_episode` and `link_session_artifact_episode` in the
    /// stop-hook pipeline. Matches on `session_id == episode.source_session_id`
    /// so the relationship can be reconstructed idempotently — safe to call on
    /// every startup even when there are no orphans.
    pub fn repair_orphan_artifact_episode_links(&self) -> ReinResult<usize> {
        let affected = self.conn.execute(
            "UPDATE session_artifacts
                SET episode_id = (
                    SELECT e.id FROM episodes AS e
                     WHERE e.source_session_id = session_artifacts.session_id
                     ORDER BY e.created_at DESC
                     LIMIT 1
                )
              WHERE session_artifacts.episode_id IS NULL
                AND session_artifacts.session_id IS NOT NULL
                AND EXISTS (
                    SELECT 1 FROM episodes AS e
                     WHERE e.source_session_id = session_artifacts.session_id
                )",
            [],
        )?;
        Ok(affected)
    }

    /// Drain the durable `pending_grayzone_jobs` table back into the file queue.
    ///
    /// Covers the crash-after-COMMIT / enqueue-failure window in
    /// `store_with_dedup_resolved`. Safe to call on every startup; if nothing
    /// is pending, it's an O(1) query. On successful enqueue each row is
    /// deleted; on persistent queue failure the row is left for the next call.
    pub fn drain_pending_grayzone_jobs(
        &self,
        config: &crate::config::ReinConfig,
    ) -> ReinResult<usize> {
        // A hub merges nothing: its rows stay, and nothing is queued.
        if crate::hub::server::is_hub(&self.conn)? {
            return Ok(0);
        }
        let mut stmt = self.conn.prepare(
            "SELECT id, candidate_id, result_id, sim FROM pending_grayzone_jobs
             ORDER BY created_at",
        )?;
        let rows: Vec<(String, String, String, Option<f64>)> = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, Option<f64>>(3)?,
                ))
            })?
            .filter_map(|r| r.ok())
            .collect();
        drop(stmt);

        let mut drained = 0usize;
        for (row_id, candidate_id, result_id, sim) in rows {
            match crate::extract::hooks::queue::queue_dedup_job(
                config,
                candidate_id.clone(),
                result_id.clone(),
                sim.map(|v| v as f32),
                "startup_drain",
            ) {
                Ok(_) => {
                    let _ = self.conn.execute(
                        "DELETE FROM pending_grayzone_jobs WHERE id = ?1",
                        rusqlite::params![&row_id],
                    );
                    drained += 1;
                }
                Err(error) => {
                    tracing::warn!(
                        "failed to drain pending grayzone job {row_id} for {} <-> {}: {error}",
                        candidate_id,
                        result_id
                    );
                }
            }
        }
        if drained > 0 {
            crate::extract::hooks::queue::spawn_dedup_worker(config);
        }
        Ok(drained)
    }

    /// Fire-and-forget: update Tantivy index after a write.
    pub(crate) fn update_tantivy(
        &self,
        id: &str,
        topic: &str,
        summary: &str,
        content: &str,
        keywords: &str,
    ) {
        // v0.30.3 codex R19 P2 + R23 P2: if a background rebuild is
        // Running (its SQLite scan happened but the staging-→-prod
        // swap hasn't completed), our prod write here is about to be
        // silently overwritten. Mark dirty AND skip the immediate
        // write — `with_tantivy`'s `TantivyFts::open` would recreate
        // `<db>.tantivy/` during the swap window if prod was
        // already renamed to `.old`, breaking the rebuild's
        // `rename(staging → prod)` with EEXIST. The follow-up
        // rebuild (triggered by our dirty marker) will capture this
        // mutation.
        if matches!(
            crate::search::warmup::tantivy_rebuild_state(&self.db_path),
            crate::search::warmup::TantivyRebuildState::Running
        ) {
            self.mark_tantivy_dirty();
            return;
        }
        self.with_tantivy(|t| {
            if let Err(error) = t.insert(id, topic, summary, content, keywords) {
                tracing::warn!("tantivy insert failed for {id}: {error}");
                self.mark_tantivy_dirty();
            }
        });
    }

    /// Acquire an exclusive file lock on the HNSW index, open it, run `f`, then save.
    /// Prevents concurrent HNSW writes from overwriting each other.
    fn with_hnsw_lock<F, R>(&self, dims: usize, f: F) -> Option<R>
    where
        F: FnOnce(&mut crate::store::hnsw::HnswIndex) -> R,
    {
        match self.with_hnsw_lock_waiting(dims, true, f) {
            HnswLocked::Done(result) => Some(result),
            HnswLocked::Busy | HnswLocked::Unavailable => None,
        }
    }

    /// [`Self::with_hnsw_lock`] for a caller that says whether to wait for
    /// a lock another holder has (another process that writes the index:
    /// a rebuild holds it for as long as it takes). Without `wait` the
    /// lock is asked for once and [`HnswLocked::Busy`] says it was taken;
    /// nothing is marked dirty for that.
    fn with_hnsw_lock_waiting<F, R>(&self, dims: usize, wait: bool, f: F) -> HnswLocked<R>
    where
        F: FnOnce(&mut crate::store::hnsw::HnswIndex) -> R,
    {
        let hnsw_path = self.hnsw_path();
        if self.db_path.to_str() == Some(":memory:") {
            return HnswLocked::Unavailable;
        }

        let lock_path = hnsw_path.with_extension("usearch.lock");
        let Ok(lock_file) = std::fs::File::create(&lock_path) else {
            return HnswLocked::Unavailable;
        };
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let how = if wait {
                libc::LOCK_EX
            } else {
                libc::LOCK_EX | libc::LOCK_NB
            };
            let rc = unsafe { libc::flock(lock_file.as_raw_fd(), how) };
            if rc != 0 {
                let error = std::io::Error::last_os_error();
                if !wait && error.kind() == std::io::ErrorKind::WouldBlock {
                    return HnswLocked::Busy;
                }
                tracing::debug!(error = %error, "HNSW flock(LOCK_EX) failed");
                tracing::warn!(kind = ?error.kind(), "HNSW flock(LOCK_EX) failed");
                return HnswLocked::Unavailable;
            }
        }

        let mut index = match crate::store::hnsw::HnswIndex::open_locked(&hnsw_path, dims) {
            Ok(index) => index,
            Err(e) => {
                // The error can name the index file.
                tracing::debug!(error = %e, "HNSW index open failed");
                tracing::warn!("HNSW index open failed; index marked dirty");
                crate::store::hnsw::HnswIndex::mark_dirty(&hnsw_path);
                return HnswLocked::Unavailable;
            }
        };
        let result = f(&mut index);
        let saved = match index.save() {
            Ok(()) => true,
            Err(e) => {
                tracing::debug!(error = %e, "HNSW index save failed");
                tracing::warn!("HNSW index save failed; index marked dirty");
                crate::store::hnsw::HnswIndex::mark_dirty(&hnsw_path);
                false
            }
        };

        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let _ = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_UN) };
        }
        drop(lock_file);

        if saved {
            HnswLocked::Done(result)
        } else {
            HnswLocked::Unavailable
        }
    }

    /// Fire-and-forget: update HNSW index after a write (if embedding available).
    ///
    /// If the lock can't be acquired (contention, flock failure) the index is
    /// marked dirty so the next rebuild will pick up the missed write, rather
    /// than silently serving a stale index.
    pub(crate) fn update_hnsw_for_vec_dedup(&self, id: &str, embedding: &[f32]) {
        self.update_hnsw(id, Some(embedding));
    }

    /// Fire-and-forget: update HNSW index after a write (if embedding available).
    ///
    /// If the lock can't be acquired (contention, flock failure) the index is
    /// marked dirty so the next rebuild will pick up the missed write, rather
    /// than silently serving a stale index.
    /// Checked vector write for the store/update paths. A provenance refusal
    /// (table stamped for another model, or rows of unknown provenance)
    /// degrades to "memory without a vector": any stale row for the id is
    /// removed, the memory is flagged `needs_vec_dedup = 1` so the vec_dedup
    /// pass retries once the operator has attested or re-embedded the table,
    /// and the caller keeps HNSW untouched. Every other error propagates so
    /// the surrounding savepoint rolls the memory write back with it.
    fn write_vector_or_flag(&self, id: &str, embedding: &[f32]) -> ReinResult<bool> {
        match vec::insert_embedding_checked(&self.conn, id, embedding, &self.vector_provenance()) {
            Ok(()) => Ok(true),
            Err(ReinError::VectorProvenance(reason)) => {
                vec::note_refused_vector_write(id, &reason);
                vec::delete_embedding(&self.conn, id)?;
                self.conn.execute(
                    "UPDATE memories SET needs_vec_dedup = 1 WHERE id = ?1",
                    rusqlite::params![id],
                )?;
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }

    fn update_hnsw(&self, id: &str, embedding: Option<&[f32]>) {
        if let Some(emb) = embedding {
            match self.with_hnsw_lock(emb.len(), |index| index.insert(id, emb)) {
                Some(Ok(())) => {}
                Some(Err(error)) => {
                    tracing::warn!("HNSW insert failed for {id}: {error}");
                    crate::store::hnsw::HnswIndex::mark_dirty(&self.hnsw_path());
                }
                None => {
                    // Could not acquire lock / :memory: / open failed.
                    // :memory: path legitimately has no side-index; skip silently.
                    if self.db_path.to_str() != Some(":memory:") {
                        tracing::warn!(
                            "HNSW insert skipped for {id} (lock unavailable); marking dirty"
                        );
                        crate::store::hnsw::HnswIndex::mark_dirty(&self.hnsw_path());
                    }
                }
            }
        }
    }

    /// After a canonical rewrite that bypassed `update()` (e.g. resummerize,
    /// which must avoid the trigger-driven `support_count` / `merge_count`
    /// inflation per Codex M8), refresh the external side indexes so they
    /// don't keep serving pre-rewrite semantics.
    ///
    /// Tantivy gets a full reindex of `(topic, summary, content, keywords)`
    /// for the updated row. SQLite's `memories_fts` virtual table is handled
    /// by the `memories_au` trigger automatically, so we don't need to touch
    /// it here — only Tantivy, which has no SQL-trigger equivalent.
    ///
    /// HNSW's stored embedding was generated from the pre-rewrite
    /// content; leaving it in place means approximate vector recall
    /// would surface this canonical with wrong semantics. The primary
    /// sqlite-vec row must already have been invalidated inside the
    /// caller's transaction; this helper only removes the external HNSW
    /// side index entry. An operator-visible dirty flag fires on lock
    /// failures per the existing `remove_from_hnsw` contract.
    ///
    /// Codex round-3 HIGH.
    pub(crate) fn refresh_indexes_after_canonical_rewrite(
        &self,
        id: &str,
        topic: &str,
        summary: &str,
        content: &str,
        keywords: &[String],
    ) {
        let keywords_json = serde_json::to_string(keywords).unwrap_or_else(|_| "[]".to_string());
        self.update_tantivy(id, topic, summary, content, &keywords_json);
        self.remove_from_hnsw(id);
    }

    /// Fire-and-forget: remove from Tantivy index after a delete.
    pub(crate) fn remove_from_tantivy(&self, id: &str) {
        // v0.30.3 codex R19 P2 + R23 P2: same race-protection +
        // skip-the-write as `update_tantivy`. Mark dirty AND return
        // so we don't `TantivyFts::open` mid-swap and break the
        // rebuild's promotion. Next rebuild captures the missed delete.
        if matches!(
            crate::search::warmup::tantivy_rebuild_state(&self.db_path),
            crate::search::warmup::TantivyRebuildState::Running
        ) {
            self.mark_tantivy_dirty();
            return;
        }
        self.with_tantivy(|t| {
            let _ = t.delete(id);
        });
    }

    /// Fire-and-forget: remove from HNSW index after a delete.
    ///
    /// Mirrors [`Self::update_hnsw`]: on lock-unavailable or open/save failure
    /// we mark the index dirty so the next warmup rebuild picks up the missed
    /// removal. Without this, a failed delete leaves a stale embedding that the
    /// vector channel keeps returning for the lifetime of the index file.
    pub(crate) fn remove_from_hnsw(&self, id: &str) {
        match self.with_hnsw_lock(self.dims, |index| index.delete(id)) {
            Some(Ok(())) => {}
            Some(Err(error)) => {
                tracing::warn!("HNSW delete failed for {id}: {error}");
                crate::store::hnsw::HnswIndex::mark_dirty(&self.hnsw_path());
            }
            None => {
                if self.db_path.to_str() != Some(":memory:") {
                    tracing::warn!(
                        "HNSW delete skipped for {id} (lock unavailable); marking dirty"
                    );
                    crate::store::hnsw::HnswIndex::mark_dirty(&self.hnsw_path());
                }
            }
        }
    }

    /// [`Self::update_tantivy`] and [`Self::remove_from_tantivy`] for
    /// several memories through one writer and one commit, for a caller
    /// that keeps a record of what it has to write until this returns
    /// `true` (the hub's index work). While a rebuild runs nothing is
    /// written and nothing is marked dirty: the record has the caller call
    /// again, and a mark would only have the whole index rebuilt once
    /// more. `read` gives the documents to index and the ids to take out,
    /// and is called once the writer is held (`TantivyFts::write_many`
    /// says why). A failure marks the index dirty; the log line carries no
    /// id.
    ///
    /// Returns whether the index now holds what `read` returned (always
    /// for a database in memory, which has no index); `false` when the
    /// index was marked dirty instead, while a rebuild runs, and when its
    /// writer stayed locked (nothing written, not marked dirty: the caller
    /// calls again).
    /// `writer_wait` is how long a writer another handle holds is waited
    /// for; `None` is the index's own wait.
    pub(super) fn write_many_to_tantivy(
        &self,
        read: impl FnOnce() -> (Vec<super::tantivy_fts::IndexedDoc>, Vec<String>),
        writer_wait: Option<std::time::Duration>,
    ) -> bool {
        if self.db_path.to_str() == Some(":memory:") {
            return true;
        }
        #[cfg(test)]
        {
            TANTIVY_BATCHES.with(|count| count.set(count.get() + 1));
            if FAIL_TANTIVY_BATCH.with(|fail| fail.get()) {
                return false;
            }
        }
        // Not marked dirty: the caller keeps its record and calls again,
        // and then writes the index the rebuild put in place.
        if matches!(
            crate::search::warmup::tantivy_rebuild_state(&self.db_path),
            crate::search::warmup::TantivyRebuildState::Running
        ) {
            return false;
        }
        // Opened for this call: a handle from before a rebuild put a new
        // index in place does not know that index's files, and its write
        // would leave them in the directory unnamed and never removed.
        self.tantivy_cache.borrow_mut().take();
        let mut written = false;
        self.with_tantivy(|t| match t.write_many_within(read, writer_wait) {
            Ok(done) => written = done,
            Err(error) => {
                tracing::debug!(error = %error, "tantivy batch write failed");
                tracing::warn!("tantivy batch write failed; index marked dirty");
                self.mark_tantivy_dirty();
            }
        });
        written
    }

    /// Takes what deleted documents left behind out of the Tantivy index
    /// (`TantivyFts::purge_deleted`), after a forget, for a caller that
    /// keeps the scrub recorded until this returns `true`. Never fails
    /// the caller: when the purge fails, the index is marked dirty and the
    /// rebuild writes a new one from the database, which no longer holds
    /// the text.
    ///
    /// Returns whether the index is known to hold no deleted document now
    /// (always for a database in memory); `false` when it was marked dirty
    /// instead, while a rebuild runs (not marked dirty), and when its
    /// writer stayed locked (the caller calls again).
    pub(crate) fn purge_tantivy_deletes(&self) -> bool {
        if self.db_path.to_str() == Some(":memory:") {
            return true;
        }
        // Not marked dirty: the caller keeps the scrub recorded and calls
        // again.
        if matches!(
            crate::search::warmup::tantivy_rebuild_state(&self.db_path),
            crate::search::warmup::TantivyRebuildState::Running
        ) {
            return false;
        }
        // Opened for this call, as in `write_many_to_tantivy`.
        self.tantivy_cache.borrow_mut().take();
        let mut purged = false;
        self.with_tantivy(|t| match t.purge_deleted() {
            Ok(done) => purged = done.is_some(),
            Err(error) => {
                tracing::debug!(error = %error, "tantivy purge of deleted documents failed");
                tracing::warn!("tantivy purge of deleted documents failed; index marked dirty");
                self.mark_tantivy_dirty();
            }
        });
        purged
    }

    /// Takes out of HNSW every id of `ids` that has no vector row, under
    /// one lock: the index is opened and saved once. Returns whether HNSW
    /// now holds none of them that has no vector row (always for an empty
    /// list and for a database in memory); `false` when the index was
    /// marked dirty instead, and when its lock was taken and the caller
    /// did not want to wait (`wait`; nothing is marked dirty then, and the
    /// caller calls again).
    ///
    /// Whether an id has a vector row is asked once the lock is held.
    /// Whoever writes a vector writes its row first and the HNSW entry
    /// after it, under the same lock: asked before the lock, an id could
    /// get its row and its entry while this call waited, and the entry
    /// would then be removed here although the row is there. (A first
    /// look without the lock only saves opening and saving the index when
    /// every id has its row.)
    pub(super) fn remove_unvectored_from_hnsw(&self, ids: &[&str], wait: bool) -> bool {
        let has_vector = |id: &str| {
            let has: rusqlite::Result<bool> = self.conn.query_row(
                "SELECT EXISTS (SELECT 1 FROM vec_memories WHERE id = ?1)",
                rusqlite::params![id],
                |row| row.get(0),
            );
            matches!(has, Ok(true))
        };
        if ids.iter().all(|id| has_vector(id)) {
            return true;
        }
        #[cfg(test)]
        {
            if FAIL_HNSW_BATCH.with(|fail| fail.get()) {
                return false;
            }
            if let Some(hook) = BEFORE_HNSW_REMOVAL.with(|hook| hook.borrow_mut().take()) {
                hook();
            }
        }
        if self.db_path.to_str() == Some(":memory:") {
            return true;
        }
        let removed = self.with_hnsw_lock_waiting(self.dims, wait, |index| {
            ids.iter()
                .filter(|id| !has_vector(id))
                .try_for_each(|id| index.delete(id))
        });
        match removed {
            HnswLocked::Done(Ok(())) => true,
            HnswLocked::Done(Err(error)) => {
                tracing::debug!(error = %error, "HNSW batch delete failed");
                tracing::warn!(
                    ids = ids.len(),
                    "HNSW batch delete failed; index marked dirty"
                );
                crate::store::hnsw::HnswIndex::mark_dirty(&self.hnsw_path());
                false
            }
            HnswLocked::Busy => {
                tracing::debug!("HNSW lock is taken; the batch delete is left for a later call");
                false
            }
            HnswLocked::Unavailable => {
                tracing::warn!(
                    ids = ids.len(),
                    "HNSW batch delete skipped (index unavailable); marking dirty"
                );
                crate::store::hnsw::HnswIndex::mark_dirty(&self.hnsw_path());
                false
            }
        }
    }

    /// Resolve a memory id to the canonical id of the LIVE tip of its supersede
    /// chain.
    ///
    /// This is **transitive**: it follows the canonical pointer to its fixpoint.
    /// `mark_superseded` flattens chains eagerly at write time, but a DB written
    /// before the STORE-1 fix can still hold an unflattened chain A→B→C where the
    /// one-hop lookup for A returns the now-superseded middle B (only the loser's
    /// own row was re-pointed, never its predecessors). Walking to the fixpoint
    /// makes every reader — recall collapse, `collapse_to_canonicals`,
    /// `get_canonical`, dedup — resolve to the live successor C on any DB, so no
    /// caller has to special-case legacy data. Termination is bounded by the
    /// visited set, not a fixed hop cap: each step either reaches the fixpoint or
    /// advances to a not-yet-seen id, so the walk resolves an arbitrarily long
    /// chain to its tip and still breaks any corrupt cycle (returning the last id
    /// reached). On a healthy (flattened) DB this is a single confirming hop.
    pub fn canonical_id_for(&self, memory_id: &str) -> ReinResult<String> {
        let mut current = self.canonical_id_one_hop(memory_id)?;
        let mut seen = HashSet::new();
        seen.insert(memory_id.to_string());
        while seen.insert(current.clone()) {
            let next = self.canonical_id_one_hop(&current)?;
            if next == current {
                break; // fixpoint reached — `current` is the live tip
            }
            current = next;
        }
        Ok(current)
    }

    /// Single-step canonical lookup: `COALESCE(canonical_id, memory_id)` from
    /// `memory_canonical_state`, or the id itself when absent. Private — the
    /// only intended caller is the transitive `canonical_id_for` above (callers
    /// always want the tip; a raw one-hop result is stale on an unflattened
    /// chain). Kept separate so the public resolver never recurses into itself.
    fn canonical_id_one_hop(&self, memory_id: &str) -> ReinResult<String> {
        Ok(self
            .conn
            .query_row(
                "SELECT COALESCE(canonical_id, memory_id) FROM memory_canonical_state WHERE memory_id = ?1",
                rusqlite::params![memory_id],
                |row| row.get(0),
            )
            .unwrap_or_else(|_| memory_id.to_string()))
    }

    pub fn refresh_canonical_state(&self, canonical_id: &str) -> ReinResult<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO memory_canonical_state(memory_id, canonical_id) VALUES (?1, ?1)",
            rusqlite::params![canonical_id],
        )?;
        self.conn.execute(
            "UPDATE memory_canonical_state
             SET support_count = (
                    SELECT COUNT(*) FROM memory_evidence WHERE canonical_id = ?1
                 ),
                 merge_count = CASE
                    WHEN (SELECT COUNT(*) FROM memory_evidence WHERE canonical_id = ?1) > 0
                    THEN (SELECT COUNT(*) FROM memory_evidence WHERE canonical_id = ?1) - 1
                    ELSE 0
                 END,
                 source_diversity = (
                    SELECT CAST(COUNT(DISTINCT source) AS REAL) FROM memory_evidence WHERE canonical_id = ?1
                 ),
                 last_merged_at = CASE
                    WHEN (SELECT COUNT(*) FROM memory_evidence WHERE canonical_id = ?1) > 1
                    THEN strftime('%Y-%m-%dT%H:%M:%fZ','now')
                    ELSE last_merged_at
                 END
             WHERE memory_id = ?1",
            rusqlite::params![canonical_id],
        )?;
        Ok(())
    }

    /// Deletes a memory the user asked to forget. Like
    /// [`MemoryStore::delete`], and in the same `BEGIN IMMEDIATE`
    /// transaction, before the row goes, the hub outbox is told that the id
    /// was forgotten (`hub::outbox::note_forgotten`). No other connection
    /// can see the flag without the delete or the delete without the flag.
    ///
    /// When there is no such row the flag is still committed and `NotFound`
    /// is returned: the hub may hold an id whose row was pruned earlier,
    /// and it must be told to forget it.
    ///
    /// When the flag cannot be written the forget fails as a whole: the
    /// transaction is rolled back, the memory stays, and what is returned
    /// says that the hub outbox is the cause
    /// (`hub::outbox::FORGET_NOTE_FAILED`, kind `Conflict`: the request
    /// cannot be carried out in the state this database is in, and that
    /// kind is the one whose text REST hands to the caller; a 5xx is
    /// answered with a generic body). The database error itself can quote
    /// what is stored and is logged at DEBUG only. Deleting the memory
    /// anyway would send the hub a plain `withdraw`. This can only happen
    /// once hub sync was enabled on the database: before that, and without
    /// the `hub_state` table, there is no flag to write and the note cannot
    /// fail the delete (a failure to read `hub_state` itself still does).
    /// "Enabled" is `hub::state::ever_enabled`: a damaged value counts as
    /// enabled, so the flag is written. Without `hub_state` or `hub_outbox`
    /// the delete itself fails all the same, with the database's "no such
    /// table": the delete trigger names both (`store/schema.rs`,
    /// `heal_hub_tables` brings them back on the next open).
    pub fn delete_forgetting(&self, id: &str) -> ReinResult<()> {
        self.delete_in_transaction(
            id,
            |conn| {
                crate::hub::outbox::note_forgotten(conn, id).map_err(|error| {
                    tracing::debug!(error = %error, "hub outbox forget note failed");
                    ReinError::Config(crate::hub::outbox::FORGET_NOTE_FAILED.into())
                        .with_kind(crate::types::OpsErrorKind::Conflict)
                })
            },
            true,
        )
    }

    /// One `BEGIN IMMEDIATE` transaction: `before`, the cross-reference
    /// cleanup, the row delete and the vector delete. Wrapping them means a
    /// partial failure cannot leave concept.source_memory_ids /
    /// memory.related_ids / episodes.memory_ids pointing at a non-existent
    /// memory, and whatever `before` wrote is rolled back with a delete that
    /// fails. An error from `before` fails the delete: everything is rolled
    /// back and the error is returned. With `keep_before_when_missing`, a missing row commits what
    /// `before` wrote and still returns `NotFound`.
    pub(crate) fn delete_in_transaction(
        &self,
        id: &str,
        before: impl FnOnce(&Connection) -> ReinResult<()>,
        keep_before_when_missing: bool,
    ) -> ReinResult<()> {
        self.conn.execute("BEGIN IMMEDIATE", [])?;
        let result: ReinResult<bool> = (|| {
            let _hub = self.guard_memory_write()?;
            before(&self.conn)?;
            if keep_before_when_missing {
                let exists: bool = self.conn.query_row(
                    "SELECT EXISTS (SELECT 1 FROM memories WHERE id = ?1)",
                    rusqlite::params![id],
                    |row| row.get(0),
                )?;
                if !exists {
                    return Ok(false);
                }
            }
            clean_memory_refs(&self.conn, id)?;
            let rows = self
                .conn
                .execute("DELETE FROM memories WHERE id = ?1", rusqlite::params![id])?;
            if rows == 0 {
                return Err(ReinError::NotFound(format!("memory {id} not found")));
            }
            // FTS cleanup handled by trigger; memory_canonical_state CASCADE.
            // vec_memories is a vec0 virtual table with NO FK cascade — the comment
            // that claimed otherwise was wrong. Failure here must abort the tx or
            // we leave a ghost embedding that the vector channel will keep returning.
            vec::delete_embedding(&self.conn, id)?;
            Ok(true)
        })();

        match result {
            Ok(deleted) => {
                if let Err(e) = self.conn.execute("COMMIT", []) {
                    // A failed COMMIT can leave the transaction open.
                    if !self.conn.is_autocommit() {
                        let _ = self.conn.execute("ROLLBACK", []);
                    }
                    return Err(e.into());
                }
                if !deleted {
                    return Err(ReinError::NotFound(format!("memory {id} not found")));
                }
                // Side indexes are fire-and-forget AFTER commit so their failure
                // can't roll back successful DB deletion.
                self.remove_from_tantivy(id);
                self.remove_from_hnsw(id);
                Ok(())
            }
            Err(e) => {
                let _ = self.conn.execute("ROLLBACK", []);
                Err(e)
            }
        }
    }

    /// Mark an old memory as superseded by a new one.
    ///
    /// Wrapped in a SAVEPOINT so that if the canonical_state update fails after the
    /// memories row has been updated, both changes roll back together — preventing
    /// a superseded memory from pointing at a dangling canonical reference.
    pub fn mark_superseded(&self, old_id: &str, new_id: &str) -> ReinResult<()> {
        let _hub = self.guard_memory_write()?;
        let canonical_id = self.canonical_id_for(new_id)?;
        self.conn.execute("SAVEPOINT mark_superseded", [])?;
        let result: ReinResult<()> = (|| {
            let rows = self.conn.execute(
                "UPDATE memories SET superseded_by = ?1 WHERE id = ?2",
                rusqlite::params![new_id, old_id],
            )?;
            if rows == 0 {
                return Err(ReinError::NotFound(format!("memory {old_id} not found")));
            }
            self.conn.execute(
                "INSERT OR IGNORE INTO memory_canonical_state(memory_id, canonical_id) VALUES (?1, ?2)",
                rusqlite::params![old_id, canonical_id],
            )?;
            self.conn.execute(
                "UPDATE memory_canonical_state SET canonical_id = ?1 WHERE memory_id = ?2",
                rusqlite::params![canonical_id, old_id],
            )?;
            // STORE-1: eagerly flatten the supersede chain. The update above only
            // re-points the loser's OWN row. Any predecessor whose canonical_id
            // already equals `old_id` — e.g. `A` in a chain A→B→C once B is
            // superseded by C — would otherwise stay pinned to the now-superseded
            // middle node B forever, because `canonical_id_for` is a flat
            // one-level `COALESCE(canonical_id, memory_id)` lookup with no
            // recursion. Re-point every such predecessor to the live canonical so
            // recall never resolves to a stale non-tip revision. Bounded by the
            // existing merge fan-in; runs inside the same SAVEPOINT.
            self.conn.execute(
                "UPDATE memory_canonical_state SET canonical_id = ?1 WHERE canonical_id = ?2",
                rusqlite::params![canonical_id, old_id],
            )?;
            // Whoever contributed to the superseded row contributed to the
            // memory that now stands for it, and to `new_id` itself when
            // that row is already superseded and another one stands for
            // both. The old row keeps its own rows until it is deleted.
            self.copy_provenance(old_id, &canonical_id)?;
            if new_id != canonical_id {
                self.copy_provenance(old_id, new_id)?;
            }
            // Hub outbox: the live memory now stands for `old_id` at the
            // hub too. Never fails and does not depend on the hub switch.
            crate::hub::outbox::note_superseded(&self.conn, old_id, &canonical_id);
            Ok(())
        })();
        match result {
            Ok(()) => {
                if let Err(e) = self.conn.execute("RELEASE mark_superseded", []) {
                    let _ = self.conn.execute("ROLLBACK TO mark_superseded", []);
                    let _ = self.conn.execute("RELEASE mark_superseded", []);
                    return Err(e.into());
                }
                Ok(())
            }
            Err(e) => {
                let _ = self.conn.execute("ROLLBACK TO mark_superseded", []);
                let _ = self.conn.execute("RELEASE mark_superseded", []);
                Err(e)
            }
        }
    }
}

/// Stable 64-bit hash of a memory content string, used as a race guard so a
/// pre-flight LLM verdict can be discarded if the existing memory's content
/// was mutated between pre-flight and the write transaction.
fn content_hash(content: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    content.hash(&mut hasher);
    hasher.finish()
}

/// Fetch a short summary/content snapshot for provenance logging.
/// Returns just the content string if the id exists, None otherwise.
fn memory_content_snapshot(store: &SqliteStore, id: &str) -> Option<String> {
    store.get(id).ok().map(|m| m.content)
}

/// [`clean_memory_refs`] for a derived memory of a hub database, which
/// `store/derived.rs` removes: the references the concept graph and the
/// episodes hold to `memory_id`, and nothing else.
///
/// What it leaves out are the two passes over `memories` (other rows'
/// `related_ids`, and `superseded_by` with its `memory_canonical_state`
/// repair and outbox note), each a scan of the whole table for every
/// removed row. No derived row can be named in either column: a derived
/// row is written with `related_ids = '[]'` and `superseded_by = NULL`
/// (`replace_derived_memory`), and every writer of the two columns
/// (`update_related_ids`, `mark_superseded`, the merge and consolidation
/// writers) refuses on a hub (`SqliteStore::guard_memory_write`).
/// `concepts` and `episodes` can be written on a hub (the memoir ops), and
/// are small there.
pub(super) fn clean_derived_memory_refs(conn: &Connection, memory_id: &str) -> ReinResult<()> {
    let like = format!("%\"{memory_id}\"%");
    conn.execute(
        "UPDATE concepts
         SET source_memory_ids = COALESCE(
            (SELECT json_group_array(value)
             FROM json_each(source_memory_ids)
             WHERE value != ?1),
            '[]')
         WHERE source_memory_ids LIKE ?2",
        rusqlite::params![memory_id, like],
    )?;
    conn.execute(
        "UPDATE episodes
         SET memory_ids = COALESCE(
            (SELECT json_group_array(value)
             FROM json_each(memory_ids)
             WHERE value != ?1),
            '[]')
         WHERE memory_ids LIKE ?2",
        rusqlite::params![memory_id, like],
    )?;
    Ok(())
}

/// Remove a memory ID from every JSON array across the schema that might reference it.
///
/// Must be called inside an open transaction. Targets:
/// - `concepts.source_memory_ids`
/// - `memories.related_ids` (other memories pointing at this one)
/// - `episodes.memory_ids`
/// - `knowledge_units.source_memory_ids` (if present — knowledge graph layer)
///
/// `memory_canonical_state` is handled via ON DELETE CASCADE on the schema FK.
/// This matches the cleanup already performed by batch prune paths so single-memory
/// deletion (rein_forget / CLI / REST) no longer orphans JSON refs.
pub(super) fn clean_memory_refs(conn: &Connection, memory_id: &str) -> ReinResult<()> {
    // Quoted JSON string literal form, e.g. "01KP..."
    let quoted = format!("\"{memory_id}\"");
    let like = format!("%{quoted}%");

    // concepts.source_memory_ids
    conn.execute(
        "UPDATE concepts
         SET source_memory_ids = COALESCE(
            (SELECT json_group_array(value)
             FROM json_each(source_memory_ids)
             WHERE value != ?1),
            '[]')
         WHERE source_memory_ids LIKE ?2",
        rusqlite::params![memory_id, like],
    )?;

    // memories.related_ids — other memories that list this id
    conn.execute(
        "UPDATE memories
         SET related_ids = COALESCE(
            (SELECT json_group_array(value)
             FROM json_each(related_ids)
             WHERE value != ?1),
            '[]')
         WHERE related_ids LIKE ?2 AND id != ?1",
        rusqlite::params![memory_id, like],
    )?;

    // episodes.memory_ids
    // Guarded with sqlite_master check so older schemas without episodes don't fail.
    let has_episodes: bool = conn
        .query_row(
            "SELECT COUNT(*) > 0 FROM sqlite_master WHERE type='table' AND name='episodes'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(false);
    if has_episodes {
        conn.execute(
            "UPDATE episodes
             SET memory_ids = COALESCE(
                (SELECT json_group_array(value)
                 FROM json_each(memory_ids)
                 WHERE value != ?1),
                '[]')
             WHERE memory_ids LIKE ?2",
            rusqlite::params![memory_id, like],
        )?;
    }

    // v1.2 audit F27: un-strand superseded predecessors. `superseded_by` has
    // no FK (so no ON DELETE SET NULL); deleting a supersede TIP left its
    // losers pointing at a nonexistent id forever — status='active' rows that
    // `collapse_to_canonicals` drops (superseded_by not NULL) and that no
    // sweeper ever repairs: permanently invisible zombies occupying index
    // slots.
    //
    // codex remediation R1 P2: SPLICE the chain, don't blanket-NULL. The
    // victim row still exists here (callers run clean_memory_refs BEFORE the
    // DELETE), so re-point predecessors to the victim's OWN successor:
    //   - victim is a chain MIDDLE (A→B→C, deleting B): A.superseded_by := C
    //     — A stays collapsed to the live canonical instead of resurrecting
    //     as a stale duplicate of C;
    //   - victim is the TIP (successor NULL): predecessors get NULL — the
    //     loser's full row is the only remaining representation of its
    //     content, so resurrecting it is the correct outcome.
    let victim_successor: Option<String> = conn
        .query_row(
            "SELECT superseded_by FROM memories WHERE id = ?1",
            rusqlite::params![memory_id],
            |r| r.get(0),
        )
        .unwrap_or(None);
    if victim_successor.is_none() {
        // Hub outbox: each predecessor that comes back to life stands for
        // the victim at the hub. Noted while the victim's row still exists.
        // It looks nothing up unless the hub was ever enabled, never fails
        // the delete, and does not depend on the hub switch. A splice (the
        // other branch) resurrects nothing.
        crate::hub::outbox::note_resurrections(conn, memory_id);
    }
    conn.execute(
        "UPDATE memories SET superseded_by = ?2 WHERE superseded_by = ?1",
        rusqlite::params![memory_id, victim_successor],
    )?;

    // codex remediation R4 P2: repair `memory_canonical_state` for every row
    // whose canonical pointer targets the victim — BEFORE the delete, whose
    // FK (`ON DELETE SET NULL`) would otherwise erase the linkage and leave
    // transitive predecessors invisible: with canonical_id NULL,
    // `canonical_id_for(A)` resolves to A itself while A's `superseded_by`
    // still marks it dead, so recall collapse drops it forever. Re-derive
    // each affected row's canonical from the POST-SPLICE `superseded_by`
    // chain (the ground-truth lineage): walk to the live end, skipping the
    // victim; landing on self means the row is now its own tip (NULL).
    {
        let affected: Vec<String> = {
            let mut stmt = conn
                .prepare("SELECT memory_id FROM memory_canonical_state WHERE canonical_id = ?1")?;
            let rows = stmt
                .query_map(rusqlite::params![memory_id], |r| r.get::<_, String>(0))?
                .filter_map(|r| r.ok())
                .collect();
            rows
        };
        for mid in affected {
            let mut cur = mid.clone();
            let mut visited: std::collections::HashSet<String> = std::collections::HashSet::new();
            visited.insert(cur.clone());
            loop {
                let next: Option<String> = conn
                    .query_row(
                        "SELECT superseded_by FROM memories WHERE id = ?1",
                        rusqlite::params![cur],
                        |r| r.get(0),
                    )
                    .unwrap_or(None);
                match next {
                    // Chain end, the victim itself (about to be deleted), a
                    // dangling pointer, or a cycle — stop at `cur`.
                    Some(n) if n != memory_id && visited.insert(n.clone()) => {
                        // Only advance onto rows that actually exist.
                        let exists: bool = conn
                            .query_row(
                                "SELECT COUNT(*) > 0 FROM memories WHERE id = ?1",
                                rusqlite::params![n],
                                |r| r.get(0),
                            )
                            .unwrap_or(false);
                        if !exists {
                            break;
                        }
                        cur = n;
                    }
                    _ => break,
                }
            }
            // codex R6 P2: a row that is now its own tip gets its OWN id —
            // not NULL. `canonical_id_for` would COALESCE either way, but
            // maintenance paths identify canonicals via
            // `cs.canonical_id = m.id` (resummarize eligibility, canonical
            // length stats), and a NULL pointer would exclude the
            // resurrected memory from them.
            conn.execute(
                "UPDATE memory_canonical_state SET canonical_id = ?2 WHERE memory_id = ?1",
                rusqlite::params![mid, cur],
            )?;
        }
    }

    Ok(())
}

/// Remove a concept ID from every JSON array that might reference it.
///
/// Caller must open a transaction.  Targets:
/// - `memories.concept_ids`
/// - `episodes.concept_ids`
///
/// `concept_links` and `concept_revisions` are handled via ON DELETE CASCADE.
pub(super) fn clean_concept_refs(conn: &Connection, concept_id: &str) -> ReinResult<()> {
    let quoted = format!("\"{concept_id}\"");
    let like = format!("%{quoted}%");

    conn.execute(
        "UPDATE memories
         SET concept_ids = COALESCE(
            (SELECT json_group_array(value)
             FROM json_each(concept_ids)
             WHERE value != ?1),
            '[]')
         WHERE concept_ids LIKE ?2",
        rusqlite::params![concept_id, like],
    )?;

    let has_episodes: bool = conn
        .query_row(
            "SELECT COUNT(*) > 0 FROM sqlite_master WHERE type='table' AND name='episodes'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(false);
    if has_episodes {
        conn.execute(
            "UPDATE episodes
             SET concept_ids = COALESCE(
                (SELECT json_group_array(value)
                 FROM json_each(concept_ids)
                 WHERE value != ?1),
                '[]')
             WHERE concept_ids LIKE ?2",
            rusqlite::params![concept_id, like],
        )?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Importance, Source};
    use std::sync::{Mutex, OnceLock};

    fn env_lock() -> &'static Mutex<()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
    }

    struct EnvRestore {
        key: &'static str,
        value: Option<String>,
    }

    impl Drop for EnvRestore {
        fn drop(&mut self) {
            match &self.value {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }

    #[test]
    fn dedup_threshold_changed_uses_exact_float_identity() {
        assert!(dedup_threshold_changed(0.700, 0.705));
        assert!(!dedup_threshold_changed(0.700, 0.700));
    }

    fn test_memory(topic: &str, summary: &str, importance: Importance) -> Memory {
        Memory {
            id: ulid::Ulid::new().to_string(),
            layer: importance.auto_layer(),
            topic: topic.to_string(),
            summary: summary.to_string(),
            content: format!("Content for {summary}"),
            keywords: vec![],
            importance,
            source: Source::Manual,
            strength: 1.0,
            decay_lambda: 0.06 * importance.decay_factor(),
            access_count: 0,
            superseded_by: None,
            canonical_id: None,
            support_count: 1,
            merge_count: 0,
            dedup_confidence: 1.0,
            source_diversity: 1.0,
            contradiction_score: 0.0,
            related_ids: vec![],
            concept_ids: vec![],
            status: MemoryStatus::default(),
            embedding: None,
            tier: MemoryTier::Warm,
            cluster_id: None,
            archival_summary: None,
            archival_summary_at: None,
            archival_summary_version: None,
            created_at: Utc::now(),
            updated_at: Utc::now(),
            last_accessed: Utc::now(),
        }
    }

    #[test]
    fn test_store_and_get() {
        let store = SqliteStore::in_memory().unwrap();
        let mem = test_memory("rust", "ownership rules", Importance::High);
        let original_summary = mem.summary.clone();
        let original_topic = mem.topic.clone();

        let id = store.store(mem).unwrap();
        let fetched = store.get(&id).unwrap();

        assert_eq!(fetched.id, id);
        assert_eq!(fetched.summary, original_summary);
        assert_eq!(fetched.topic, original_topic);
        assert_eq!(fetched.layer, MemoryLayer::LTM);
        assert_eq!(fetched.importance, Importance::High);
        assert_eq!(fetched.access_count, 0); // get() is now read-only, no side effects
    }

    #[test]
    fn test_delete() {
        let store = SqliteStore::in_memory().unwrap();
        let mem = test_memory("rust", "borrow checker", Importance::Medium);
        let id = store.store(mem).unwrap();

        store.delete(&id).unwrap();
        let result = store.get(&id);
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), ReinError::NotFound(_)));
    }

    /// v0.26.2 Bug #8 (HIGH): when `update()` mutates a cold-tier memory's
    /// semantic fields (topic / summary / content), the previously generated
    /// `archival_summary` is stale and `recall.rs::maybe_archival_summary_for_recall`
    /// would keep surfacing it (its version still equals
    /// `ARCHIVAL_SUMMARY_VERSION`). Fix: invalidate all 5 archival-summary
    /// columns and re-flag for the worker on `semantic_changed`.
    #[test]
    fn test_update_invalidates_archival_summary_on_semantic_change() {
        use crate::ops::cold_archive_summary::ARCHIVAL_SUMMARY_VERSION;

        let store = SqliteStore::in_memory().unwrap();
        let mem = test_memory("topic-x", "old summary", Importance::High);
        let id = store.store(mem).unwrap();

        // Seed archival_summary state as if the cold-archive worker had run.
        store
            .conn
            .execute(
                "UPDATE memories
                 SET archival_summary = 'OLD ARCHIVAL TEXT',
                     archival_summary_at = 1700000000,
                     archival_summary_version = ?2,
                     needs_archival_summary = 0,
                     in_progress_archival_summary_at = '2026-04-25T00:00:00Z',
                     archival_claim_token = 'stale-claim-abc'
                 WHERE id = ?1",
                rusqlite::params![id, ARCHIVAL_SUMMARY_VERSION as i64],
            )
            .unwrap();

        // Mutate content (semantic_changed = true).
        let mut updated = store.get(&id).unwrap();
        updated.content = "totally rewritten content body".to_string();
        store.update(&updated).unwrap();

        // All 6 archival-summary columns must be invalidated (R2 Codex F2
        // adds `archival_summary_at` to the original 5).
        let (summary, summary_at, version, needs, in_progress, claim_token): (
            Option<String>,
            Option<i64>,
            Option<i64>,
            i64,
            Option<String>,
            Option<String>,
        ) = store
            .conn
            .query_row(
                "SELECT archival_summary, archival_summary_at, archival_summary_version, \
                        needs_archival_summary, in_progress_archival_summary_at, \
                        archival_claim_token \
                 FROM memories WHERE id = ?1",
                rusqlite::params![id],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                        row.get(5)?,
                    ))
                },
            )
            .unwrap();
        assert!(
            summary.is_none(),
            "semantic_changed must NULL archival_summary"
        );
        assert!(
            summary_at.is_none(),
            "semantic_changed must NULL archival_summary_at (R2 F2: keep \
             timestamp/summary in lockstep)"
        );
        assert!(
            version.is_none(),
            "semantic_changed must NULL archival_summary_version"
        );
        assert_eq!(
            needs, 1,
            "semantic_changed must re-flag needs_archival_summary so the worker regenerates"
        );
        assert!(
            in_progress.is_none(),
            "semantic_changed must clear in_progress_archival_summary_at to kill any stale lease"
        );
        assert!(
            claim_token.is_none(),
            "semantic_changed must clear archival_claim_token to kill any stale lease"
        );
    }

    /// v0.26.2 Bug #8 (HIGH) negative case: when only non-semantic fields
    /// (e.g. `tier`, `strength`, `last_accessed`) change, archival-summary
    /// state must be left untouched.
    #[test]
    fn test_update_preserves_archival_summary_when_no_semantic_change() {
        use crate::ops::cold_archive_summary::ARCHIVAL_SUMMARY_VERSION;

        let store = SqliteStore::in_memory().unwrap();
        let mem = test_memory("topic-x", "preserved summary", Importance::High);
        let id = store.store(mem).unwrap();

        store
            .conn
            .execute(
                "UPDATE memories
                 SET archival_summary = 'KEEP ME',
                     archival_summary_at = 1700000000,
                     archival_summary_version = ?2,
                     needs_archival_summary = 0,
                     in_progress_archival_summary_at = NULL,
                     archival_claim_token = NULL
                 WHERE id = ?1",
                rusqlite::params![id, ARCHIVAL_SUMMARY_VERSION as i64],
            )
            .unwrap();

        // Mutate ONLY tier — semantic_changed must compute false.
        let mut updated = store.get(&id).unwrap();
        updated.tier = MemoryTier::Cold;
        store.update(&updated).unwrap();

        let (summary, version, needs): (Option<String>, Option<i64>, i64) = store
            .conn
            .query_row(
                "SELECT archival_summary, archival_summary_version, needs_archival_summary \
                 FROM memories WHERE id = ?1",
                rusqlite::params![id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!(
            summary.as_deref(),
            Some("KEEP ME"),
            "non-semantic update must preserve archival_summary"
        );
        assert_eq!(
            version,
            Some(ARCHIVAL_SUMMARY_VERSION as i64),
            "non-semantic update must preserve archival_summary_version"
        );
        assert_eq!(
            needs, 0,
            "non-semantic update must NOT re-flag needs_archival_summary"
        );
    }

    #[test]
    fn test_preflight_classify_returns_none_without_grayzone() {
        // With no stored memories there's no candidate for dedup, so preflight
        // must return None regardless of the feature flag — no LLM call attempted.
        let store = SqliteStore::in_memory().unwrap();
        let mem = test_memory("rust", "unique content", Importance::Medium);
        let result = store.preflight_intelligent_classify(&mem, 0.7, 7);
        assert!(
            result.is_none(),
            "empty store → no gray zone → no classification"
        );
    }

    #[test]
    fn test_delete_cleans_related_ids_in_other_memories() {
        // A memory's id should be scrubbed from other memories' related_ids
        // JSON arrays when it's deleted — otherwise those arrays point at
        // a non-existent id.
        let store = SqliteStore::in_memory().unwrap();
        let target = test_memory("rust", "target", Importance::Medium);
        let target_id = store.store(target).unwrap();
        let mut other = test_memory("rust", "other", Importance::Medium);
        other.related_ids = vec![target_id.clone(), "other-id".to_string()];
        let other_id = store.store(other).unwrap();

        store.delete(&target_id).unwrap();

        let refreshed = store.get(&other_id).unwrap();
        assert_eq!(refreshed.related_ids, vec!["other-id".to_string()]);
    }

    #[test]
    fn test_update() {
        let store = SqliteStore::in_memory().unwrap();
        let mem = test_memory("rust", "lifetimes", Importance::Medium);
        let id = store.store(mem).unwrap();

        let mut fetched = store.get(&id).unwrap();
        fetched.content = "Updated content about lifetimes".to_string();
        store.update(&fetched).unwrap();

        let updated = store.get(&id).unwrap();
        assert_eq!(updated.content, "Updated content about lifetimes");
        assert_eq!(updated.status, MemoryStatus::Updated);
        assert!(store
            .recent(10)
            .unwrap()
            .iter()
            .any(|memory| memory.id == id));
        assert!(store
            .search_fts("Updated content", None, 10)
            .unwrap()
            .iter()
            .any(|memory| memory.id == id));
    }

    #[test]
    fn test_list_topics() {
        let store = SqliteStore::in_memory().unwrap();
        store
            .store(test_memory("rust", "ownership", Importance::High))
            .unwrap();
        store
            .store(test_memory("rust", "borrowing", Importance::Medium))
            .unwrap();
        store
            .store(test_memory("python", "decorators", Importance::Low))
            .unwrap();

        let topics = store.list_topics().unwrap();
        assert_eq!(topics.len(), 2);
        // rust has 2 entries, should come first
        assert_eq!(topics[0], "rust");
        assert_eq!(topics[1], "python");
    }

    #[test]
    fn test_fts_search() {
        let store = SqliteStore::in_memory().unwrap();
        store
            .store(test_memory("rust", "ownership rules", Importance::High))
            .unwrap();
        store
            .store(test_memory("rust", "borrow checker", Importance::Medium))
            .unwrap();
        store
            .store(test_memory("python", "decorators", Importance::Low))
            .unwrap();

        let results = store.search_fts("ownership", None, 10).unwrap();
        assert!(!results.is_empty());
        assert!(results.iter().any(|m| m.summary.contains("ownership")));
    }

    #[test]
    fn test_fts_sanitize() {
        use crate::store::fts::sanitize_fts_query;
        let result = sanitize_fts_query("hello* -world (test)");
        assert!(!result.contains('*'));
        assert!(!result.contains('-'));
        assert!(!result.contains('('));
        assert!(!result.contains(')'));
        // Each token should be quoted
        assert!(result.contains("\"hello\""));
        assert!(result.contains("\"world\""));
        assert!(result.contains("\"test\""));
    }

    #[test]
    fn test_fts_injection() {
        let store = SqliteStore::in_memory().unwrap();
        store
            .store(test_memory("test", "normal memory", Importance::Low))
            .unwrap();

        // Should not crash on malicious input
        let result = store.search_fts("\" OR 1=1; DROP TABLE memories; --", None, 10);
        assert!(result.is_ok());

        let result = store.search_fts("***^^^\"\"\"", None, 10);
        assert!(result.is_ok());
    }

    #[test]
    fn test_apply_decay() {
        let store = SqliteStore::in_memory().unwrap();

        // Store memories with different importance
        let mut critical = test_memory("test", "critical info", Importance::Critical);
        critical.created_at = Utc::now() - chrono::Duration::days(30);
        store.store(critical).unwrap();

        let mut medium = test_memory("test", "medium info", Importance::Medium);
        medium.created_at = Utc::now() - chrono::Duration::days(30);
        let med_id = store.store(medium).unwrap();

        let mut low = test_memory("test", "low info", Importance::Low);
        low.created_at = Utc::now() - chrono::Duration::days(30);
        let low_id = store.store(low).unwrap();

        // Manually set created_at and last_accessed in the past so decay has effect
        let past = (Utc::now() - chrono::Duration::days(30)).to_rfc3339();
        store
            .conn
            .execute(
                "UPDATE memories SET created_at = ?1, last_accessed = ?1 WHERE id IN (?2, ?3)",
                rusqlite::params![past, med_id, low_id],
            )
            .unwrap();

        let count = store.apply_decay().unwrap();
        assert!(count > 0);

        // Verify strength was reduced for non-critical
        let med = store.get(&med_id).unwrap();
        assert!(med.strength < 1.0, "Medium memory strength should decay");

        let low_mem = store.get(&low_id).unwrap();
        assert!(low_mem.strength < 1.0, "Low memory strength should decay");
    }

    #[test]
    fn test_prune() {
        let store = SqliteStore::in_memory().unwrap();

        // STM + Low importance + low strength -> should be pruned
        let id_low = store
            .store(test_memory("test", "forgettable", Importance::Low))
            .unwrap();
        store
            .conn
            .execute(
                "UPDATE memories SET strength = 0.05 WHERE id = ?1",
                rusqlite::params![id_low],
            )
            .unwrap();

        // STM + Medium importance + low strength -> should be pruned
        let id_med = store
            .store(test_memory(
                "test",
                "somewhat forgettable",
                Importance::Medium,
            ))
            .unwrap();
        store
            .conn
            .execute(
                "UPDATE memories SET strength = 0.05 WHERE id = ?1",
                rusqlite::params![id_med],
            )
            .unwrap();

        // LTM + Critical importance + low strength -> should NOT be pruned
        let id_crit = store
            .store(test_memory(
                "test",
                "critical never forget",
                Importance::Critical,
            ))
            .unwrap();
        store
            .conn
            .execute(
                "UPDATE memories SET strength = 0.05 WHERE id = ?1",
                rusqlite::params![id_crit],
            )
            .unwrap();

        // LTM + High importance + low strength -> should NOT be pruned (importance=high)
        let id_high = store
            .store(test_memory("test", "important stuff", Importance::High))
            .unwrap();
        store
            .conn
            .execute(
                "UPDATE memories SET strength = 0.05 WHERE id = ?1",
                rusqlite::params![id_high],
            )
            .unwrap();

        let pruned = store.prune(0.1).unwrap();
        assert_eq!(pruned, 2); // low and medium STM

        // Critical and High should still exist
        assert!(store.get(&id_crit).is_ok());
        assert!(store.get(&id_high).is_ok());

        // Low and Medium should be gone
        assert!(store.get(&id_low).is_err());
        assert!(store.get(&id_med).is_err());
    }

    /// v0.26.2 Bug #7 (HIGH): `prune_memories_only` deleted rows from
    /// `memories` but left ghost rows in the `vec_memories` virtual table —
    /// vec0 has no FK cascade. Single-row `delete()` already enforces this
    /// invariant (sqlite.rs ~line 1048); the bulk prune path was missing it.
    /// Without the fix, every prune sweep grew the embedding ghost set
    /// unboundedly and the vector channel kept returning pruned rows.
    #[test]
    fn test_prune_removes_vec_memories_rows() {
        let store = SqliteStore::in_memory().unwrap();

        // Two STM + low-importance memories, both with seeded vec_memories rows.
        let id_a = store
            .store(test_memory("test", "ghost-a candidate", Importance::Low))
            .unwrap();
        let id_b = store
            .store(test_memory("test", "ghost-b candidate", Importance::Low))
            .unwrap();

        let mut emb_a = vec![0.0f32; 3072];
        emb_a[0] = 1.0;
        let mut emb_b = vec![0.0f32; 3072];
        emb_b[1] = 1.0;
        crate::store::vec::insert_embedding(store.conn(), &id_a, &emb_a).unwrap();
        crate::store::vec::insert_embedding(store.conn(), &id_b, &emb_b).unwrap();

        // Drive both rows below the prune threshold.
        store
            .conn
            .execute(
                "UPDATE memories SET strength = 0.05 WHERE id IN (?1, ?2)",
                rusqlite::params![id_a, id_b],
            )
            .unwrap();

        let pre_count: i64 = store
            .conn
            .query_row(
                "SELECT COUNT(*) FROM vec_memories WHERE id IN (?1, ?2)",
                rusqlite::params![id_a, id_b],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(pre_count, 2, "two seeded vec rows must exist pre-prune");

        let pruned = store.prune_memories_only(0.1, false).unwrap();
        assert_eq!(pruned, 2, "both low-strength STM rows must prune");

        // memories rows gone
        assert!(store.get(&id_a).is_err());
        assert!(store.get(&id_b).is_err());

        // vec_memories rows must be gone too — this is the regression check.
        let post_count: i64 = store
            .conn
            .query_row(
                "SELECT COUNT(*) FROM vec_memories WHERE id IN (?1, ?2)",
                rusqlite::params![id_a, id_b],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            post_count, 0,
            "prune must delete sqlite-vec rows alongside memories rows; \
             pre-fix every prune sweep accumulated ghost embeddings unboundedly"
        );
    }

    fn test_memory_with_content(
        topic: &str,
        summary: &str,
        content: &str,
        importance: Importance,
    ) -> Memory {
        Memory {
            id: ulid::Ulid::new().to_string(),
            layer: importance.auto_layer(),
            topic: topic.to_string(),
            summary: summary.to_string(),
            content: content.to_string(),
            keywords: vec![],
            importance,
            source: Source::Manual,
            strength: 1.0,
            decay_lambda: 0.06 * importance.decay_factor(),
            access_count: 0,
            superseded_by: None,
            canonical_id: None,
            support_count: 1,
            merge_count: 0,
            dedup_confidence: 1.0,
            source_diversity: 1.0,
            contradiction_score: 0.0,
            related_ids: vec![],
            concept_ids: vec![],
            status: MemoryStatus::default(),
            embedding: None,
            tier: MemoryTier::Warm,
            cluster_id: None,
            archival_summary: None,
            archival_summary_at: None,
            archival_summary_version: None,
            created_at: Utc::now(),
            updated_at: Utc::now(),
            last_accessed: Utc::now(),
        }
    }

    #[test]
    fn test_store_with_dedup_create() {
        let store = SqliteStore::in_memory().unwrap();
        let mem1 = test_memory_with_content(
            "rust",
            "ownership rules",
            "Rust ownership rules are fundamental to memory safety",
            Importance::High,
        );
        let id1 = store.store_with_dedup(mem1, 0.85, 7).unwrap();

        let mem2 = test_memory_with_content(
            "rust",
            "async programming",
            "Async programming in Rust uses futures and tokio runtime",
            Importance::Medium,
        );
        let id2 = store.store_with_dedup(mem2, 0.85, 7).unwrap();

        // Both should exist as separate memories (different content)
        assert_ne!(id1, id2);
        let stats = store.stats().unwrap();
        assert_eq!(stats.total_memories, 2);
    }

    #[test]
    #[serial_test::serial(global_state)]
    fn store_time_lexical_recheck_ignores_shadow_below_static() {
        let _guard = env_lock().lock().unwrap_or_else(|e| e.into_inner());
        let _restore_config = EnvRestore {
            key: "REIN_CONFIG",
            value: std::env::var("REIN_CONFIG").ok(),
        };
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("rein.toml");
        std::fs::write(
            &config_path,
            "[adaptive]\nenabled = true\n[search]\ndedup_similarity = 0.70\n",
        )
        .unwrap();
        std::env::set_var("REIN_CONFIG", &config_path);

        let store = SqliteStore::in_memory().unwrap();
        let mut state = crate::store::adaptive::AdaptiveState {
            global_dedup_threshold: 0.40,
            version: 1,
            ..Default::default()
        };
        state.dedup_thresholds.insert(7, 0.45);
        state.save_snapshot(store.conn()).unwrap();

        let shared = (0..20)
            .map(|i| format!("shared{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let left = format!(
            "{shared} {}",
            (0..23)
                .map(|i| format!("left{i}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let right = format!(
            "{shared} {}",
            (0..23)
                .map(|i| format!("right{i}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let mut existing =
            test_memory_with_content("threshold-floor", "left", &left, Importance::High);
        existing.cluster_id = Some(7);
        let score =
            crate::extract::dedup::score_candidate("threshold-floor", &right, &existing, Some(7))
                .final_score;
        assert!(
            score > 0.55 && score < 0.60,
            "fixture must stay above shadow exploration and below static exploration: {score}"
        );
        let existing_id = store.store(existing).unwrap();
        let mut incoming =
            test_memory_with_content("threshold-floor", "right", &right, Importance::High);
        incoming.cluster_id = Some(7);
        let incoming_id = incoming.id.clone();
        let stored_id = store.store_with_dedup(incoming, 0.70, 7).unwrap();

        assert_eq!(stored_id, incoming_id);
        assert_ne!(stored_id, existing_id);
        assert_eq!(store.stats().unwrap().total_memories, 2);
    }

    #[test]
    fn test_store_with_dedup_merge() {
        let store = SqliteStore::in_memory().unwrap();

        let mem1 = test_memory_with_content(
            "rust",
            "ownership rules",
            "Rust ownership rules are fundamental to memory safety in systems programming",
            Importance::High,
        );
        let id1 = store.store_with_dedup(mem1, 0.85, 7).unwrap();

        // Store very similar content (same words, minor addition)
        let mem2 = test_memory_with_content(
            "rust",
            "ownership rules updated",
            "Rust ownership rules are fundamental to memory safety in Rust systems programming",
            Importance::High,
        );
        let id2 = store.store_with_dedup(mem2, 0.85, 7).unwrap();

        // Should merge into existing (same id returned)
        assert_eq!(id1, id2);

        // Only one memory should exist
        let stats = store.stats().unwrap();
        assert_eq!(stats.total_memories, 1);

        // Content should be merged
        let merged = store.get(&id1).unwrap();
        assert!(merged.content.contains("\n\n"));
    }

    #[test]
    fn test_store_with_dedup_supersede() {
        let store = SqliteStore::in_memory().unwrap();

        let mem1 = test_memory_with_content(
            "rust",
            "ownership rules",
            "Rust ownership rules are fundamental to memory safety in systems programming",
            Importance::High,
        );
        let id1 = store.store_with_dedup(mem1, 0.85, 7).unwrap();

        // Manually set created_at to 10 days ago
        let old_date = (Utc::now() - chrono::Duration::days(10)).to_rfc3339();
        store
            .conn
            .execute(
                "UPDATE memories SET created_at = ?1 WHERE id = ?2",
                rusqlite::params![old_date, id1],
            )
            .unwrap();

        // Store very similar content
        let mem2 = test_memory_with_content(
            "rust",
            "ownership rules updated",
            "Rust ownership rules are fundamental to memory safety in Rust systems programming",
            Importance::High,
        );
        let id2 = store.store_with_dedup(mem2, 0.85, 7).unwrap();

        // Should supersede (different id)
        assert_ne!(id1, id2);

        // Two memories should exist
        let stats = store.stats().unwrap();
        assert_eq!(stats.total_memories, 2);

        // Old memory should have superseded_by set
        let old = store.get(&id1).unwrap();
        assert_eq!(old.superseded_by, Some(id2.clone()));
    }

    #[test]
    fn test_store_with_dedup_grayzone_reuses_established_canonical() {
        let store = SqliteStore::in_memory().unwrap();

        let canonical = test_memory_with_content(
            "docker",
            "docker setup",
            "docker compose local development stack keeps api database cache queue search metrics logging stable safe deterministic reusable portable observable maintainable candidate old",
            Importance::High,
        );
        let canonical_id = store.store_with_dedup(canonical, 0.95, 7).unwrap();

        let grayzone = test_memory_with_content(
            "docker",
            "docker setup variant",
            "docker compose local development stack keeps api database cache queue search metrics logging stable safe deterministic reusable portable observable maintainable candidate new",
            Importance::High,
        );
        let result_id = store.store_with_dedup(grayzone, 0.95, 7).unwrap();

        assert_eq!(
            result_id, canonical_id,
            "gray-zone dedup should reuse canonical"
        );

        let stats = store.stats().unwrap();
        assert_eq!(
            stats.total_memories, 1,
            "gray-zone reuse should not create a raw memory"
        );

        let evidence = store.list_memory_evidence(&canonical_id, 10).unwrap();
        assert_eq!(
            evidence.len(),
            2,
            "canonical evidence should record both memories"
        );
        assert!(
            store
                .get(&canonical_id)
                .unwrap()
                .content
                .contains("[merged on"),
            "canonical content should record provenance from gray-zone merge"
        );
    }

    #[test]
    #[serial_test::serial(global_state)]
    fn store_persists_triples_when_flag_enabled() {
        use std::collections::HashSet;
        let _guard = env_lock().lock().unwrap_or_else(|e| e.into_inner());
        let _restore_config = EnvRestore {
            key: "REIN_CONFIG",
            value: std::env::var("REIN_CONFIG").ok(),
        };
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("rein.toml");
        std::fs::write(&config_path, "[dedup]\npersist_triples = true\n").unwrap();
        std::env::set_var("REIN_CONFIG", &config_path);

        let content = "Alice is a developer. Bob likes coffee. Carol prefers tea.";
        let expected: HashSet<_> = crate::extract::triples::extract_triples_rule_based(content)
            .into_iter()
            .collect();
        assert!(
            !expected.is_empty(),
            "test content must yield at least one rule-based triple"
        );

        let store = SqliteStore::in_memory().unwrap();
        let id = store
            .store(test_memory_with_content(
                "dev",
                "prefs",
                content,
                Importance::High,
            ))
            .unwrap();

        let rows: i64 = store
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM memory_triples WHERE memory_id = ?1",
                rusqlite::params![id],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            rows as usize,
            expected.len(),
            "stored triples must match the rule-based extractor output (distinct s,p,o)"
        );

        // update() with CHANGED content fires maybe_persist_triples, which
        // DELETE-then-INSERTs so the persisted set tracks the NEW content (old
        // facts purged, not accumulated). Exercise that path explicitly.
        let mut changed = store.get(&id).unwrap();
        changed.content = "Dave is a manager. Erin prefers tea.".to_string();
        store.update(&changed).unwrap();
        let new_expected: HashSet<_> =
            crate::extract::triples::extract_triples_rule_based(&changed.content)
                .into_iter()
                .collect();
        let rows2: i64 = store
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM memory_triples WHERE memory_id = ?1",
                rusqlite::params![id],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            rows2 as usize,
            new_expected.len(),
            "update() must REPLACE triples to match the rewritten content (DELETE-then-INSERT)"
        );
    }

    #[test]
    #[serial_test::serial(global_state)]
    fn store_persists_no_triples_when_flag_disabled() {
        let _guard = env_lock().lock().unwrap_or_else(|e| e.into_inner());
        let _restore_config = EnvRestore {
            key: "REIN_CONFIG",
            value: std::env::var("REIN_CONFIG").ok(),
        };
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("rein.toml");
        std::fs::write(&config_path, "[dedup]\npersist_triples = false\n").unwrap();
        std::env::set_var("REIN_CONFIG", &config_path);

        let store = SqliteStore::in_memory().unwrap();
        let id = store
            .store(test_memory_with_content(
                "dev",
                "prefs",
                "Alice is a developer. Bob likes coffee.",
                Importance::High,
            ))
            .unwrap();

        let rows: i64 = store
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM memory_triples WHERE memory_id = ?1",
                rusqlite::params![id],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            rows, 0,
            "default-off must persist zero triples (bit-identical)"
        );
    }

    /// Writes `[dedup] persist_triples = <on>` to a fresh temp config and
    /// points `REIN_CONFIG` at it. Returns guards that restore the env on drop.
    /// Callers MUST hold `env_lock()` and be `#[serial_test::serial]`.
    fn triples_test_config(on: bool) -> (tempfile::TempDir, EnvRestore) {
        let restore = EnvRestore {
            key: "REIN_CONFIG",
            value: std::env::var("REIN_CONFIG").ok(),
        };
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("rein.toml");
        std::fs::write(&config_path, format!("[dedup]\npersist_triples = {on}\n")).unwrap();
        std::env::set_var("REIN_CONFIG", &config_path);
        (dir, restore)
    }

    /// v1.2 #A5 EQUIVALENCE GATE: for every stored memory, the reuse reader
    /// must return a triple set IDENTICAL (as a fact set — the semantic
    /// `triple_overlap_score` consumes) to recomputing the rule-based
    /// extractor on the same content. Covers EN, CJK, mixed, repeated-fact,
    /// and zero-fact contents. Any divergence here can flip a dedup verdict,
    /// and one false merge = permanent data loss.
    #[test]
    #[serial_test::serial(global_state)]
    fn reuse_reader_equals_recompute_over_corpus() {
        use std::collections::HashSet;
        let _guard = env_lock().lock().unwrap_or_else(|e| e.into_inner());
        let (_dir, _restore) = triples_test_config(true);

        let corpus: &[&str] = &[
            "Alice is a developer. Bob likes coffee. Carol prefers tea.",
            "她使用 React。我喜欢制表符。",
            "I prefer tabs. Alice uses Vim. 他是工程师。",
            "I prefer tabs. I prefer tabs.",
            "completely factless text without any extractable pattern",
            "Dave has a laptop. Dave has a laptop! Erin prefers tea?",
        ];

        let store = SqliteStore::in_memory().unwrap();
        for content in corpus {
            let id = store
                .store(test_memory_with_content(
                    "dev",
                    "corpus",
                    content,
                    Importance::High,
                ))
                .unwrap();

            let recomputed: HashSet<_> =
                crate::extract::triples::extract_triples_rule_based(content)
                    .into_iter()
                    .collect();
            let cached = store.cached_triples_if_valid(&id, content);
            let cached_set: HashSet<_> = cached
                .unwrap_or_else(|| panic!("freshly stored memory must be a cache HIT: {content:?}"))
                .into_iter()
                .collect();
            assert_eq!(
                cached_set, recomputed,
                "reuse == recompute violated for content: {content:?}"
            );

            // Zero-fact contents must still be a HIT (validated empty set),
            // distinguished from never-extracted by the meta stamp.
            let meta_rows: i64 = store
                .conn()
                .query_row(
                    "SELECT COUNT(*) FROM memory_triple_meta WHERE memory_id = ?1",
                    rusqlite::params![id],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(meta_rows, 1, "every persisted extraction must be stamped");
        }
    }

    /// Content-hash validation: a rewrite that bypasses the writer (or any
    /// drift between `memories.content` and the persisted rows) must be a
    /// cache MISS, not a stale hit.
    #[test]
    #[serial_test::serial(global_state)]
    fn reuse_reader_misses_on_content_hash_mismatch() {
        let _guard = env_lock().lock().unwrap_or_else(|e| e.into_inner());
        let (_dir, _restore) = triples_test_config(true);

        let store = SqliteStore::in_memory().unwrap();
        let id = store
            .store(test_memory_with_content(
                "dev",
                "prefs",
                "Alice is a developer.",
                Importance::High,
            ))
            .unwrap();

        assert!(
            store
                .cached_triples_if_valid(&id, "Alice is a developer.")
                .is_some(),
            "sanity: matching content must hit"
        );
        assert!(
            store
                .cached_triples_if_valid(&id, "Alice is a manager.")
                .is_none(),
            "rewritten content must MISS (hash mismatch)"
        );
    }

    /// Extractor-version validation: rows stamped by a different extractor
    /// semantics version must be treated stale — the dedup new-content side
    /// always recomputes under CURRENT semantics, and mixed-semantics overlap
    /// scoring could flip the verdict.
    #[test]
    #[serial_test::serial(global_state)]
    fn reuse_reader_misses_on_extractor_version_mismatch() {
        let _guard = env_lock().lock().unwrap_or_else(|e| e.into_inner());
        let (_dir, _restore) = triples_test_config(true);

        let store = SqliteStore::in_memory().unwrap();
        let content = "Alice is a developer.";
        let id = store
            .store(test_memory_with_content(
                "dev",
                "prefs",
                content,
                Importance::High,
            ))
            .unwrap();

        store
            .conn()
            .execute(
                "UPDATE memory_triple_meta SET extractor_version = ?1 WHERE memory_id = ?2",
                rusqlite::params![crate::extract::triples::TRIPLE_EXTRACTOR_VERSION + 1, id],
            )
            .unwrap();
        assert!(
            store.cached_triples_if_valid(&id, content).is_none(),
            "old-extractor rows must MISS (version mismatch)"
        );
    }

    /// Cold-start backfill marker: triple rows WITHOUT a meta stamp (the v1.0
    /// writer's output, or a mid-write failure) must be a MISS — row presence
    /// alone cannot distinguish a complete set from a partial one.
    #[test]
    #[serial_test::serial(global_state)]
    fn reuse_reader_misses_without_meta_stamp() {
        let _guard = env_lock().lock().unwrap_or_else(|e| e.into_inner());
        let (_dir, _restore) = triples_test_config(true);

        let store = SqliteStore::in_memory().unwrap();
        let content = "Alice is a developer. Bob likes coffee.";
        let id = store
            .store(test_memory_with_content(
                "dev",
                "prefs",
                content,
                Importance::High,
            ))
            .unwrap();

        // Simulate pre-v1.2 rows: triples present, no stamp.
        store
            .conn()
            .execute(
                "DELETE FROM memory_triple_meta WHERE memory_id = ?1",
                rusqlite::params![id],
            )
            .unwrap();
        assert!(
            store.cached_triples_if_valid(&id, content).is_none(),
            "unstamped rows (pre-v1.2 / partial write) must MISS"
        );

        // Self-heal: the dedup miss path persists its recompute back, after
        // which the same lookup is a HIT with the identical fact set.
        let recomputed = crate::extract::triples::extract_triples_rule_based(content);
        store
            .maybe_persist_triples_precomputed(&id, content, &recomputed)
            .unwrap();
        let cached = store
            .cached_triples_if_valid(&id, content)
            .expect("self-healed rows must HIT");
        use std::collections::HashSet;
        assert_eq!(
            cached.into_iter().collect::<HashSet<_>>(),
            recomputed.into_iter().collect::<HashSet<_>>(),
            "self-healed cache must equal the recompute that produced it"
        );
    }

    /// Feature gate: with `[dedup].persist_triples` off the reader must never
    /// serve rows (the writer is off too, so rows no longer track content).
    #[test]
    #[serial_test::serial(global_state)]
    fn reuse_reader_disabled_when_flag_off() {
        let _guard = env_lock().lock().unwrap_or_else(|e| e.into_inner());
        let restore = EnvRestore {
            key: "REIN_CONFIG",
            value: std::env::var("REIN_CONFIG").ok(),
        };
        let _restore = restore;
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("rein.toml");
        std::fs::write(&config_path, "[dedup]\npersist_triples = true\n").unwrap();
        std::env::set_var("REIN_CONFIG", &config_path);

        let store = SqliteStore::in_memory().unwrap();
        let content = "Alice is a developer.";
        let id = store
            .store(test_memory_with_content(
                "dev",
                "prefs",
                content,
                Importance::High,
            ))
            .unwrap();
        assert!(
            store.cached_triples_if_valid(&id, content).is_some(),
            "sanity: flag on + valid stamp must HIT"
        );

        // Flip the flag off (config reloads per call) — reader must go dark
        // even though valid rows + stamp exist.
        std::fs::write(&config_path, "[dedup]\npersist_triples = false\n").unwrap();
        assert!(
            store.cached_triples_if_valid(&id, content).is_none(),
            "flag off must disable the reader regardless of row state"
        );
    }

    #[test]
    #[serial_test::serial(global_state)]
    fn test_store_with_dedup_intelligent_merge_e2e_records_provenance() {
        let _guard = env_lock().lock().unwrap_or_else(|e| e.into_inner());
        let _restore_config = EnvRestore {
            key: "REIN_CONFIG",
            value: std::env::var("REIN_CONFIG").ok(),
        };
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("rein.toml");
        std::fs::write(
            &config_path,
            r#"
[intelligent_merge]
enabled = true
"#,
        )
        .unwrap();
        std::env::set_var("REIN_CONFIG", &config_path);

        let _mock = crate::extract::intelligent_merge::test_hook::install(Box::new(
            |_existing, _incoming| {
                Some(crate::extract::intelligent_merge::VerdictResult {
                    verdict: crate::extract::intelligent_merge::InsertionVerdict::Merge,
                    synthesized: Some(
                        "docker compose stack uses api database cache queue search metrics with synthesized provenance"
                            .to_string(),
                    ),
                    reasoning: Some("complementary docker stack notes".to_string()),
                })
            },
        ));

        let store = SqliteStore::in_memory().unwrap();
        let existing = test_memory_with_content(
            "docker",
            "docker setup",
            "docker compose local development stack keeps api database cache queue search metrics logging stable safe deterministic reusable portable observable maintainable candidate old",
            Importance::High,
        );
        let existing_id = store.store_with_dedup(existing, 1.10, 7).unwrap();

        let incoming = test_memory_with_content(
            "docker",
            "docker setup extra",
            "docker compose local development stack keeps api database cache queue search metrics logging stable safe deterministic reusable portable observable maintainable candidate new",
            Importance::High,
        );
        let result_id = store.store_with_dedup(incoming, 1.10, 7).unwrap();

        assert_eq!(result_id, existing_id);
        let merged = store.get(&existing_id).unwrap();
        assert!(merged.content.contains("synthesized provenance"));
        assert!(
            !merged.content.contains("[merged on"),
            "intelligent merge should use synthesized content instead of mechanical append"
        );

        let evidence = store.list_memory_evidence(&existing_id, 10).unwrap();
        assert!(
            evidence
                .iter()
                .any(|item| item.content.contains("candidate old")),
            "pre-merge existing memory should be preserved as evidence"
        );
        let decisions = store.list_dedup_decisions(Some(&existing_id), 10).unwrap();
        let verdict = decisions
            .iter()
            .find(|decision| decision.operator == "llm_verdict")
            .expect("llm verdict should be recorded");
        assert_eq!(verdict.relation, DedupRelation::Update);
        assert!(verdict.reason.contains("complementary docker stack notes"));
        assert!(verdict
            .merged_summary
            .as_deref()
            .unwrap_or("")
            .contains("synthesized provenance"));
    }

    #[test]
    #[serial_test::serial(global_state)]
    fn ignore_verdict_records_the_incoming_contributor() {
        let _guard = env_lock().lock().unwrap_or_else(|e| e.into_inner());
        let _restore_config = EnvRestore {
            key: "REIN_CONFIG",
            value: std::env::var("REIN_CONFIG").ok(),
        };
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("rein.toml");
        std::fs::write(
            &config_path,
            r#"
[intelligent_merge]
enabled = true
"#,
        )
        .unwrap();
        std::env::set_var("REIN_CONFIG", &config_path);

        let _mock = crate::extract::intelligent_merge::test_hook::install(Box::new(
            |_existing, _incoming| {
                Some(crate::extract::intelligent_merge::VerdictResult {
                    verdict: crate::extract::intelligent_merge::InsertionVerdict::Ignore,
                    synthesized: None,
                    reasoning: Some("same docker stack note".to_string()),
                })
            },
        ));

        let store = SqliteStore::in_memory().unwrap();
        let existing_content = "docker compose local development stack keeps api database cache queue search metrics logging stable safe deterministic reusable portable observable maintainable candidate old";
        let mut existing =
            test_memory_with_content("docker", "docker setup", existing_content, Importance::High);
        existing.keywords = vec!["agent:codex".to_string(), "docker".to_string()];
        let existing_keywords = existing.keywords.clone();
        let existing_id = store
            .store_with_dedup_from(
                existing,
                1.10,
                7,
                &who("codex", Some("github.com/acme/widgets")),
            )
            .unwrap();

        let mut incoming = test_memory_with_content(
            "docker",
            "docker setup extra",
            "docker compose local development stack keeps api database cache queue search metrics logging stable safe deterministic reusable portable observable maintainable candidate new",
            Importance::High,
        );
        incoming.keywords = vec!["agent:claude-code".to_string(), "rust".to_string()];
        let result_id = store
            .store_with_dedup_from(
                incoming,
                1.10,
                7,
                &who("claude-code", Some("github.com/acme/widgets")),
            )
            .unwrap();

        assert_eq!(result_id, existing_id);
        let kept = store.get(&existing_id).unwrap();
        assert_eq!(kept.access_count, 1, "the Ignore verdict was applied");
        assert_eq!(
            contributors(&store, &existing_id),
            vec![
                pair("claude-code", "github.com/acme/widgets"),
                pair("codex", "github.com/acme/widgets")
            ]
        );
        // Nothing of the dropped memory reaches the surviving row.
        assert_eq!(kept.keywords, existing_keywords);
        assert_eq!(kept.content, existing_content);
    }

    #[test]
    fn new_memory_records_its_contributor() {
        let store = SqliteStore::in_memory().unwrap();
        let memory = test_memory_with_content(
            "rust",
            "ownership rules",
            "Rust ownership rules are fundamental to memory safety",
            Importance::High,
        );
        let id = store
            .store_with_dedup_from(memory, 0.85, 7, &who("codex", Some("github.com/acme/app")))
            .unwrap();
        assert_eq!(
            contributors(&store, &id),
            vec![pair("codex", "github.com/acme/app")]
        );
        assert!(store.get(&id).unwrap().keywords.is_empty());

        // The plain entry point records nobody.
        let other = test_memory_with_content(
            "rust",
            "async programming",
            "Async programming in Rust uses futures and tokio runtime",
            Importance::Medium,
        );
        let other_id = store.store_with_dedup(other, 0.85, 7).unwrap();
        assert_ne!(other_id, id);
        assert!(store.provenance_for(&other_id).unwrap().is_empty());
    }

    #[test]
    fn mechanical_merge_records_the_second_contributor() {
        let store = SqliteStore::in_memory().unwrap();
        let first = test_memory_with_content(
            "rust",
            "ownership rules",
            "Rust ownership rules are fundamental to memory safety in systems programming",
            Importance::High,
        );
        let first_id = store
            .store_with_dedup_from(first, 0.85, 7, &who("codex", Some("github.com/acme/app")))
            .unwrap();
        let second = test_memory_with_content(
            "rust",
            "ownership rules updated",
            "Rust ownership rules are fundamental to memory safety in Rust systems programming",
            Importance::High,
        );
        let second_id = store
            .store_with_dedup_from(
                second,
                0.85,
                7,
                &who("claude-code", Some("github.com/acme/lib")),
            )
            .unwrap();

        assert_eq!(
            second_id, first_id,
            "the second write merged into the first"
        );
        assert_eq!(
            contributors(&store, &first_id),
            vec![
                pair("claude-code", "github.com/acme/lib"),
                pair("codex", "github.com/acme/app")
            ]
        );
    }

    #[test]
    fn test_store_with_dedup_uses_cached_cluster_hint() {
        let store = SqliteStore::in_memory().unwrap();

        let mut existing = test_memory_with_content(
            "docker",
            "docker stack",
            "docker compose local development stack service api database cache queue search metrics logging stable deterministic reusable maintainable portable observable local safe stable reusable maintainable",
            Importance::High,
        );
        existing.cluster_id = Some(7);
        let existing_id = store.store(existing).unwrap();

        let mut embedding = vec![0.0f32; 3072];
        embedding[0] = 1.0;
        let _ = crate::store::vec::insert_embedding(store.conn(), &existing_id, &embedding);

        let candidate = test_memory_with_content(
            "docker",
            "docker stack variant",
            "docker compose local development stack service api database cache queue search metrics logging stable deterministic reusable maintainable portable observable testing staged portable observable efficient",
            Importance::High,
        );
        let enriched = crate::embed::prepend_metadata(
            &candidate.topic,
            &candidate.summary,
            &candidate.content,
        );
        let model = crate::config::ReinConfig::load()
            .unwrap_or_default()
            .embedding_model();
        let _ = crate::embed::EmbedCache::put(store.conn(), &enriched, &model, &embedding);

        let inferred_cluster = store.infer_cluster_from_cache(&candidate);
        assert_eq!(inferred_cluster, Some(7));

        assert_eq!(
            inferred_cluster,
            Some(7),
            "cached local embedding should infer the nearest cluster without a remote call"
        );
    }

    #[test]
    fn test_store_with_dedup_sets_needs_vec_dedup() {
        let store = SqliteStore::in_memory().unwrap();
        let mem = test_memory_with_content(
            "test",
            "unique content",
            "This is completely unique content that has no duplicates anywhere",
            Importance::Medium,
        );
        let id = store.store_with_dedup(mem, 0.85, 7).unwrap();

        // New memories created via dedup should be flagged for vec dedup
        let flag: i32 = store
            .conn
            .query_row(
                "SELECT needs_vec_dedup FROM memories WHERE id = ?1",
                rusqlite::params![&id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(flag, 1, "new memory should have needs_vec_dedup = 1");
    }

    #[test]
    fn test_needs_vec_dedup_schema() {
        // Verify the needs_vec_dedup column exists and defaults to 0 for direct store
        let store = SqliteStore::in_memory().unwrap();
        let mem = test_memory("test", "direct store", Importance::Medium);
        let id = store.store(mem).unwrap();

        let flag: i32 = store
            .conn
            .query_row(
                "SELECT needs_vec_dedup FROM memories WHERE id = ?1",
                rusqlite::params![&id],
                |row| row.get(0),
            )
            .unwrap();
        // Direct store (not via dedup) defaults to 0
        assert_eq!(flag, 0, "direct store should have needs_vec_dedup = 0");
    }

    #[test]
    fn test_consolidate_topics_atomic() {
        let store = SqliteStore::in_memory().unwrap();
        store
            .store(test_memory(
                "Docker Deployment",
                "compose",
                Importance::High,
            ))
            .unwrap();
        store
            .store(test_memory(
                "docker-deployment",
                "compose duplicate",
                Importance::High,
            ))
            .unwrap();

        let replacement = Memory {
            id: ulid::Ulid::new().to_string(),
            layer: MemoryLayer::LTM,
            topic: "Docker Deployment".to_string(),
            summary: "Docker deployment consolidated".to_string(),
            content: "Use docker compose and pin image tags.".to_string(),
            keywords: vec!["docker".to_string(), "deployment".to_string()],
            importance: Importance::High,
            source: Source::Manual,
            strength: 1.0,
            decay_lambda: 0.02,
            access_count: 2,
            superseded_by: None,
            canonical_id: None,
            support_count: 2,
            merge_count: 1,
            dedup_confidence: 1.0,
            source_diversity: 2.0,
            contradiction_score: 0.0,
            related_ids: vec![],
            concept_ids: vec![],
            status: MemoryStatus::default(),
            embedding: None,
            tier: MemoryTier::Hot,
            cluster_id: None,
            archival_summary: None,
            archival_summary_at: None,
            archival_summary_version: None,
            created_at: Utc::now(),
            updated_at: Utc::now(),
            last_accessed: Utc::now(),
        };

        let old = store
            .consolidate_topics_atomic(&["docker-deployment".to_string()], replacement)
            .unwrap();

        // Both original memories were stored with normalized topic "docker-deployment"
        assert_eq!(old.len(), 2);
        // Replacement topic "Docker Deployment" is normalized to "docker-deployment" at store time
        let consolidated = store.get_by_topic("docker-deployment").unwrap();
        assert_eq!(consolidated.len(), 1);
    }

    /// 2026-10 audit U13 follow-up: a failure after `SAVEPOINT
    /// consolidate_by_ids` — here the archive-evidence insert, forced by a
    /// temporary trigger — must roll back and release the savepoint. The
    /// late `?` paths used to return with the savepoint still open and the
    /// sources already deleted inside it.
    #[test]
    fn consolidate_by_ids_atomic_releases_its_savepoint_on_a_late_failure() {
        let store = SqliteStore::in_memory().unwrap();
        let first_id = store
            .store(test_memory("topic-a", "first", Importance::Medium))
            .unwrap();
        let second_id = store
            .store(test_memory("topic-a", "second", Importance::Medium))
            .unwrap();
        store
            .conn()
            .execute_batch(
                "CREATE TEMP TRIGGER fail_archive BEFORE INSERT ON memory_evidence
                 WHEN NEW.memory_id IS NULL
                 BEGIN SELECT RAISE(ABORT, 'injected archive failure'); END",
            )
            .unwrap();

        let replacement = test_memory("topic-a", "merged", Importance::High);
        let replacement_id = replacement.id.clone();
        let err = store
            .consolidate_by_ids_atomic(&[first_id.clone(), second_id.clone()], replacement)
            .expect_err("the injected failure must surface");
        assert!(
            err.to_string().contains("injected archive failure"),
            "{err}"
        );
        assert!(
            store.conn().is_autocommit(),
            "the savepoint must be released, not left open on the connection"
        );
        assert!(
            store.get(&first_id).is_ok(),
            "first source must be restored"
        );
        assert!(
            store.get(&second_id).is_ok(),
            "second source must be restored"
        );
        assert!(
            store.get(&replacement_id).is_err(),
            "the replacement must not survive the rollback"
        );

        store
            .conn()
            .execute_batch("DROP TRIGGER fail_archive")
            .unwrap();
        let replacement = test_memory("topic-a", "merged", Importance::High);
        store
            .consolidate_by_ids_atomic(&[first_id, second_id], replacement)
            .expect("the connection is usable after the rollback");
    }

    #[test]
    fn consolidate_by_ids_atomic_strips_related_ids_from_survivors() {
        // Verifies that when consolidate_by_ids_atomic deletes M1 + M2, any OTHER
        // memory with those IDs in its related_ids gets cleanly scrubbed — preventing
        // the dangling-ref corruption that was the top CRITICAL in the v0.20 audit.
        let store = SqliteStore::in_memory().unwrap();
        let m1_id = store
            .store(test_memory("topic-a", "first", Importance::Medium))
            .unwrap();
        let m2_id = store
            .store(test_memory("topic-a", "second", Importance::Medium))
            .unwrap();

        let mut survivor = test_memory("topic-b", "survivor", Importance::Medium);
        survivor.related_ids = vec![m1_id.clone(), m2_id.clone(), "untouched".to_string()];
        let survivor_id = store.store(survivor).unwrap();

        let replacement = test_memory("topic-a", "merged", Importance::High);

        store
            .consolidate_by_ids_atomic(&[m1_id.clone(), m2_id.clone()], replacement)
            .unwrap();

        let after = store.get(&survivor_id).unwrap();
        assert!(
            !after.related_ids.contains(&m1_id),
            "survivor.related_ids must not retain deleted {m1_id}"
        );
        assert!(
            !after.related_ids.contains(&m2_id),
            "survivor.related_ids must not retain deleted {m2_id}"
        );
        assert!(
            after.related_ids.iter().any(|id| id == "untouched"),
            "unrelated related_ids entries must be preserved"
        );
    }

    #[test]
    fn consolidate_by_ids_atomic_archives_deleted_memories_and_clears_vec_rows() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("consolidate-evidence.db");
        let store = SqliteStore::new(&path, "text-embedding-3-large", 3).unwrap();

        let mut first = test_memory("topic-a", "first", Importance::Medium);
        first.embedding = Some(vec![1.0, 0.0, 0.0]);
        let first_id = first.id.clone();
        store.store(first).unwrap();

        let mut second = test_memory("topic-a", "second", Importance::Medium);
        second.embedding = Some(vec![0.0, 1.0, 0.0]);
        let second_id = second.id.clone();
        store.store(second).unwrap();

        let mut replacement = test_memory("topic-a", "merged", Importance::High);
        replacement.embedding = Some(vec![0.5, 0.5, 0.0]);
        let replacement_id = replacement.id.clone();

        store
            .consolidate_by_ids_atomic(&[first_id.clone(), second_id.clone()], replacement)
            .unwrap();

        assert!(vec::get_embedding(store.conn(), &first_id)
            .unwrap()
            .is_none());
        assert!(vec::get_embedding(store.conn(), &second_id)
            .unwrap()
            .is_none());

        let evidence = store.list_memory_evidence(&replacement_id, 10).unwrap();
        assert_eq!(evidence.len(), 3, "replacement + two deleted memories");
        assert!(evidence.iter().any(|item| item.summary == "first"));
        assert!(evidence.iter().any(|item| item.summary == "second"));

        let canonical = store.get(&replacement_id).unwrap();
        assert_eq!(canonical.support_count, 3);
    }

    /// Consolidating a canonical that already carries archived evidence
    /// (A+B → C, then C+D → E) must keep A's and B's original rows under E:
    /// deleting C cascades its `memory_evidence`, so without the carry-over
    /// the original source text was lost on the second generation.
    #[test]
    fn consolidate_by_ids_atomic_keeps_evidence_inherited_from_source_canonicals() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("consolidate-nested-evidence.db");
        let store = SqliteStore::new(&path, "text-embedding-3-large", 3).unwrap();

        let first = test_memory("topic-a", "first", Importance::Medium);
        let first_id = first.id.clone();
        store.store(first).unwrap();
        let first_created = store.get(&first_id).unwrap().created_at;
        let second = test_memory("topic-a", "second", Importance::Medium);
        let second_id = second.id.clone();
        store.store(second).unwrap();

        let merged_c = test_memory("topic-a", "merged-c", Importance::High);
        let c_id = merged_c.id.clone();
        store
            .consolidate_by_ids_atomic(&[first_id.clone(), second_id.clone()], merged_c)
            .unwrap();
        assert_eq!(store.list_memory_evidence(&c_id, 10).unwrap().len(), 3);

        let fourth = test_memory("topic-a", "fourth", Importance::Medium);
        let fourth_id = fourth.id.clone();
        store.store(fourth).unwrap();

        let mut merged_e = test_memory("topic-a", "merged-e", Importance::High);
        merged_e.related_ids = vec![c_id.clone(), "unrelated-keeper".to_string()];
        let e_id = merged_e.id.clone();
        store
            .consolidate_by_ids_atomic(&[c_id.clone(), fourth_id.clone()], merged_e)
            .unwrap();

        let evidence = store.list_all_memory_evidence_oldest_first(&e_id).unwrap();
        let summaries: Vec<&str> = evidence.iter().map(|row| row.summary.as_str()).collect();
        for expected in ["first", "second", "merged-c", "fourth", "merged-e"] {
            assert!(
                summaries.contains(&expected),
                "evidence for {expected} missing under E: {summaries:?}"
            );
        }
        assert_eq!(evidence.len(), 5, "{summaries:?}");
        let inherited_first = evidence
            .iter()
            .find(|row| row.summary == "first")
            .expect("first survives two generations");
        assert_eq!(inherited_first.content, "Content for first");
        assert_eq!(inherited_first.source_topic, "topic-a");
        assert_eq!(inherited_first.created_at, first_created);
        assert!(
            store.list_memory_evidence(&c_id, 10).unwrap().is_empty(),
            "C's rows were moved, not duplicated"
        );

        let canonical = store.get(&e_id).unwrap();
        assert_eq!(canonical.support_count, 5);
        assert_eq!(
            canonical.related_ids,
            vec!["unrelated-keeper".to_string()],
            "deleted sources are scrubbed from the replacement's related_ids"
        );
    }

    #[test]
    fn update_semantic_change_without_embedding_clears_stale_vector_row() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("update-vectors.db");
        let store = SqliteStore::new(&path, "text-embedding-3-large", 3).unwrap();

        let mut memory = test_memory("topic-a", "original", Importance::Medium);
        memory.embedding = Some(vec![1.0, 0.0, 0.0]);
        let memory_id = memory.id.clone();
        store.store(memory).unwrap();
        assert!(vec::get_embedding(store.conn(), &memory_id)
            .unwrap()
            .is_some());

        // A processed memory has its sweep flag cleared.
        store
            .conn()
            .execute(
                "UPDATE memories SET needs_vec_dedup = 0 WHERE id = ?1",
                rusqlite::params![&memory_id],
            )
            .unwrap();

        let mut fetched = store.get(&memory_id).unwrap();
        fetched.summary = "updated".to_string();
        fetched.content = "content changed enough to require a new embedding".to_string();
        store.update(&fetched).unwrap();

        assert!(
            vec::get_embedding(store.conn(), &memory_id)
                .unwrap()
                .is_none(),
            "semantic edits without a replacement embedding must not leave stale vec rows behind"
        );
        let flag: i32 = store
            .conn()
            .query_row(
                "SELECT needs_vec_dedup FROM memories WHERE id = ?1",
                rusqlite::params![&memory_id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(
            flag, 1,
            "an edit that drops the vector must schedule a replacement embedding"
        );
    }

    #[test]
    fn recent_returns_live_canonicals_even_when_newest_rows_are_dead() {
        let store = SqliteStore::in_memory().unwrap();
        let old_live = store
            .store(test_memory("t", "old live", Importance::Medium))
            .unwrap();
        for i in 0..5 {
            std::thread::sleep(std::time::Duration::from_millis(2));
            let id = store
                .store(test_memory("t", &format!("dead {i}"), Importance::Medium))
                .unwrap();
            store
                .conn()
                .execute(
                    "UPDATE memories SET status = 'deprecated' WHERE id = ?1",
                    rusqlite::params![id],
                )
                .unwrap();
        }
        // The five newest raw rows are dead; the live memory must still show.
        let recent = store.recent(3).unwrap();
        assert_eq!(
            recent.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            vec![old_live.as_str()]
        );
    }

    #[test]
    fn consolidate_snapshots_refuses_sources_edited_during_synthesis() {
        let store = SqliteStore::in_memory().unwrap();
        let a = store
            .store(test_memory("topic-a", "first", Importance::Medium))
            .unwrap();
        let b = store
            .store(test_memory("topic-a", "second", Importance::Medium))
            .unwrap();
        let snapshots = vec![store.get(&a).unwrap(), store.get(&b).unwrap()];

        // A concurrent edit lands while the LLM synthesizes.
        let mut edited = store.get(&a).unwrap();
        edited.content = "first, with a fact the synthesis never saw".to_string();
        edited.updated_at = chrono::Utc::now() + chrono::Duration::seconds(1);
        store.update(&edited).unwrap();

        let replacement = test_memory("topic-a", "merged", Importance::High);
        let err = store
            .consolidate_snapshots_atomic(&snapshots, replacement)
            .unwrap_err()
            .to_string();
        assert!(err.contains("changed during synthesis"), "{err}");
        // Nothing was deleted or inserted.
        assert_eq!(
            store.get(&a).unwrap().content,
            "first, with a fact the synthesis never saw"
        );
        assert!(store.get(&b).is_ok());
        assert_eq!(store.recent(10).unwrap().len(), 2);

        // Fresh snapshots go through.
        let snapshots = vec![store.get(&a).unwrap(), store.get(&b).unwrap()];
        let replacement = test_memory("topic-a", "merged", Importance::High);
        let old = store
            .consolidate_snapshots_atomic(&snapshots, replacement)
            .unwrap();
        assert_eq!(old.len(), 2);
        assert!(store.get(&a).is_err());
    }

    #[test]
    fn test_memory_evidence_roundtrip() {
        let store = SqliteStore::in_memory().unwrap();
        let canonical_id = store
            .store(test_memory("docker", "compose notes", Importance::High))
            .unwrap();
        let fetched = store.get(&canonical_id).unwrap();

        let evidence_id = store
            .snapshot_memory_as_evidence(&canonical_id, &fetched)
            .unwrap();
        let evidence = store.list_memory_evidence(&canonical_id, 10).unwrap();

        assert!(!evidence_id.is_empty());
        assert!(!evidence.is_empty());
        assert!(evidence
            .iter()
            .any(|item| item.canonical_id == canonical_id));
    }

    #[test]
    fn test_get_reflects_canonical_state_stats() {
        let store = SqliteStore::in_memory().unwrap();
        let canonical_id = store
            .store(test_memory("docker", "compose notes", Importance::High))
            .unwrap();
        let fetched = store.get(&canonical_id).unwrap();
        store
            .snapshot_memory_as_evidence(&canonical_id, &fetched)
            .unwrap();

        let refreshed = store.get(&canonical_id).unwrap();
        assert_eq!(
            refreshed.canonical_id.as_deref(),
            Some(canonical_id.as_str())
        );
        assert_eq!(refreshed.support_count, 2);
        assert_eq!(refreshed.merge_count, 1);
        assert!(refreshed.source_diversity >= 1.0);
    }

    #[test]
    fn test_dedup_decision_roundtrip() {
        let store = SqliteStore::in_memory().unwrap();
        let winner = store
            .store(test_memory("docker", "winner", Importance::High))
            .unwrap();
        let loser = store
            .store(test_memory("docker", "loser", Importance::High))
            .unwrap();

        let decision_id = store
            .record_dedup_decision(DedupDecision {
                id: String::new(),
                winner_id: Some(winner.clone()),
                loser_id: Some(loser.clone()),
                canonical_id: Some(winner.clone()),
                lexical_score: Some(0.91),
                embedding_score: None,
                relation: DedupRelation::Duplicate,
                confidence: 0.91,
                reason: "test".to_string(),
                operator: "manual".to_string(),
                reversible: true,
                merged_summary: Some("winner".to_string()),
                novel_facts: vec!["fact".to_string()],
                conflict_detected: false,
                payload: None,
                created_at: Utc::now(),
            })
            .unwrap();

        let decisions = store.list_dedup_decisions(Some(&winner), 10).unwrap();
        assert!(!decision_id.is_empty());
        assert_eq!(decisions.len(), 1);
        assert_eq!(decisions[0].relation, DedupRelation::Duplicate);
    }

    fn who(agent: &str, project: Option<&str>) -> crate::store::provenance::Provenance {
        crate::store::provenance::Provenance {
            agent: Some(agent.to_string()),
            project: project.map(str::to_string),
            origin: crate::store::provenance::ProvenanceOrigin::Hook,
        }
    }

    /// `(agent, project)` pairs recorded for a memory, sorted. Every row
    /// must carry the origin the `who` helper writes.
    fn contributors(store: &SqliteStore, id: &str) -> Vec<(String, String)> {
        let mut pairs: Vec<(String, String)> = store
            .provenance_for(id)
            .unwrap()
            .into_iter()
            .map(|row| {
                assert_eq!(row.origin, "hook", "origin of a row written by `who`");
                (row.agent, row.project)
            })
            .collect();
        pairs.sort();
        pairs
    }

    fn pair(agent: &str, project: &str) -> (String, String) {
        (agent.to_string(), project.to_string())
    }

    #[test]
    fn supersede_carries_the_old_contributor_forward() {
        let store = SqliteStore::in_memory().unwrap();
        let a = store
            .store(test_memory("k", "revision A", Importance::High))
            .unwrap();
        let b = store
            .store(test_memory("k", "revision B", Importance::High))
            .unwrap();
        store
            .record_provenance(&a, &who("codex", Some("app")))
            .unwrap();
        store
            .record_provenance(&b, &who("claude-code", Some("lib")))
            .unwrap();

        store.mark_superseded(&a, &b).unwrap();

        assert_eq!(
            contributors(&store, &b),
            vec![pair("claude-code", "lib"), pair("codex", "app")]
        );
        // The superseded row keeps its own record until it is pruned.
        assert_eq!(contributors(&store, &a), vec![pair("codex", "app")]);
    }

    #[test]
    fn supersede_chain_carries_contributors_to_the_tip() {
        let store = SqliteStore::in_memory().unwrap();
        let a = store
            .store(test_memory("k", "revision A", Importance::High))
            .unwrap();
        let b = store
            .store(test_memory("k", "revision B", Importance::High))
            .unwrap();
        let c = store
            .store(test_memory("k", "revision C", Importance::High))
            .unwrap();
        store.record_provenance(&a, &who("codex", None)).unwrap();
        store
            .record_provenance(&b, &who("claude-code", None))
            .unwrap();
        store
            .record_provenance(&c, &who("grok-build", None))
            .unwrap();

        store.mark_superseded(&a, &b).unwrap();
        store.mark_superseded(&b, &c).unwrap();

        assert_eq!(
            contributors(&store, &c),
            vec![
                pair("claude-code", ""),
                pair("codex", ""),
                pair("grok-build", "")
            ]
        );

        // Superseding into a row that is itself superseded lands on the tip.
        let d = store
            .store(test_memory("k", "revision D", Importance::High))
            .unwrap();
        store.record_provenance(&d, &who("cursor", None)).unwrap();
        store.mark_superseded(&d, &a).unwrap();
        assert!(contributors(&store, &c).contains(&pair("cursor", "")));
    }

    /// `new` can itself be superseded already. The old row's text was
    /// replaced by `new`, so `new` is a contributor record of its own, not
    /// only the live tip that stands for both.
    #[test]
    fn supersede_into_a_superseded_row_records_on_that_row_and_on_the_tip() {
        let store = SqliteStore::in_memory().unwrap();
        let mid = store
            .store(test_memory("k", "revision mid", Importance::High))
            .unwrap();
        let tip = store
            .store(test_memory("k", "revision tip", Importance::High))
            .unwrap();
        let old = store
            .store(test_memory("k", "revision old", Importance::High))
            .unwrap();
        store.mark_superseded(&mid, &tip).unwrap();
        store
            .record_provenance(&old, &who("cursor", Some("app")))
            .unwrap();

        store.mark_superseded(&old, &mid).unwrap();

        assert_eq!(store.canonical_id_for(&old).unwrap(), tip);
        assert_eq!(contributors(&store, &tip), vec![pair("cursor", "app")]);
        assert_eq!(contributors(&store, &mid), vec![pair("cursor", "app")]);
        assert_eq!(contributors(&store, &old), vec![pair("cursor", "app")]);

        // Pruning the tip-less middle row or the old row loses nobody.
        store.delete(&old).unwrap();
        assert_eq!(contributors(&store, &mid), vec![pair("cursor", "app")]);
    }

    #[test]
    fn contributor_of_a_superseded_memory_is_also_recorded_on_its_live_tip() {
        let store = SqliteStore::in_memory().unwrap();
        let a = store
            .store(test_memory("k", "revision A", Importance::High))
            .unwrap();
        let b = store
            .store(test_memory("k", "revision B", Importance::High))
            .unwrap();
        store.record_provenance(&a, &who("codex", None)).unwrap();
        store.mark_superseded(&a, &b).unwrap();

        // A write that resolved to the superseded row A, after the supersede.
        store
            .record_provenance_with_tip(&a, &who("claude-code", Some("lib")))
            .unwrap();

        assert_eq!(
            contributors(&store, &a),
            vec![pair("claude-code", "lib"), pair("codex", "")]
        );
        assert_eq!(
            contributors(&store, &b),
            vec![pair("claude-code", "lib"), pair("codex", "")]
        );

        // Pruning A later loses nobody.
        store.delete(&a).unwrap();
        assert_eq!(
            contributors(&store, &b),
            vec![pair("claude-code", "lib"), pair("codex", "")]
        );

        // On a live memory it is one row on that memory and nothing else.
        store
            .record_provenance_with_tip(&b, &who("grok-build", None))
            .unwrap();
        assert_eq!(store.provenance_for(&b).unwrap().len(), 3);
        // An unknown contributor records nothing anywhere.
        store
            .record_provenance_with_tip(&b, &crate::store::provenance::Provenance::default())
            .unwrap();
        assert_eq!(store.provenance_for(&b).unwrap().len(), 3);
    }

    #[test]
    fn pruned_loser_does_not_take_provenance_with_it() {
        let store = SqliteStore::in_memory().unwrap();
        let a = store
            .store(test_memory("k", "revision A", Importance::High))
            .unwrap();
        let b = store
            .store(test_memory("k", "revision B", Importance::High))
            .unwrap();
        store
            .record_provenance(&a, &who("codex", Some("app")))
            .unwrap();
        store
            .record_provenance(&b, &who("claude-code", Some("app")))
            .unwrap();
        store.mark_superseded(&a, &b).unwrap();

        store.delete(&a).unwrap();

        assert!(store.provenance_for(&a).unwrap().is_empty());
        assert_eq!(
            contributors(&store, &b),
            vec![pair("claude-code", "app"), pair("codex", "app")]
        );
    }

    #[test]
    fn consolidation_carries_contributors_to_the_replacement() {
        let store = SqliteStore::in_memory().unwrap();
        let first_id = store
            .store(test_memory("topic-a", "first", Importance::Medium))
            .unwrap();
        let second_id = store
            .store(test_memory("topic-a", "second", Importance::Medium))
            .unwrap();
        store
            .record_provenance(&first_id, &who("codex", Some("github.com/acme/app")))
            .unwrap();
        store
            .record_provenance(&second_id, &who("claude-code", Some("github.com/acme/lib")))
            .unwrap();
        // One source already carries a second contributor from an earlier merge.
        store
            .record_provenance(&second_id, &who("codex", Some("github.com/acme/lib")))
            .unwrap();
        let expected = vec![
            pair("claude-code", "github.com/acme/lib"),
            pair("codex", "github.com/acme/app"),
            pair("codex", "github.com/acme/lib"),
        ];

        let replacement = test_memory("topic-a", "merged", Importance::High);
        let replacement_id = replacement.id.clone();
        store
            .consolidate_by_ids_atomic(&[first_id.clone(), second_id.clone()], replacement)
            .unwrap();

        assert_eq!(contributors(&store, &replacement_id), expected);
        assert!(store.provenance_for(&first_id).unwrap().is_empty());
        assert!(store.provenance_for(&second_id).unwrap().is_empty());

        // A replacement without an id gets one from the store; the rows must
        // land on that id, not on the empty string.
        let third_id = store
            .store(test_memory("topic-a", "third", Importance::Medium))
            .unwrap();
        store
            .record_provenance(&third_id, &who("grok-build", None))
            .unwrap();
        let mut unnamed = test_memory("topic-a", "merged again", Importance::High);
        unnamed.id = String::new();
        store
            .consolidate_by_ids_atomic(&[replacement_id.clone(), third_id.clone()], unnamed)
            .unwrap();
        let survivors = store.get_by_topic("topic-a").unwrap();
        assert_eq!(survivors.len(), 1);
        assert!(!survivors[0].id.is_empty());
        let mut expected_after = expected;
        expected_after.push(pair("grok-build", ""));
        expected_after.sort();
        assert_eq!(contributors(&store, &survivors[0].id), expected_after);
        assert!(store.provenance_for("").unwrap().is_empty());
        assert!(store.provenance_for(&replacement_id).unwrap().is_empty());
    }

    /// The Supersede outcome of a real store: the old memory is outside
    /// the dedup time window, so the new one replaces it and must carry
    /// the old contributor.
    #[test]
    fn store_that_supersedes_carries_the_old_contributor_to_the_new_memory() {
        let store = SqliteStore::in_memory().unwrap();
        let old = test_memory_with_content(
            "rust",
            "ownership rules",
            "Rust ownership rules are fundamental to memory safety in systems programming",
            Importance::High,
        );
        let old_id = store
            .store_with_dedup_from(old, 0.85, 7, &who("codex", Some("github.com/acme/app")))
            .unwrap();
        let old_date = (Utc::now() - chrono::Duration::days(10)).to_rfc3339();
        store
            .conn
            .execute(
                "UPDATE memories SET created_at = ?1 WHERE id = ?2",
                rusqlite::params![old_date, old_id],
            )
            .unwrap();

        let new = test_memory_with_content(
            "rust",
            "ownership rules updated",
            "Rust ownership rules are fundamental to memory safety in Rust systems programming",
            Importance::High,
        );
        let new_id = store
            .store_with_dedup_from(
                new,
                0.85,
                7,
                &who("claude-code", Some("github.com/acme/lib")),
            )
            .unwrap();

        assert_ne!(new_id, old_id);
        assert_eq!(
            store.get(&old_id).unwrap().superseded_by.as_deref(),
            Some(new_id.as_str()),
            "the store took the Supersede path"
        );
        assert_eq!(
            contributors(&store, &new_id),
            vec![
                pair("claude-code", "github.com/acme/lib"),
                pair("codex", "github.com/acme/app")
            ]
        );
        assert_eq!(
            contributors(&store, &old_id),
            vec![pair("codex", "github.com/acme/app")]
        );
    }

    /// The MergeIntoMany outcome of a real store: several live memories
    /// exceed the threshold, one wins, the others are folded into it, and
    /// the incoming text is merged into the winner. The winner must end up
    /// with every loser's contributor and the incoming one.
    #[test]
    fn store_that_folds_several_duplicates_carries_every_contributor_to_the_winner() {
        let store = SqliteStore::in_memory().unwrap();
        // Identical content, stored without dedup, so all three clear the
        // threshold (FTS matches with implicit AND on every token).
        let shared = "deploys docker compose healthchecks restart";
        let mut seeded = Vec::new();
        for (agent, project) in [("codex", "app"), ("claude-code", "lib"), ("cursor", "ops")] {
            let id = store
                .store(test_memory_with_content(
                    "deploys",
                    "deploys summary",
                    shared,
                    Importance::High,
                ))
                .unwrap();
            store
                .record_provenance(&id, &who(agent, Some(project)))
                .unwrap();
            seeded.push(id);
        }

        let incoming =
            test_memory_with_content("deploys", "deploys summary", shared, Importance::High);
        let result_id = store
            .store_with_dedup_from(incoming, 0.85, 7, &who("grok-build", Some("infra")))
            .unwrap();

        assert!(
            seeded.contains(&result_id),
            "the write resolved to a winner"
        );
        let losers: Vec<&String> = seeded.iter().filter(|id| **id != result_id).collect();
        assert_eq!(losers.len(), 2);
        for loser in &losers {
            assert_eq!(
                store.get(loser).unwrap().superseded_by.as_deref(),
                Some(result_id.as_str()),
                "the store took the MergeIntoMany path"
            );
            // A loser keeps its own single row.
            assert_eq!(contributors(&store, loser).len(), 1);
        }
        assert_eq!(
            contributors(&store, &result_id),
            vec![
                pair("claude-code", "lib"),
                pair("codex", "app"),
                pair("cursor", "ops"),
                pair("grok-build", "infra"),
            ]
        );
    }

    #[test]
    fn n_merge_carries_the_losers_contributors_to_the_winner() {
        let store = SqliteStore::in_memory().unwrap();
        let winner = store
            .store(test_memory("k", "winner", Importance::High))
            .unwrap();
        let first = store
            .store(test_memory("k", "first loser", Importance::High))
            .unwrap();
        let second = store
            .store(test_memory("k", "second loser", Importance::High))
            .unwrap();
        store
            .record_provenance(&winner, &who("codex", Some("app")))
            .unwrap();
        store
            .record_provenance(&first, &who("claude-code", Some("lib")))
            .unwrap();
        store
            .record_provenance(&second, &who("cursor", None))
            .unwrap();
        store
            .record_provenance(&second, &who("codex", Some("app")))
            .unwrap();

        let folded = store
            .apply_n_merge(&winner, &[first.clone(), second.clone()])
            .unwrap();
        assert_eq!(folded, 2);

        assert_eq!(
            contributors(&store, &winner),
            vec![
                pair("claude-code", "lib"),
                pair("codex", "app"),
                pair("cursor", "")
            ]
        );
        assert_eq!(
            contributors(&store, &first),
            vec![pair("claude-code", "lib")]
        );
    }

    /// The contributor is written in the transaction of the memory write:
    /// when that write fails, the memory is not stored either.
    #[test]
    fn failed_provenance_write_rolls_back_the_memory_write() {
        let store = SqliteStore::in_memory().unwrap();
        store
            .conn
            .execute_batch("ALTER TABLE memory_provenance RENAME TO memory_provenance_away")
            .unwrap();
        let memory = || {
            test_memory_with_content(
                "rust",
                "ownership rules",
                "Rust ownership rules are fundamental to memory safety",
                Importance::High,
            )
        };

        let result = store.store_with_dedup_from(memory(), 0.85, 7, &who("codex", Some("app")));

        assert!(result.is_err(), "the provenance write must fail the store");
        assert!(store.conn.is_autocommit(), "the transaction was closed");
        let count = |table: &str| -> i64 {
            store
                .conn
                .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| r.get(0))
                .unwrap()
        };
        assert_eq!(count("memories"), 0, "no memory row survives");
        assert_eq!(count("memory_provenance_away"), 0);

        // With the table back the same store succeeds and records the row.
        store
            .conn
            .execute_batch("ALTER TABLE memory_provenance_away RENAME TO memory_provenance")
            .unwrap();
        let id = store
            .store_with_dedup_from(memory(), 0.85, 7, &who("codex", Some("app")))
            .unwrap();
        assert_eq!(count("memories"), 1);
        assert_eq!(contributors(&store, &id), vec![pair("codex", "app")]);
    }

    #[test]
    fn test_list_canonical_memories_filters_superseded() {
        let store = SqliteStore::in_memory().unwrap();
        let winner = store
            .store(test_memory("docker", "winner", Importance::High))
            .unwrap();
        let loser = store
            .store(test_memory("docker", "loser", Importance::High))
            .unwrap();

        store.mark_superseded(&loser, &winner).unwrap();

        let canonicals = store.list_canonical_memories(10).unwrap();
        assert_eq!(canonicals.len(), 1);
        assert_eq!(canonicals[0].id, winner);
    }

    #[test]
    fn test_mark_superseded_flattens_transitive_chain() {
        // STORE-1 regression: a depth-≥2 supersede chain A→B→C must keep every
        // predecessor resolving to the LIVE tip C — not the now-superseded middle
        // B. Pre-fix, `mark_superseded` only re-pointed the immediate loser, so
        // `canonical_id_for(A)` stayed pinned to B forever and recall could serve
        // the stale middle revision as authoritative.
        let store = SqliteStore::in_memory().unwrap();
        let a = store
            .store(test_memory("k", "revision A", Importance::High))
            .unwrap();
        let b = store
            .store(test_memory("k", "revision B", Importance::High))
            .unwrap();
        let c = store
            .store(test_memory("k", "revision C", Importance::High))
            .unwrap();

        // A superseded by B, then B superseded by C (the depth-2 case).
        store.mark_superseded(&a, &b).unwrap();
        store.mark_superseded(&b, &c).unwrap();

        // Every node in the chain flattens to the live tip C.
        assert_eq!(
            store.canonical_id_for(&a).unwrap(),
            c,
            "predecessor A must flatten to tip C, not the stale middle B"
        );
        assert_eq!(store.canonical_id_for(&b).unwrap(), c);
        assert_eq!(store.canonical_id_for(&c).unwrap(), c);

        // And canonical collapse surfaces only the live tip.
        let canonicals = store.list_canonical_memories(10).unwrap();
        assert_eq!(canonicals.len(), 1);
        assert_eq!(canonicals[0].id, c);
    }

    #[test]
    fn test_canonical_id_for_resolves_legacy_unflattened_chain() {
        // STORE-1 legacy path (codex R2 #1): a DB written before the chain-
        // flattening fix can hold an unflattened chain where the one-hop lookup
        // for a predecessor returns the stale middle. `canonical_id_for` is
        // transitive, so it must still walk to the live tip — letting recall and
        // every other reader resolve the memory on an upgraded DB instead of
        // surfacing/dropping the superseded middle.
        let store = SqliteStore::in_memory().unwrap();
        let a = store
            .store(test_memory("k", "revision A", Importance::High))
            .unwrap();
        let b = store
            .store(test_memory("k", "revision B", Importance::High))
            .unwrap();
        let c = store
            .store(test_memory("k", "revision C", Importance::High))
            .unwrap();
        store.mark_superseded(&a, &b).unwrap();
        store.mark_superseded(&b, &c).unwrap();

        // Simulate a legacy unflattened row: re-point A back to the middle B as a
        // pre-fix DB would have left it (undo the post-fix eager flatten). The
        // one-hop state now reads A→B, B→C — exactly the partially-flattened shape
        // codex R2 #1 described.
        store
            .conn
            .execute(
                "UPDATE memory_canonical_state SET canonical_id = ?1 WHERE memory_id = ?2",
                rusqlite::params![b, a],
            )
            .unwrap();
        assert_eq!(
            store.canonical_id_one_hop(&a).unwrap(),
            b,
            "legacy row is A→B"
        );

        // Transitive resolution still walks A→B→C to the live tip.
        assert_eq!(
            store.canonical_id_for(&a).unwrap(),
            c,
            "legacy unflattened A must transitively resolve to live tip C"
        );
        assert_eq!(store.canonical_id_for(&b).unwrap(), c);
        assert_eq!(store.canonical_id_for(&c).unwrap(), c);
    }

    #[test]
    fn test_canonical_id_for_terminates_on_corrupt_cycle() {
        // The transitive resolver must never loop on a corrupt 2-cycle.
        let store = SqliteStore::in_memory().unwrap();
        let x = store
            .store(test_memory("k", "x", Importance::High))
            .unwrap();
        let y = store
            .store(test_memory("k", "y", Importance::High))
            .unwrap();
        store
            .conn
            .execute(
                "INSERT OR REPLACE INTO memory_canonical_state(memory_id, canonical_id) VALUES (?1, ?2), (?2, ?1)",
                rusqlite::params![x, y],
            )
            .unwrap();
        // Returns *some* id from the cycle without hanging or panicking.
        let resolved = store.canonical_id_for(&x).unwrap();
        assert!(resolved == x || resolved == y);
    }

    #[test]
    fn test_canonical_id_for_resolves_chain_longer_than_old_cap() {
        // STORE-1 (codex R3 #2): the resolver must reach the tip of an unflattened
        // legacy chain LONGER than the old fixed 64-hop cap, not stop partway and
        // return a still-superseded middle.
        let store = SqliteStore::in_memory().unwrap();
        let n = 80usize;
        let ids: Vec<String> = (0..n)
            .map(|i| {
                store
                    .store(test_memory("k", &format!("rev {i}"), Importance::High))
                    .unwrap()
            })
            .collect();
        // Manually link each id one hop to the next — a legacy unflattened chain
        // id[0]→id[1]→…→id[n-1] that the eager flatten would never have produced.
        for i in 0..n - 1 {
            store
                .conn
                .execute(
                    "INSERT OR REPLACE INTO memory_canonical_state(memory_id, canonical_id) VALUES (?1, ?2)",
                    rusqlite::params![ids[i], ids[i + 1]],
                )
                .unwrap();
        }
        // The tail is its own tip; the head resolves the full >64-hop walk to it.
        assert_eq!(store.canonical_id_for(&ids[0]).unwrap(), ids[n - 1]);
    }

    #[test]
    fn test_stm_to_ltm_promotion() {
        let store = SqliteStore::in_memory().unwrap();
        let mem = test_memory("test", "frequently accessed", Importance::Medium);
        // Medium → STM
        assert_eq!(mem.layer, MemoryLayer::STM);
        let id = store.store(mem).unwrap();

        // Access 6 times
        for _ in 0..6 {
            store.record_access(&id).unwrap();
        }

        // Should be promoted to LTM
        let fetched = store.get(&id).unwrap();
        assert_eq!(fetched.layer, MemoryLayer::LTM);
        assert_eq!(fetched.access_count, 6);
    }

    #[test]
    fn test_stm_to_ltm_promotion_uses_survival_curve_threshold() {
        let store = SqliteStore::in_memory().unwrap();
        let mut mem = test_memory("test", "cluster-guided promotion", Importance::Medium);
        mem.cluster_id = Some(7);
        let id = store.store(mem).unwrap();

        let curve = crate::search::survival::SurvivalCurve {
            steps: vec![(0.0, 1.0), (14.0, 0.4)],
            event_count: 20,
            total_count: 25,
            median_survival: Some(14.0),
        };
        store
            .conn()
            .execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?1, ?2)",
                rusqlite::params!["survival_curve:7", serde_json::to_string(&curve).unwrap()],
            )
            .unwrap();

        for _ in 0..4 {
            store.record_access(&id).unwrap();
        }

        let fetched = store.get(&id).unwrap();
        assert_eq!(fetched.layer, MemoryLayer::LTM);
        assert_eq!(fetched.access_count, 4);
    }

    /// Regression: once a merged canonical passes the 10KB cap, every
    /// subsequent merge must still surface its new facts in `content`.
    /// Before v0.21.0 the cap truncated from the end, so new merges bumped
    /// `merge_count` but lost the actual evidence — long-lived canonicals
    /// silently stopped growing. Keep-tail makes the most recent merge
    /// observable; the `[merged on ...]` timestamp and the newest unique
    /// lines are preserved.
    #[test]
    fn merge_content_cap_keeps_tail_not_head() {
        let store = SqliteStore::in_memory().unwrap();

        // Seed with near-cap content so the first merge pushes us over.
        let base_line = "background context line ";
        let mut bulky = String::new();
        while bulky.len() < 10_200 {
            bulky.push_str(base_line);
            bulky.push('\n');
        }

        let first = test_memory_with_content("rust", "ownership", &bulky, Importance::High);
        let id1 = store.store_with_dedup(first, 0.85, 7).unwrap();

        // A near-duplicate merge that carries a *distinct* new fact. The
        // fact must survive the cap — that's the whole point of merging.
        let second_content = format!("{bulky}\nunique-fact-needle-abc");
        let second = test_memory_with_content(
            "rust",
            "ownership update",
            &second_content,
            Importance::High,
        );
        let id2 = store.store_with_dedup(second, 0.85, 7).unwrap();
        assert_eq!(id1, id2, "expected merge, not a new row");

        let merged = store.get(&id1).unwrap();
        assert!(
            merged.content.len() <= 10_000,
            "content must respect 10KB cap, got {}",
            merged.content.len()
        );
        assert!(
            merged.content.contains("unique-fact-needle-abc"),
            "newest merged fact must survive the cap (keep-tail); \
             if this asserts, the truncation reverted to keep-head"
        );
    }

    #[test]
    fn list_all_memory_evidence_oldest_first_returns_full_history_ordered() {
        // Guards Agent A adversarial finding A-2: resummerize was calling
        // list_memory_evidence(id, 1_000) which silently truncated and
        // returned newest-first. The new method must return every row and
        // order by imported_at ASC so `build_prompt`'s "oldest first"
        // promise matches reality.
        let store = SqliteStore::in_memory().unwrap();
        let canonical =
            test_memory_with_content("history", "evidence-history", "seed", Importance::Medium);
        let canonical_id = store.store(canonical).unwrap();

        // Insert 5 evidence rows with explicit monotonically-increasing
        // imported_at (not just now() — the sort is strictly timestamped).
        let base = Utc::now();
        for i in 0..5 {
            let ev = MemoryEvidence {
                id: String::new(),
                canonical_id: canonical_id.clone(),
                memory_id: Some(format!("src-{i}")),
                source_topic: "history".to_string(),
                summary: format!("summary-{i}"),
                content: format!("fact-{i}"),
                keywords: vec![],
                source: Source::Manual,
                created_at: base + chrono::Duration::seconds(i as i64),
                imported_at: base + chrono::Duration::seconds(i as i64),
            };
            store.add_memory_evidence(ev).unwrap();
        }

        let all = store
            .list_all_memory_evidence_oldest_first(&canonical_id)
            .unwrap();
        // store() may insert an initial seed evidence row representing the
        // canonical's own first content; that row's imported_at is at or
        // before our explicit insertions, so it (if present) appears first.
        assert!(
            all.len() >= 5,
            "no silent truncation: expected ≥5 explicit rows, got {}",
            all.len()
        );
        // Filter to only our explicit fact-{i} rows for ordering check.
        let facts: Vec<&str> = all
            .iter()
            .filter(|e| e.content.starts_with("fact-"))
            .map(|e| e.content.as_str())
            .collect();
        assert_eq!(facts.len(), 5, "all 5 explicit rows must be present");
        for (i, content) in facts.iter().enumerate() {
            assert_eq!(
                *content,
                format!("fact-{i}"),
                "explicit rows must be oldest-first by imported_at ASC"
            );
        }
    }

    /// F6 D-M1: verify `SqliteStore::new` applies the full pragma set —
    /// not just WAL+FK. Regression guard against the recall-fallback
    /// `SQLITE_BUSY` storm where non-pool conns had `busy_timeout=0`.
    #[test]
    fn new_applies_full_pragma_set() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("pragma-check.db");
        let store = SqliteStore::new(&path, "text-embedding-3-large", 8).unwrap();
        let conn = store.conn();

        let journal_mode: String = conn
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap();
        assert_eq!(
            journal_mode.to_lowercase(),
            "wal",
            "journal_mode must be WAL"
        );

        let synchronous: i64 = conn
            .query_row("PRAGMA synchronous", [], |r| r.get(0))
            .unwrap();
        assert_eq!(synchronous, 1, "synchronous must be NORMAL (1)");

        let busy_timeout: i64 = conn
            .query_row("PRAGMA busy_timeout", [], |r| r.get(0))
            .unwrap();
        assert_eq!(busy_timeout, 5000, "busy_timeout must be 5000ms");

        let foreign_keys: i64 = conn
            .query_row("PRAGMA foreign_keys", [], |r| r.get(0))
            .unwrap();
        assert_eq!(foreign_keys, 1, "foreign_keys must be ON");
    }

    /// F6 D-M1: same check for `in_memory()`. WAL is a no-op on
    /// `:memory:` (SQLite silently falls back to `memory`), but the
    /// other three pragmas must still apply.
    #[test]
    fn in_memory_applies_full_pragma_set() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();

        let synchronous: i64 = conn
            .query_row("PRAGMA synchronous", [], |r| r.get(0))
            .unwrap();
        assert_eq!(synchronous, 1, "synchronous must be NORMAL (1)");

        let busy_timeout: i64 = conn
            .query_row("PRAGMA busy_timeout", [], |r| r.get(0))
            .unwrap();
        assert_eq!(busy_timeout, 5000, "busy_timeout must be 5000ms");

        let foreign_keys: i64 = conn
            .query_row("PRAGMA foreign_keys", [], |r| r.get(0))
            .unwrap();
        assert_eq!(foreign_keys, 1, "foreign_keys must be ON");
    }

    /// A failed index save leaves what the closure did off disk, so the
    /// batch removal must report `false` (nothing written), not `true`.
    #[test]
    fn hnsw_batch_removal_reports_false_when_the_index_save_fails() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("hnsw-save-fail.db");
        let store = SqliteStore::new(&path, "text-embedding-3-large", 3).unwrap();
        // A directory where the metadata temp file goes makes `save` fail.
        let meta_tmp = store.hnsw_path().with_extension("usearch.meta.tmp");
        std::fs::create_dir_all(&meta_tmp).unwrap();

        assert!(
            !store.remove_unvectored_from_hnsw(&["no-vector-row"], true),
            "a failed save must not count as written"
        );
        assert!(crate::store::hnsw::HnswIndex::is_dirty(&store.hnsw_path()));
    }

    /// A failure inside the prune transaction rolls it back: the connection
    /// is not left inside an open transaction, and the next call works.
    #[test]
    fn prune_memories_only_rolls_back_on_a_failure_inside_the_transaction() {
        let store = SqliteStore::in_memory().unwrap();
        let id = store
            .store(test_memory("prune", "weak", Importance::Low))
            .unwrap();
        store
            .conn()
            .execute_batch(
                "CREATE TEMP TRIGGER fail_prune BEFORE DELETE ON memories
                 BEGIN SELECT RAISE(ABORT, 'injected prune failure'); END",
            )
            .unwrap();

        let err = store
            .prune_memories_only(2.0, false)
            .expect_err("the injected failure must surface");
        assert!(err.to_string().contains("injected prune failure"), "{err}");
        assert!(
            store.conn().is_autocommit(),
            "the transaction must be rolled back, not left open"
        );
        assert!(
            store.get(&id).is_ok(),
            "the memory must survive the rollback"
        );

        store
            .conn()
            .execute_batch("DROP TRIGGER fail_prune")
            .unwrap();
        assert_eq!(store.prune_memories_only(2.0, false).unwrap(), 1);
        assert!(store.get(&id).is_err());
    }

    /// A failure inside the decay savepoint rolls back to it and releases it.
    #[test]
    fn apply_decay_releases_its_savepoint_on_a_failure() {
        let store = SqliteStore::in_memory().unwrap();
        store
            .store(test_memory("decay", "row", Importance::Low))
            .unwrap();
        store
            .conn()
            .execute_batch(
                "CREATE TEMP TRIGGER fail_decay BEFORE INSERT ON metadata
                 WHEN NEW.key = 'last_decay_at'
                 BEGIN SELECT RAISE(ABORT, 'injected decay failure'); END",
            )
            .unwrap();

        let err = store
            .apply_decay()
            .expect_err("the injected failure must surface");
        assert!(err.to_string().contains("injected decay failure"), "{err}");
        assert!(
            store.conn().is_autocommit(),
            "the savepoint must be released, not left open"
        );

        store
            .conn()
            .execute_batch("DROP TRIGGER fail_decay")
            .unwrap();
        store.apply_decay().expect("the connection is usable again");
    }
}
