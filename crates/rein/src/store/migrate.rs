use crate::config::ReinConfig;
use crate::search::chunker::semantic_chunk;
use crate::store::SqliteStore;
use crate::types::error::ReinResult;
use crate::types::{
    Importance, Memory, MemoryLayer, MemoryStatus, MemoryStore, MemoryTier, Source,
};

/// Report summarizing a QMD migration run.
pub struct MigrationReport {
    pub documents_read: usize,
    pub chunks_created: usize,
    pub embeddings_generated: usize,
    pub errors: usize,
}

impl std::fmt::Display for MigrationReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Migration complete: {} documents -> {} chunks, {} embeddings, {} errors",
            self.documents_read, self.chunks_created, self.embeddings_generated, self.errors
        )
    }
}

/// A single document read from the QMD database.
struct QmdDocument {
    collection: String,
    title: String,
    content: String,
}

/// Migrate data from a QMD SQLite database into the rein memory store.
///
/// QMD schema:
///   documents: id, collection, path, title, hash, active
///   content: hash PK, doc TEXT
pub async fn migrate_from_qmd<E: crate::types::Embedder>(
    qmd_path: &std::path::Path,
    store: &SqliteStore,
    config: &ReinConfig,
    embedder: Option<&E>,
) -> anyhow::Result<MigrationReport> {
    // A hub imports nothing; refused before the source is opened. The scope
    // is held for the whole import, so that `store` does not ask again
    // inside each chunk's savepoint: a read there, ahead of the insert,
    // makes the insert fail at once while another process holds the write
    // lock, where it otherwise waits.
    let _hub = store.guard_memory_write()?;
    // 1. Open QMD SQLite (read-only)
    let qmd_conn = rusqlite::Connection::open_with_flags(
        qmd_path,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
    )?;

    // 2. Read all active documents with content
    let mut stmt = qmd_conn.prepare(
        "SELECT d.collection, d.title, c.doc FROM documents d JOIN content c ON d.hash = c.hash WHERE d.active = 1",
    )?;

    let documents: Vec<QmdDocument> = stmt
        .query_map([], |row| {
            Ok(QmdDocument {
                collection: row.get(0)?,
                title: row.get(1)?,
                content: row.get(2)?,
            })
        })?
        .filter_map(|r| match r {
            Ok(m) => Some(m),
            Err(e) => {
                tracing::warn!("failed to deserialize memory row: {e}");
                None
            }
        })
        .collect();

    let total = documents.len();
    let mut report = MigrationReport {
        documents_read: total,
        chunks_created: 0,
        embeddings_generated: 0,
        errors: 0,
    };

    // 3. For each document, chunk and store
    for (idx, doc) in documents.iter().enumerate() {
        let chunks = semantic_chunk(
            &doc.content,
            config.chunking.max_tokens,
            config.chunking.overlap_percent,
        );

        // Optionally batch-embed the chunks
        let embeddings: Option<Vec<Vec<f32>>> = if let Some(emb) = embedder {
            let chunk_refs: Vec<&str> = chunks.iter().map(|s| s.as_str()).collect();
            let mut all_embeddings: Vec<Vec<f32>> = Vec::with_capacity(chunks.len());
            for batch in chunk_refs.chunks(100) {
                match emb.embed_batch(batch).await {
                    // A response with the wrong number of vectors would
                    // shift every later chunk onto another chunk's vector.
                    Ok(batch_embs) if batch_embs.len() != batch.len() => {
                        tracing::warn!(
                            "Embedding batch returned {} vectors for {} chunks",
                            batch_embs.len(),
                            batch.len()
                        );
                        report.errors += 1;
                        all_embeddings.extend(std::iter::repeat_with(Vec::new).take(batch.len()));
                    }
                    Ok(batch_embs) => {
                        report.embeddings_generated += batch_embs.len();
                        all_embeddings.extend(batch_embs);
                    }
                    Err(e) => {
                        tracing::warn!("Embedding batch failed: {e}");
                        report.errors += 1;
                        all_embeddings.extend(std::iter::repeat_with(Vec::new).take(batch.len()));
                    }
                }
            }
            Some(all_embeddings)
        } else {
            None
        };

        for (chunk_idx, chunk) in chunks.iter().enumerate() {
            let now = chrono::Utc::now();
            let importance = Importance::Medium;
            let embedding = embeddings
                .as_ref()
                .and_then(|embs| embs.get(chunk_idx))
                .filter(|e| !e.is_empty())
                .cloned();

            let memory = Memory {
                id: ulid::Ulid::new().to_string(),
                layer: MemoryLayer::STM,
                topic: doc.collection.clone(),
                summary: doc.title.clone(),
                content: chunk.clone(),
                keywords: vec![],
                importance,
                source: Source::Migration,
                strength: 1.0,
                decay_lambda: config.decay.base_lambda * importance.decay_factor(),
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
                embedding,
                tier: MemoryTier::Warm,
                cluster_id: None,
                archival_summary: None,
                archival_summary_at: None,
                archival_summary_version: None,
                created_at: now,
                updated_at: now,
                last_accessed: now,
            };

            match store.store(memory) {
                Ok(_) => report.chunks_created += 1,
                Err(e) => {
                    tracing::warn!("Failed to store chunk: {e}");
                    report.errors += 1;
                }
            }
        }

        println!("[{}/{}] Migrated: {}", idx + 1, total, doc.title);
    }

    Ok(report)
}

/// Report summarizing a reindex run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReindexReport {
    pub total: usize,
    pub embedded: usize,
    pub errors: usize,
    /// Staged rows not published because the memory changed (or vanished)
    /// between embedding and the index swap; they are flagged for the next
    /// vec_dedup pass.
    pub skipped_changed: usize,
    /// Live memories left without a vector by the swap (written while the
    /// reindex was staging, or skipped above) and flagged
    /// `needs_vec_dedup = 1` so the next vec_dedup pass re-embeds them.
    pub flagged_for_retry: usize,
    /// Memories the embedding provider refuses on their own (see
    /// [`crate::embed::unembeddable`]). They have no vector in the new
    /// index and are not counted in `errors`.
    pub unembeddable: usize,
}

impl std::fmt::Display for ReindexReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Reindex complete: {}/{} memories embedded, {} errors, {} skipped (changed during reindex), {} flagged for re-embedding",
            self.embedded, self.total, self.errors, self.skipped_changed, self.flagged_for_retry
        )?;
        if self.unembeddable > 0 {
            write!(
                f,
                ", {} refused by the embedding provider (full-text only)",
                self.unembeddable
            )?;
        }
        Ok(())
    }
}

/// SHA-256 of the enriched text that was embedded; stored beside each staged
/// row so the swap can prove the memory is unchanged.
pub(crate) fn enriched_text_hash(text: &str) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

/// Re-embed all existing memories with the current embedding model.
///
/// 1. Rebuilds the vector index (drops old vec_memories, creates new with current dims)
/// 2. Fetches all memories and batch-embeds them
/// 3. Clears the embed_cache (old model's cache)
/// Which memories a reindex re-embeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReindexScope {
    /// Every row, as `rein migrate --reindex` always did.
    All,
    /// `status IN ('active', 'updated')` only: what warmup's automatic model
    /// migration covers. Deprecated rows get no vector (they are filtered out
    /// of vector recall anyway and must not crowd HNSW candidates).
    Live,
}

impl ReindexScope {
    /// Whether a memory with this `memories.status` belongs to the scope.
    /// Mirrors `sql_filter`; used by the swap to drop rows whose status
    /// changed while their embeddings were being computed.
    pub(crate) fn includes_status(self, status: &str) -> bool {
        match self {
            Self::All => true,
            Self::Live => matches!(status, "active" | "updated"),
        }
    }

    fn sql_filter(self) -> &'static str {
        match self {
            Self::All => "",
            Self::Live => " WHERE status IN ('active', 'updated')",
        }
    }

    /// `WHERE` clause for id-ordered paging (`?1` = last id seen).
    fn page_filter(self) -> &'static str {
        match self {
            Self::All => " WHERE id > ?1",
            Self::Live => " WHERE status IN ('active', 'updated') AND id > ?1",
        }
    }
}

pub async fn reindex(store: &SqliteStore, config: &ReinConfig) -> anyhow::Result<ReindexReport> {
    let embedder = crate::embed::create_embedder(config).ok_or_else(|| {
        anyhow::anyhow!("no embedding provider configured (set provider and API key)")
    })?;
    reindex_with_embedder(store, config, &embedder, ReindexScope::All).await
}

/// Lock file serializing reindex runs against one physical database across
/// processes (warmup migrations and `migrate --reindex` alike).
fn reindex_lock_path(db_path: &std::path::Path) -> std::path::PathBuf {
    crate::ops::adaptive::database_lock_path(db_path, ".reindex.lock")
}

/// [`reindex`] with an explicit provider (warmup's model migration and tests
/// inject theirs) and scope.
pub async fn reindex_with_embedder(
    store: &SqliteStore,
    config: &ReinConfig,
    embedder: &crate::embed::EmbedderKind,
    scope: ReindexScope,
) -> anyhow::Result<ReindexReport> {
    use crate::store::schema;
    use crate::types::Embedder as _;

    // One reindex per database at a time: two processes racing through the
    // shared `embed_staging` table could interleave batches from different
    // models and stamp the mixture as one model.
    let _reindex_lock = if store.db_path().to_str() == Some(":memory:") {
        None
    } else {
        match crate::ops::adaptive::SingleFlightLock::try_acquire(
            &reindex_lock_path(store.db_path()),
            std::time::SystemTime::now(),
        ) {
            Ok(Some(lock)) => Some(lock),
            Ok(None) => anyhow::bail!(
                "another reindex is in progress for this database; vector index NOT modified"
            ),
            Err(e) => {
                anyhow::bail!("cannot acquire the reindex lock: {e}; vector index NOT modified")
            }
        }
    };

    let test_result = embedder.embed("health check").await;
    if let Err(e) = test_result {
        return Err(anyhow::anyhow!(
            "embedding health check failed: {e}. Vector index NOT modified."
        ));
    }

    let (total, embedded, errors) =
        stage_reindex_embeddings(store, config, embedder, scope, _reindex_lock.as_ref()).await?;
    // No early return on `total == 0`: the swap below still has to run so
    // the vector table, its old-model rows and the provenance stamp move
    // to the configured model (codex round-11 P2).
    // `errors` counts failures that may be transient (outage, rate limit,
    // storage): publishing a partial index over them would silently drop
    // vectors, so those still abort. A memory the provider refuses on its
    // own is not in that count — it is recorded as unembeddable during
    // staging and the swap goes ahead without it; otherwise one such memory
    // would discard the whole re-embedding on every attempt and leave the
    // store on the old model for good.
    if errors > 0 {
        let _ = store
            .conn()
            .execute_batch("DROP TABLE IF EXISTS embed_staging;");
        anyhow::bail!("embedding failed for {errors}/{total} memories; vector index NOT modified");
    }

    let provenance = format!(
        "{}:{}",
        config.embedding_model(),
        config.embedding.dimensions
    );
    let unembeddable = crate::embed::unembeddable::count(store.conn(), &provenance);
    if unembeddable > 0 {
        tracing::warn!(
            unembeddable,
            "reindex: the embedding provider refuses these memories; they are left without a \
             vector (full-text only) until their text or the embedding model changes"
        );
    }
    let swap = schema::replace_vector_index_from_staging_validated(
        store.conn(),
        config.embedding.dimensions,
        Some(&provenance),
        scope,
    )?;
    let skipped_changed = swap.skipped_changed;
    let flagged_for_retry = swap.flagged_for_retry;
    // The vector table just changed; until the rebuild at the end succeeds
    // the on-disk HNSW is stale. Flag it now so an interruption in the
    // cluster reset below still leaves the index marked for rebuild.
    if store.db_path().to_str() != Some(":memory:") {
        crate::store::hnsw::HnswIndex::mark_dirty(&store.db_path().with_extension(""));
    }

    // 6. The embedding space just changed wholesale while the row COUNT
    // stayed identical, so the #17 count-delta recluster cadence gate
    // would otherwise skip HDBSCAN indefinitely — and every
    // cluster-derived surface (memories.cluster_id fallback in recall,
    // cluster_centroids in dedup assignment, per-cluster survival
    // curves, cluster-scoped alpha / shadow-fusion / dedup-threshold
    // maps) would keep serving labels learned in the OLD space until
    // then. Clear them all: the next adaptive pass reclusters
    // unconditionally (`should_recluster` on an empty map) and rebuilds
    // in the new space; until then lookups degrade to the global
    // fallbacks, which is correct — old-space cluster geometry is
    // meaningless against new-space embeddings.
    //
    // Ordering (codex R11): this reset runs IMMEDIATELY after the swap,
    // BEFORE the slow HNSW/Tantivy rebuild below — a live server (or an
    // interruption during that rebuild) must not keep serving old-space
    // cluster labels for the minutes the rebuild can take. The churn
    // credit itself rides inside `replace_vector_index_from_staging`'s
    // savepoint (codex R10), so even dying right here leaves the cadence
    // gate re-armed and the next adaptive pass self-heals (codex R8).
    //
    // Within the reset, the SNAPSHOT generation bump commits FIRST and the
    // SQL row clears second (codex R14): a concurrent adaptive HDBSCAN run
    // on the old vectors re-checks the persisted `cluster_version` inside
    // its write savepoint right before committing its labels. SQLite's
    // single-writer serialization then leaves it only two outcomes — it
    // serializes after the bump (guard sees the new generation → aborts),
    // or it commits entirely before this reset (the SQL clears below wipe
    // its rows). Clears-first would open a third interleaving where the
    // stale run passes its guard pre-bump and repopulates the rows
    // post-clear.
    if let Some(mut state) = crate::store::adaptive::AdaptiveState::restore_snapshot(store.conn()) {
        state.memory_clusters.clear();
        state.clear_cluster_scoped_learned_state();
        state.canonical_length_stats.clear();
        state.last_recluster_embedding_count = 0;
        state.last_recluster_embedding_write_seq = 0;
        // The cleared map IS a new clustering generation: bumping
        // cluster_version makes this reset dominate `save_snapshot`'s CAS
        // merge, so an adaptive pipeline writer that loaded its snapshot
        // BEFORE the reindex cannot merge old-space `memory_clusters` /
        // cluster-scoped weights back in. Bump by TWO (codex R8): a
        // concurrent adaptive pass that loaded generation N and reclusters
        // on pre-reindex embeddings saves N+1 — with a +1 reset it would
        // TIE and its `we_reclustered` wholesale-replace could overwrite
        // this reset with old-space labels. A single-step writer can never
        // tie N+2. centroid_version tracks it as in
        // `run_hdbscan_clustering`.
        state.cluster_version += 2;
        state.centroid_version = state.cluster_version;
        state.version += 1;
        if let Err(e) = state.save_snapshot(store.conn()) {
            // Fail loud (codex R5): with the old snapshot intact
            // (non-empty `memory_clusters`, matching baselines, and a
            // churn counter the bulk swap never bumped), the cadence gate
            // would skip HDBSCAN indefinitely on old-space labels.
            // `save_snapshot` already retried its CAS merge internally,
            // so a persistent failure here is a real storage problem.
            anyhow::bail!(
                "reindex embedded {embedded}/{total} memories and swapped the vector index, \
                 but persisting the cluster-state reset failed: {e}. Re-run \
                 `rein migrate --reindex` so the adaptive engine reclusters in the new \
                 embedding space."
            );
        }
    }
    let sql_reset: ReinResult<()> = (|| {
        store.conn().execute_batch("BEGIN")?;
        store
            .conn()
            .execute("UPDATE memories SET cluster_id = NULL", [])?;
        store.conn().execute("DELETE FROM cluster_centroids", [])?;
        store
            .conn()
            .execute("DELETE FROM metadata WHERE key LIKE 'survival_curve:%'", [])?;
        store.conn().execute_batch("COMMIT")?;
        Ok(())
    })();
    if let Err(e) = sql_reset {
        let _ = store.conn().execute_batch("ROLLBACK");
        // Fail loud (codex R5): the new embeddings are committed, but old-
        // space cluster rows survived. The bulk swap bypassed
        // `insert_embedding`, so the churn counter did not move either —
        // nothing would ever force the recluster.
        anyhow::bail!(
            "reindex embedded {embedded}/{total} memories and swapped the vector index, \
             but clearing stale cluster rows failed: {e}. Re-run `rein migrate --reindex` \
             so recall/dedup stop using cluster labels from the old embedding space."
        );
    }

    // 7. Rebuild the HNSW side index from fresh data (after the cluster
    // reset above — codex R11 ordering). The lexical index does not depend
    // on the embedding model: only the explicit `rein migrate --reindex`
    // (`ReindexScope::All`) keeps its historical full rebuild, warmup's
    // automatic Live migration leaves the Tantivy index it already handled
    // alone (codex round-18 P2).
    let hnsw_path = store.db_path().with_extension("");
    let _ = std::fs::remove_file(hnsw_path.with_extension("usearch"));
    let _ = std::fs::remove_file(hnsw_path.with_extension("usearch.meta"));
    crate::search::warmup::populate_hnsw(store, config);
    if scope == ReindexScope::All {
        let tantivy_path = store.db_path().with_extension("tantivy");
        let _ = std::fs::remove_dir_all(&tantivy_path);
        crate::search::warmup::populate_tantivy(store);
    }

    Ok(ReindexReport {
        total,
        embedded,
        errors,
        skipped_changed,
        flagged_for_retry,
        unembeddable,
    })
}

/// Phase 1 of a reindex: embed every memory in batches into the on-disk
/// `embed_staging` table (memory stays O(batch)), recording the hash of the
/// exact text that was embedded. Returns `(total, embedded, errors)`.
pub(crate) async fn stage_reindex_embeddings(
    store: &SqliteStore,
    config: &ReinConfig,
    embedder: &crate::embed::EmbedderKind,
    scope: ReindexScope,
    heartbeat: Option<&crate::ops::adaptive::SingleFlightLock>,
) -> anyhow::Result<(usize, usize, usize)> {
    use crate::store::schema;

    let total: usize = store
        .conn()
        .query_row(
            &format!("SELECT COUNT(*) FROM memories{}", scope.sql_filter()),
            [],
            |row| row.get::<_, i64>(0),
        )?
        .max(0) as usize;
    // 4. Batch embed and STREAM each batch to a staging table so memory usage
    // stays O(batch) rather than O(total). At 3072-dim floats, 100k memories
    // would otherwise buffer >1GB before the swap — the staging table keeps
    // it on disk and lets us drop batches as they're persisted. The rows
    // themselves are paged by id in the same batch size (codex round-18 P1):
    // this migration now runs automatically inside a live server, so the
    // corpus text must never be materialized either.
    //
    // The staging table is created even when nothing is in scope: an empty
    // Live scope (every memory deprecated, or a fresh database) must still
    // complete the swap so the vector table is recreated at the new
    // dimensions, stale old-model rows are cleared and the provenance stamp
    // moves to the new model. Otherwise current-model writers would stay
    // refused by `insert_embedding_checked` (codex round-11 P2).
    schema::create_embed_staging(store.conn())?;
    if total == 0 {
        return Ok((0, 0, 0));
    }
    let mut embedded = 0usize;
    let mut errors = 0usize;

    const PAGE: usize = 50;
    let page_sql = format!(
        "SELECT id, topic, summary, content FROM memories{} ORDER BY id LIMIT {PAGE}",
        scope.page_filter()
    );
    let mut cursor = String::new();
    let mut session = crate::embed::BulkEmbedSession::new(embedder);
    let staging_provenance = format!(
        "{}:{}",
        config.embedding_model(),
        config.embedding.dimensions
    );
    // A full re-embedding judges every memory again, so earlier refusal
    // records are dropped and rewritten from what this run observes.
    crate::embed::unembeddable::clear_all(store.conn())?;
    // Lone texts the provider refused, as (memory id, refusal fingerprint).
    let mut refused: Vec<(String, String)> = Vec::new();
    loop {
        let chunk: Vec<(String, String, String, String)> = {
            let mut stmt = store.conn().prepare(&page_sql)?;
            // A row that fails to decode must fail the reindex (the swap
            // never runs and the old index survives) rather than vanish
            // from the staged set (codex round-21 P2).
            let rows: Vec<(String, String, String, String)> = stmt
                .query_map(rusqlite::params![cursor], |row| {
                    Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
                })?
                .collect::<Result<Vec<_>, _>>()?;
            rows
        };
        let Some(last) = chunk.last() else {
            break;
        };
        cursor = last.0.clone();
        let texts: Vec<String> = chunk
            .iter()
            .map(|(_, topic, summary, content)| {
                crate::embed::prepend_metadata(topic, summary, content)
            })
            .collect();
        let text_refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();

        // Requests are packed by size and a failed request is split, so one
        // very large memory fails alone instead of with its whole page.
        let results = session.embed(&text_refs).await;
        let per_memory_log = session.degraded().is_none();
        if let Some(reason) = session.degraded() {
            let failed = results.iter().filter(|r| r.is_err()).count();
            if failed > 0 {
                tracing::warn!(failed, reason, "reindex: page not embedded");
            }
        }
        // Persist this page into the staging table inside its own short
        // transaction — fast sequential appends, no buffered state across pages.
        let mut page_embedded = 0usize;
        let mut page_errors = 0usize;
        let mut page_refused: Vec<(String, String)> = Vec::new();
        let tx_result: ReinResult<()> = (|| {
            store.conn().execute_batch("BEGIN")?;
            {
                let mut stmt = store.conn().prepare(
                    "INSERT OR REPLACE INTO embed_staging(id, embedding, text_hash) \
                     VALUES (?1, ?2, ?3)",
                )?;
                for (i, result) in results.iter().enumerate() {
                    let id = &chunk[i].0;
                    let emb = match result {
                        Ok(emb) => emb,
                        Err(failure) if failure.rejected_alone => {
                            // Refused on its own: record it and leave it out
                            // of the new index instead of failing the run.
                            // Size only: the id and the provider's error,
                            // which can quote the request, at DEBUG.
                            tracing::debug!(
                                id,
                                error = %failure.error,
                                "reindex: the embedding provider refuses this memory"
                            );
                            tracing::warn!(
                                chars = texts[i].chars().count(),
                                "reindex: the embedding provider refuses a memory"
                            );
                            page_refused.push((
                                id.clone(),
                                crate::embed::unembeddable::fingerprint(
                                    &staging_provenance,
                                    &texts[i],
                                ),
                            ));
                            continue;
                        }
                        Err(failure) => {
                            if per_memory_log {
                                tracing::debug!(
                                    id,
                                    error = %failure.error,
                                    "reindex: memory could not be embedded"
                                );
                                tracing::warn!(
                                    chars = texts[i].chars().count(),
                                    "reindex: a memory could not be embedded"
                                );
                            }
                            page_errors += 1;
                            continue;
                        }
                    };
                    if emb.len() != config.embedding.dimensions {
                        tracing::debug!(id, "reindex: embedding of the wrong size");
                        tracing::warn!(
                            "reindex: an embedding has {} dims, expected {}",
                            emb.len(),
                            config.embedding.dimensions
                        );
                        page_errors += 1;
                        continue;
                    }
                    let bytes: Vec<u8> = emb.iter().flat_map(|f| f.to_le_bytes()).collect();
                    stmt.execute(rusqlite::params![id, bytes, enriched_text_hash(&texts[i])])?;
                    page_embedded += 1;
                }
            }
            store.conn().execute_batch("COMMIT")?;
            Ok(())
        })();
        match tx_result {
            Ok(()) => {
                embedded += page_embedded;
                errors += page_errors;
                refused.append(&mut page_refused);
            }
            Err(e) => {
                let _ = store.conn().execute_batch("ROLLBACK");
                tracing::warn!("staging batch failed: {e}");
                errors += chunk.len();
            }
        }

        eprintln!("[{}/{}] Reindexing...", embedded + errors, total);
        if let Some(lock) = heartbeat {
            lock.touch();
        }
        if chunk.len() < PAGE {
            break;
        }
    }

    // A refusal is a verdict on the text only if the provider embedded
    // something through the same batch path in this run and still does at
    // the end of it; otherwise (a key revoked before or during the run, an
    // endpoint without the batch call) the refusals are failures and the
    // reindex must not publish an index without them.
    if refused.is_empty() {
        // Nothing to settle.
    } else if session.any_success() && session.provider_still_embeds().await {
        for (id, fingerprint) in &refused {
            crate::embed::unembeddable::record_fingerprint(store.conn(), id, fingerprint)?;
        }
    } else {
        errors += refused.len();
    }

    Ok((total, embedded, errors))
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "test-support")]
    #[tokio::test]
    async fn live_scope_reindex_skips_deprecated_rows_and_is_serialized() {
        use crate::types::{
            Importance, Memory, MemoryLayer, MemoryStatus, MemoryStore, MemoryTier, Source,
        };
        let dir = tempfile::tempdir().unwrap();
        let config = crate::config::ReinConfig::default();
        let dims = config.embedding.dimensions;
        let db_path = dir.path().join("memories.db");
        let store =
            crate::store::SqliteStore::new(&db_path, &config.embedding_model(), dims).unwrap();
        let now = chrono::Utc::now();
        let make = |topic: &str, status: MemoryStatus| Memory {
            id: ulid::Ulid::new().to_string(),
            layer: MemoryLayer::LTM,
            topic: topic.to_string(),
            summary: format!("{topic} summary"),
            content: format!("{topic} content"),
            keywords: vec![],
            importance: Importance::Medium,
            source: Source::Manual,
            strength: 1.0,
            decay_lambda: 0.06,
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
            status,
            embedding: None,
            tier: MemoryTier::Warm,
            cluster_id: None,
            archival_summary: None,
            archival_summary_at: None,
            archival_summary_version: None,
            created_at: now,
            updated_at: now,
            last_accessed: now,
        };
        store.store(make("live", MemoryStatus::Active)).unwrap();
        store.store(make("gone", MemoryStatus::Deprecated)).unwrap();
        let embedder = crate::embed::EmbedderKind::Mock(
            crate::embed::MockEmbedder::with_fixed_vector(dims, vec![0.25; dims]),
        );

        let (total, _, _) = super::stage_reindex_embeddings(
            &store,
            &config,
            &embedder,
            super::ReindexScope::Live,
            None,
        )
        .await
        .unwrap();
        assert_eq!(total, 1, "deprecated rows are not embedded in Live scope");
        let (all, _, _) = super::stage_reindex_embeddings(
            &store,
            &config,
            &embedder,
            super::ReindexScope::All,
            None,
        )
        .await
        .unwrap();
        assert_eq!(all, 2);

        // A concurrent reindex holding the lock makes this one bail out
        // before touching anything.
        let held = crate::ops::adaptive::SingleFlightLock::try_acquire(
            &super::reindex_lock_path(&db_path),
            std::time::SystemTime::now(),
        )
        .unwrap()
        .expect("lock acquired");
        let err =
            super::reindex_with_embedder(&store, &config, &embedder, super::ReindexScope::Live)
                .await
                .unwrap_err();
        assert!(
            err.to_string().contains("another reindex is in progress"),
            "{err}"
        );
        drop(held);
    }

    /// Codex round-18 P1: rows are paged by id, so a corpus larger than one
    /// page is staged completely without being materialized.
    #[tokio::test]
    async fn staging_pages_the_corpus_by_id() {
        use crate::types::{
            Importance, Memory, MemoryLayer, MemoryStatus, MemoryStore, MemoryTier, Source,
        };
        let dir = tempfile::tempdir().unwrap();
        let config = crate::config::ReinConfig::default();
        let dims = config.embedding.dimensions;
        let db_path = dir.path().join("memories.db");
        let store =
            crate::store::SqliteStore::new(&db_path, &config.embedding_model(), dims).unwrap();
        let now = chrono::Utc::now();
        for n in 0..120 {
            let status = if n % 10 == 0 {
                MemoryStatus::Deprecated
            } else {
                MemoryStatus::Active
            };
            store
                .store(Memory {
                    id: ulid::Ulid::new().to_string(),
                    layer: MemoryLayer::LTM,
                    topic: format!("page-{n}"),
                    summary: format!("summary {n}"),
                    content: format!("content {n}"),
                    keywords: vec![],
                    importance: Importance::Medium,
                    source: Source::Manual,
                    strength: 1.0,
                    decay_lambda: 0.06,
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
                    status,
                    embedding: None,
                    tier: MemoryTier::Warm,
                    cluster_id: None,
                    archival_summary: None,
                    archival_summary_at: None,
                    archival_summary_version: None,
                    created_at: now,
                    updated_at: now,
                    last_accessed: now,
                })
                .unwrap();
        }
        // `with_fixed_vector` seeds only 64 responses; this corpus needs
        // 108 + 120 across the two passes below.
        let embedder =
            crate::embed::EmbedderKind::Mock(crate::embed::MockEmbedder::with_responses(
                dims,
                std::iter::repeat_with(|| Ok(vec![0.25; dims]))
                    .take(300)
                    .collect(),
            ));
        let (total, embedded, errors) = super::stage_reindex_embeddings(
            &store,
            &config,
            &embedder,
            super::ReindexScope::Live,
            None,
        )
        .await
        .unwrap();
        assert_eq!((total, embedded, errors), (108, 108, 0));
        let staged: i64 = store
            .conn()
            .query_row("SELECT COUNT(*) FROM embed_staging", [], |r| r.get(0))
            .unwrap();
        assert_eq!(staged, 108);
        let (all, all_embedded, _) = super::stage_reindex_embeddings(
            &store,
            &config,
            &embedder,
            super::ReindexScope::All,
            None,
        )
        .await
        .unwrap();
        assert_eq!((all, all_embedded), (120, 120));
    }

    /// Codex round-18 P2: warmup's automatic Live migration must not rebuild
    /// the lexical index (warmup already handled it); the explicit All-scope
    /// reindex keeps its full rebuild.
    #[tokio::test]
    async fn live_reindex_leaves_tantivy_alone_but_all_rebuilds_it() {
        use crate::types::{
            Importance, Memory, MemoryLayer, MemoryStatus, MemoryStore, MemoryTier, Source,
        };
        let dir = tempfile::tempdir().unwrap();
        let config = crate::config::ReinConfig::default();
        let dims = config.embedding.dimensions;
        let db_path = dir.path().join("memories.db");
        let store =
            crate::store::SqliteStore::new(&db_path, &config.embedding_model(), dims).unwrap();
        let now = chrono::Utc::now();
        store
            .store(Memory {
                id: ulid::Ulid::new().to_string(),
                layer: MemoryLayer::LTM,
                topic: "lexical".to_string(),
                summary: "lexical summary".to_string(),
                content: "lexical content".to_string(),
                keywords: vec![],
                importance: Importance::Medium,
                source: Source::Manual,
                strength: 1.0,
                decay_lambda: 0.06,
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
                status: MemoryStatus::Active,
                embedding: Some(vec![0.9; dims]),
                tier: MemoryTier::Warm,
                cluster_id: None,
                archival_summary: None,
                archival_summary_at: None,
                archival_summary_version: None,
                created_at: now,
                updated_at: now,
                last_accessed: now,
            })
            .unwrap();
        let tantivy_dir = db_path.with_extension("tantivy");
        std::fs::create_dir_all(&tantivy_dir).unwrap();
        let marker = tantivy_dir.join("marker.txt");
        std::fs::write(&marker, b"untouched").unwrap();
        let embedder = crate::embed::EmbedderKind::Mock(
            crate::embed::MockEmbedder::with_fixed_vector(dims, vec![0.25; dims]),
        );

        super::reindex_with_embedder(&store, &config, &embedder, super::ReindexScope::Live)
            .await
            .unwrap();
        assert!(
            marker.exists(),
            "Live scope must not rebuild the lexical index"
        );

        super::reindex_with_embedder(&store, &config, &embedder, super::ReindexScope::All)
            .await
            .unwrap();
        assert!(!marker.exists(), "All scope rebuilds the lexical index");
    }

    /// Codex round-17 P1: a memory whose vector was written while the
    /// reindex was staging loses that vector to the swap. It must be flagged
    /// for the next vec_dedup pass instead of silently staying FTS-only.
    #[tokio::test]
    async fn swap_flags_live_rows_whose_vectors_raced_the_reindex() {
        use crate::types::{
            Importance, Memory, MemoryLayer, MemoryStatus, MemoryStore, MemoryTier, Source,
        };
        let dir = tempfile::tempdir().unwrap();
        let config = crate::config::ReinConfig::default();
        let dims = config.embedding.dimensions;
        let db_path = dir.path().join("memories.db");
        let store =
            crate::store::SqliteStore::new(&db_path, &config.embedding_model(), dims).unwrap();
        let now = chrono::Utc::now();
        let make = |topic: &str| Memory {
            id: ulid::Ulid::new().to_string(),
            layer: MemoryLayer::LTM,
            topic: topic.to_string(),
            summary: format!("{topic} summary"),
            content: format!("{topic} content"),
            keywords: vec![],
            importance: Importance::Medium,
            source: Source::Manual,
            strength: 1.0,
            decay_lambda: 0.06,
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
            status: MemoryStatus::Active,
            embedding: Some(vec![0.9; dims]),
            tier: MemoryTier::Warm,
            cluster_id: None,
            archival_summary: None,
            archival_summary_at: None,
            archival_summary_version: None,
            created_at: now,
            updated_at: now,
            last_accessed: now,
        };
        let staged_id = store.store(make("staged")).unwrap();
        let embedder = crate::embed::EmbedderKind::Mock(
            crate::embed::MockEmbedder::with_fixed_vector(dims, vec![0.25; dims]),
        );
        let (total, embedded, errors) = super::stage_reindex_embeddings(
            &store,
            &config,
            &embedder,
            super::ReindexScope::Live,
            None,
        )
        .await
        .unwrap();
        assert_eq!((total, embedded, errors), (1, 1, 0));

        // A write lands between staging and the swap; its vector is accepted
        // under the stamp of the moment and will not survive the rebuild.
        let late_id = store.store(make("late")).unwrap();
        assert!(crate::store::vec::get_embedding(store.conn(), &late_id)
            .unwrap()
            .is_some());

        let outcome = crate::store::schema::replace_vector_index_from_staging_validated(
            store.conn(),
            dims,
            Some("test-model:3072"),
            super::ReindexScope::Live,
        )
        .unwrap();
        assert_eq!(outcome.skipped_changed, 0);
        assert_eq!(outcome.flagged_for_retry, 1, "the raced row is flagged");
        assert!(crate::store::vec::get_embedding(store.conn(), &late_id)
            .unwrap()
            .is_none());
        let flag = |id: &str| -> i64 {
            store
                .conn()
                .query_row(
                    "SELECT needs_vec_dedup FROM memories WHERE id = ?1",
                    rusqlite::params![id],
                    |r| r.get(0),
                )
                .unwrap()
        };
        assert_eq!(flag(&late_id), 1, "raced row waits for the vec_dedup pass");
        assert_eq!(flag(&staged_id), 0, "published rows are not flagged");
    }

    /// Codex round-12 P2: a row deprecated while its embedding was being
    /// computed keeps its text hash, so the swap must also re-check the
    /// status against the reindex scope before publishing its vector.
    #[tokio::test]
    async fn live_swap_skips_rows_deprecated_after_staging() {
        use crate::types::{
            Importance, Memory, MemoryLayer, MemoryStatus, MemoryStore, MemoryTier, Source,
        };
        let dir = tempfile::tempdir().unwrap();
        let config = crate::config::ReinConfig::default();
        let dims = config.embedding.dimensions;
        let db_path = dir.path().join("memories.db");
        let store =
            crate::store::SqliteStore::new(&db_path, &config.embedding_model(), dims).unwrap();
        let now = chrono::Utc::now();
        let make = |topic: &str| Memory {
            id: ulid::Ulid::new().to_string(),
            layer: MemoryLayer::LTM,
            topic: topic.to_string(),
            summary: format!("{topic} summary"),
            content: format!("{topic} content"),
            keywords: vec![],
            importance: Importance::Medium,
            source: Source::Manual,
            strength: 1.0,
            decay_lambda: 0.06,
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
            status: MemoryStatus::Active,
            embedding: Some(vec![0.9; dims]),
            tier: MemoryTier::Warm,
            cluster_id: None,
            archival_summary: None,
            archival_summary_at: None,
            archival_summary_version: None,
            created_at: now,
            updated_at: now,
            last_accessed: now,
        };
        let retired_id = store.store(make("retired")).unwrap();
        let stable_id = store.store(make("stable")).unwrap();
        let embedder = crate::embed::EmbedderKind::Mock(
            crate::embed::MockEmbedder::with_fixed_vector(dims, vec![0.25; dims]),
        );

        let (total, embedded, errors) = super::stage_reindex_embeddings(
            &store,
            &config,
            &embedder,
            super::ReindexScope::Live,
            None,
        )
        .await
        .unwrap();
        assert_eq!((total, embedded, errors), (2, 2, 0));

        // The row is deprecated between staging and the swap; its text (and
        // therefore its hash) is unchanged.
        store
            .conn()
            .execute(
                "UPDATE memories SET status = 'deprecated' WHERE id = ?1",
                rusqlite::params![retired_id],
            )
            .unwrap();

        let skipped = crate::store::schema::replace_vector_index_from_staging_validated(
            store.conn(),
            dims,
            Some("test-model:3072"),
            super::ReindexScope::Live,
        )
        .unwrap();
        assert_eq!(
            skipped.skipped_changed, 1,
            "the deprecated row must not be published"
        );
        let published: Vec<String> = store
            .conn()
            .prepare("SELECT id FROM vec_memories ORDER BY id")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(published, vec![stable_id]);
    }

    /// Codex round-11 P2: a model change on a database whose Live scope is
    /// empty must still replace the vector table and move the provenance
    /// stamp, otherwise every current-model write stays refused.
    #[tokio::test]
    async fn live_scope_reindex_restamps_when_no_live_rows_exist() {
        use crate::store::schema::VEC_ROWS_PROVENANCE_KEY;
        use crate::types::{
            Importance, Memory, MemoryLayer, MemoryStatus, MemoryStore, MemoryTier, Source,
        };
        let dir = tempfile::tempdir().unwrap();
        let config = crate::config::ReinConfig::default();
        let dims = config.embedding.dimensions;
        let db_path = dir.path().join("memories.db");
        let store =
            crate::store::SqliteStore::new(&db_path, &config.embedding_model(), dims).unwrap();
        let now = chrono::Utc::now();
        let gone = Memory {
            id: ulid::Ulid::new().to_string(),
            layer: MemoryLayer::LTM,
            topic: "gone".to_string(),
            summary: "gone summary".to_string(),
            content: "gone content".to_string(),
            keywords: vec![],
            importance: Importance::Medium,
            source: Source::Manual,
            strength: 1.0,
            decay_lambda: 0.06,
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
            status: MemoryStatus::Deprecated,
            embedding: None,
            tier: MemoryTier::Warm,
            cluster_id: None,
            archival_summary: None,
            archival_summary_at: None,
            archival_summary_version: None,
            created_at: now,
            updated_at: now,
            last_accessed: now,
        };
        let gone_id = store.store(gone).unwrap();
        // An old-model vector for the deprecated row plus the old stamp.
        crate::store::vec::insert_embedding(store.conn(), &gone_id, &vec![0.5; dims]).unwrap();
        let old_provenance = format!("old-model:{dims}");
        store
            .conn()
            .execute(
                "INSERT OR REPLACE INTO metadata(key, value) VALUES (?1, ?2)",
                rusqlite::params![VEC_ROWS_PROVENANCE_KEY, old_provenance],
            )
            .unwrap();
        let embedder = crate::embed::EmbedderKind::Mock(
            crate::embed::MockEmbedder::with_fixed_vector(dims, vec![0.25; dims]),
        );

        let report =
            super::reindex_with_embedder(&store, &config, &embedder, super::ReindexScope::Live)
                .await
                .unwrap();
        assert_eq!(report.total, 0);
        assert_eq!(report.embedded, 0);

        let stamped: String = store
            .conn()
            .query_row(
                "SELECT value FROM metadata WHERE key = ?1",
                rusqlite::params![VEC_ROWS_PROVENANCE_KEY],
                |r| r.get(0),
            )
            .unwrap();
        let new_provenance = format!("{}:{dims}", config.embedding_model());
        assert_eq!(
            stamped, new_provenance,
            "stamp must move to the configured model"
        );
        let rows: i64 = store
            .conn()
            .query_row("SELECT COUNT(*) FROM vec_memories", [], |r| r.get(0))
            .unwrap();
        assert_eq!(rows, 0, "old-model rows must not survive the swap");
        crate::store::vec::insert_embedding_checked(
            store.conn(),
            "fresh",
            &vec![0.5; dims],
            &new_provenance,
        )
        .expect("current-model writer is accepted after the swap");
    }

    // One memory the provider refuses must not discard the whole
    // re-embedding: the rest is published and the store moves to the
    // configured model.
    #[cfg(feature = "test-support")]
    #[tokio::test]
    async fn reindex_publishes_around_a_refused_memory() {
        use crate::store::schema::VEC_ROWS_PROVENANCE_KEY;
        use crate::types::{
            Importance, Memory, MemoryLayer, MemoryStatus, MemoryStore, MemoryTier, Source,
        };
        let dir = tempfile::tempdir().unwrap();
        let config = crate::config::ReinConfig::default();
        let dims = config.embedding.dimensions;
        let store = crate::store::SqliteStore::new(
            &dir.path().join("memories.db"),
            &config.embedding_model(),
            dims,
        )
        .unwrap();
        let now = chrono::Utc::now();
        let make = |content: &str| Memory {
            id: ulid::Ulid::new().to_string(),
            layer: MemoryLayer::LTM,
            topic: "t".to_string(),
            summary: content.to_string(),
            content: content.to_string(),
            keywords: vec![],
            importance: Importance::Medium,
            source: Source::Manual,
            strength: 1.0,
            decay_lambda: 0.06,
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
            status: MemoryStatus::Active,
            embedding: None,
            tier: MemoryTier::Warm,
            cluster_id: None,
            archival_summary: None,
            archival_summary_at: None,
            archival_summary_version: None,
            created_at: now,
            updated_at: now,
            last_accessed: now,
        };
        let good_a = store.store(make("first ordinary memory")).unwrap();
        let refused = store.store(make("refuse-me payload")).unwrap();
        let good_b = store.store(make("second ordinary memory")).unwrap();
        let embedder = crate::embed::EmbedderKind::Mock(
            crate::embed::MockEmbedder::always(dims, vec![0.25; dims])
                .rejecting_texts_containing("refuse-me")
                .rejecting_with_status(reqwest::StatusCode::BAD_REQUEST),
        );

        let report =
            super::reindex_with_embedder(&store, &config, &embedder, super::ReindexScope::Live)
                .await
                .expect("a refused memory does not fail the reindex");

        assert_eq!(report.errors, 0);
        assert_eq!(report.unembeddable, 1);
        assert_eq!(report.embedded, 2);
        for id in [&good_a, &good_b] {
            assert!(crate::store::vec::get_embedding(store.conn(), id)
                .unwrap()
                .is_some());
        }
        assert!(crate::store::vec::get_embedding(store.conn(), &refused)
            .unwrap()
            .is_none());
        let stamped: String = store
            .conn()
            .query_row(
                "SELECT value FROM metadata WHERE key = ?1",
                rusqlite::params![VEC_ROWS_PROVENANCE_KEY],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(stamped, format!("{}:{dims}", config.embedding_model()));

        // A provider whose batch call refuses everything (a revoked key, an
        // endpoint without the batch call) has refused nothing in
        // particular: the reindex aborts instead of publishing an empty
        // index, and no refusal is recorded.
        let refuses_all = crate::embed::EmbedderKind::Mock(
            crate::embed::MockEmbedder::always(dims, vec![0.25; dims])
                .rejecting_texts_containing("")
                .rejecting_with_status(reqwest::StatusCode::BAD_REQUEST),
        );
        let err =
            super::reindex_with_embedder(&store, &config, &refuses_all, super::ReindexScope::Live)
                .await
                .unwrap_err()
                .to_string();
        assert!(err.contains("vector index NOT modified"), "{err}");
        let records: i64 = store
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM metadata WHERE key LIKE 'unembeddable:%'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(records, 0);
        assert!(crate::store::vec::get_embedding(store.conn(), &good_a)
            .unwrap()
            .is_some());

        // The same when the provider works for part of the run and then
        // refuses everything (a key revoked mid-run): no partial index.
        let more: Vec<String> = (0..60)
            .map(|i| store.store(make(&format!("later memory {i}"))).unwrap())
            .collect();
        let revoked = crate::embed::MockEmbedder::always(dims, vec![0.25; dims])
            .rejecting_with_status(reqwest::StatusCode::BAD_REQUEST)
            .rejecting_after_batches(1);
        let revoked = crate::embed::EmbedderKind::Mock(revoked);
        let err =
            super::reindex_with_embedder(&store, &config, &revoked, super::ReindexScope::Live)
                .await
                .unwrap_err()
                .to_string();
        assert!(err.contains("vector index NOT modified"), "{err}");
        let records: i64 = store
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM metadata WHERE key LIKE 'unembeddable:%'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(records, 0);
        assert_eq!(more.len(), 60);

        // A failure that is not a verdict on one text still aborts.
        let outage = crate::embed::EmbedderKind::Mock(
            crate::embed::MockEmbedder::always(dims, vec![0.25; dims])
                .rejecting_texts_containing("ordinary"),
        );
        let err = super::reindex_with_embedder(&store, &config, &outage, super::ReindexScope::Live)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("vector index NOT modified"), "{err}");
    }

    #[cfg(feature = "test-support")]
    #[tokio::test]
    async fn reindex_swap_skips_rows_changed_after_staging() {
        use crate::types::{
            Importance, Memory, MemoryLayer, MemoryStatus, MemoryStore, MemoryTier, Source,
        };
        let dir = tempfile::tempdir().unwrap();
        let config = crate::config::ReinConfig::default();
        let dims = config.embedding.dimensions;
        let store = crate::store::SqliteStore::new(
            &dir.path().join("memories.db"),
            &config.embedding_model(),
            dims,
        )
        .unwrap();
        let now = chrono::Utc::now();
        let make = |topic: &str| Memory {
            id: ulid::Ulid::new().to_string(),
            layer: MemoryLayer::LTM,
            topic: topic.to_string(),
            summary: format!("{topic} summary"),
            content: format!("{topic} content before reindex"),
            keywords: vec![],
            importance: Importance::Medium,
            source: Source::Manual,
            strength: 1.0,
            decay_lambda: 0.06,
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
            status: MemoryStatus::Active,
            embedding: Some(vec![0.9; dims]),
            tier: MemoryTier::Warm,
            cluster_id: None,
            archival_summary: None,
            archival_summary_at: None,
            archival_summary_version: None,
            created_at: now,
            updated_at: now,
            last_accessed: now,
        };
        let edited_id = store.store(make("edited")).unwrap();
        let stable_id = store.store(make("stable")).unwrap();
        let embedder = crate::embed::EmbedderKind::Mock(
            crate::embed::MockEmbedder::with_fixed_vector(dims, vec![0.25; dims]),
        );

        let (total, embedded, errors) = super::stage_reindex_embeddings(
            &store,
            &config,
            &embedder,
            super::ReindexScope::All,
            None,
        )
        .await
        .unwrap();
        assert_eq!((total, embedded, errors), (2, 2, 0));

        // A write lands between staging and the swap.
        let mut edited = store.get(&edited_id).unwrap();
        edited.content = "edited after staging".into();
        store.update(&edited).unwrap();

        let skipped = crate::store::schema::replace_vector_index_from_staging_validated(
            store.conn(),
            dims,
            Some("test-model:3072"),
            super::ReindexScope::All,
        )
        .unwrap();
        assert_eq!(skipped.skipped_changed, 1);
        let stamped: String = store
            .conn()
            .query_row(
                "SELECT value FROM metadata WHERE key = ?1",
                rusqlite::params![crate::store::schema::VEC_ROWS_PROVENANCE_KEY],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            stamped, "test-model:3072",
            "provenance stamped inside the swap"
        );
        let stable = crate::store::vec::get_embedding(store.conn(), &stable_id)
            .unwrap()
            .expect("unchanged row published");
        assert!((stable[0] - 0.25).abs() < 1e-6);
        assert!(
            crate::store::vec::get_embedding(store.conn(), &edited_id)
                .unwrap()
                .is_none(),
            "the stale embedding of the edited row is never published"
        );
    }

    use super::*;
    use tempfile::NamedTempFile;

    /// An import that meets another process's write waits for it, as every
    /// other write does: the hub question is asked once before the chunks,
    /// not inside each chunk's savepoint ahead of its insert, where the
    /// read it takes would make the insert fail at once on a held lock.
    #[tokio::test]
    async fn a_qmd_import_waits_for_another_writer() {
        let qmd_file = NamedTempFile::new().unwrap();
        {
            let conn = rusqlite::Connection::open(qmd_file.path()).unwrap();
            conn.execute_batch(
                "CREATE TABLE documents (
                    id INTEGER PRIMARY KEY, collection TEXT NOT NULL, path TEXT NOT NULL,
                    title TEXT NOT NULL, hash TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1
                );
                CREATE TABLE content (hash TEXT PRIMARY KEY, doc TEXT NOT NULL);
                INSERT INTO content (hash, doc) VALUES ('h1', 'One document. It is stored.');
                INSERT INTO documents (id, collection, path, title, hash, active)
                    VALUES (1, 'notes', '/notes/a.md', 'A', 'h1', 1);",
            )
            .unwrap();
        }
        let dir = tempfile::tempdir().unwrap();
        let config = ReinConfig::default();
        let db = dir.path().join("memories.db");
        let store =
            SqliteStore::new(&db, &config.embedding_model(), config.embedding.dimensions).unwrap();

        // A first import, so that the full-text table is already attached
        // to this connection: attaching it reads the database, which is a
        // matter of a connection's first write and not of this import.
        let first = migrate_from_qmd(
            qmd_file.path(),
            &store,
            &config,
            None::<&crate::embed::EmbedderKind>,
        )
        .await
        .unwrap();
        assert_eq!(first.errors, 0);

        // Another connection holds the write lock and lets go shortly after.
        let other = rusqlite::Connection::open(&db).unwrap();
        other.execute_batch("BEGIN IMMEDIATE").unwrap();
        let release = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(400));
            other.execute_batch("COMMIT").unwrap();
        });

        let report = migrate_from_qmd(
            qmd_file.path(),
            &store,
            &config,
            None::<&crate::embed::EmbedderKind>,
        )
        .await
        .unwrap();
        release.join().unwrap();

        assert_eq!(report.errors, 0, "a chunk was not stored");
        assert!(report.chunks_created >= 1);
    }

    #[tokio::test]
    async fn test_migrate_qmd_mock() {
        // Create a mock QMD database
        let qmd_file = NamedTempFile::new().unwrap();
        let qmd_path = qmd_file.path();

        {
            let conn = rusqlite::Connection::open(qmd_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE documents (
                    id INTEGER PRIMARY KEY,
                    collection TEXT NOT NULL,
                    path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    hash TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1
                );
                CREATE TABLE content (
                    hash TEXT PRIMARY KEY,
                    doc TEXT NOT NULL
                );",
            )
            .unwrap();

            conn.execute(
                "INSERT INTO content (hash, doc) VALUES (?1, ?2)",
                rusqlite::params!["hash1", "This is the first document content. It has multiple sentences. Should be stored."],
            ).unwrap();
            conn.execute(
                "INSERT INTO content (hash, doc) VALUES (?1, ?2)",
                rusqlite::params![
                    "hash2",
                    "Second document about Rust programming. Memory management is important."
                ],
            )
            .unwrap();

            conn.execute(
                "INSERT INTO documents (id, collection, path, title, hash, active) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                rusqlite::params![1, "notes", "/notes/doc1.md", "First Doc", "hash1", 1],
            ).unwrap();
            conn.execute(
                "INSERT INTO documents (id, collection, path, title, hash, active) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                rusqlite::params![2, "rust", "/rust/doc2.md", "Second Doc", "hash2", 1],
            ).unwrap();

            // Inactive document — should NOT be migrated
            conn.execute(
                "INSERT INTO content (hash, doc) VALUES (?1, ?2)",
                rusqlite::params!["hash3", "Inactive document content."],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO documents (id, collection, path, title, hash, active) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                rusqlite::params![3, "archive", "/archive/doc3.md", "Inactive Doc", "hash3", 0],
            ).unwrap();
        }

        // Create rein store
        let store = SqliteStore::in_memory().unwrap();
        let config = ReinConfig::default();

        let report = migrate_from_qmd(
            qmd_path,
            &store,
            &config,
            None::<&crate::embed::EmbedderKind>,
        )
        .await
        .unwrap();

        assert_eq!(report.documents_read, 2);
        assert!(
            report.chunks_created >= 2,
            "Expected at least 2 chunks, got {}",
            report.chunks_created
        );
        assert_eq!(report.embeddings_generated, 0);
        assert_eq!(report.errors, 0);

        // Verify memories exist in the store
        let topics = store.list_topics().unwrap();
        assert!(
            topics.contains(&"notes".to_string()),
            "Expected 'notes' topic"
        );
        assert!(
            topics.contains(&"rust".to_string()),
            "Expected 'rust' topic"
        );
    }
}
