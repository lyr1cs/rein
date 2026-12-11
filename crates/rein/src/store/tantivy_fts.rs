use std::path::{Path, PathBuf};

use tantivy::collector::TopDocs;
use tantivy::query::{BooleanQuery, Occur, QueryParser, TermQuery};
use tantivy::schema::*;
use tantivy::{doc, Index, IndexReader, IndexWriter, TantivyDocument};

use crate::store::jieba_tokenizer::{JiebaTokenizer, TOKENIZER_NAME};

/// Tantivy-based full-text search with BM25 scoring.
/// Falls back gracefully — callers should handle errors and use FTS5 as backup.
pub struct TantivyFts {
    index: Index,
    reader: IndexReader,
    dirty_marker_path: PathBuf,
    id_field: Field,
    topic_field: Field,
    topic_exact_field: Field,
    summary_field: Field,
    content_field: Field,
    keywords_field: Field,
}

/// Marker file: presence means the index was built with the jieba tokenizer schema.
/// Absence triggers a full rebuild on next open.
const TOKENIZER_MARKER: &str = ".tokenizer_v2";

/// Writer heap for the per-document paths. Tantivy's minimum.
const SINGLE_WRITER_HEAP_BYTES: usize = 15_000_000;
/// Writer heap per indexing thread for bulk loads. Tantivy rejects anything
/// under 15 MB per thread; a little above that keeps flushes rare.
const BATCH_WRITER_HEAP_PER_THREAD_BYTES: usize = 16_000_000;
/// Indexing threads for bulk loads (tantivy's own default cap).
const BATCH_WRITER_MAX_THREADS: usize = 8;
/// How long [`TantivyFts::write_many`] and [`TantivyFts::purge_deleted`]
/// wait for a writer another handle holds before they give up.
const WRITER_WAIT: std::time::Duration = std::time::Duration::from_secs(10);
/// How often they ask again meanwhile.
const WRITER_RETRY: std::time::Duration = std::time::Duration::from_millis(20);

#[cfg(test)]
thread_local! {
    // A shorter [`WRITER_WAIT`] on this thread, for the tests of a writer
    // that stays locked.
    pub(crate) static WRITER_WAIT_FOR_TEST: std::cell::Cell<Option<std::time::Duration>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn writer_wait() -> std::time::Duration {
    WRITER_WAIT_FOR_TEST
        .with(|wait| wait.get())
        .unwrap_or(WRITER_WAIT)
}

#[cfg(not(test))]
fn writer_wait() -> std::time::Duration {
    WRITER_WAIT
}

/// How many merges tantivy runs at once at most: the threads of its merge
/// pool (`NUM_MERGE_THREADS` in `indexer/segment_updater.rs` of tantivy
/// 0.22, which does not export it).
const TANTIVY_MERGE_THREADS: usize = 4;

/// How many files of the index this process can have open at once while
/// it writes. Segments are written by one writer at a time, in one of two
/// ways, and the larger is counted:
///
/// - a rebuild writes with up to [`BATCH_WRITER_MAX_THREADS`] threads, each
///   a segment of its own, with automatic merges off, and then one merge
///   writes another;
/// - every other write has one indexing thread (its heap,
///   [`SINGLE_WRITER_HEAP_BYTES`], is what tantivy gives one thread at
///   least), while the merges the merge policy scheduled, up to
///   [`TANTIVY_MERGE_THREADS`] at once, each write a segment.
///
/// A segment is one file per component, and the writer holds its lock
/// file and the index's meta file. A segment that is only read holds no
/// descriptor: its files are mapped and closed.
pub(crate) fn descriptors_while_writing() -> usize {
    let segments = (BATCH_WRITER_MAX_THREADS + 1).max(1 + TANTIVY_MERGE_THREADS);
    segments * tantivy::SegmentComponent::iterator().count() + 2
}

/// One document for [`TantivyFts::write_many`]; `keywords` is the stored
/// JSON array text, as for [`TantivyFts::insert`].
pub struct IndexedDoc {
    pub id: String,
    pub topic: String,
    pub summary: String,
    pub content: String,
    pub keywords: String,
}

/// Bulk-load handle returned by [`TantivyFts::batch`]. Every `insert` goes
/// through one shared writer; nothing is durable until [`Self::commit`].
pub struct TantivyBatch<'a> {
    fts: &'a TantivyFts,
    writer: IndexWriter,
}

impl TantivyBatch<'_> {
    pub fn insert(
        &mut self,
        id: &str,
        topic: &str,
        summary: &str,
        content: &str,
        keywords: &str,
    ) -> Result<(), tantivy::TantivyError> {
        let fts = self.fts;
        self.writer
            .delete_term(tantivy::Term::from_field_text(fts.id_field, id));
        self.writer.add_document(doc!(
            fts.id_field => id,
            fts.topic_field => topic,
            fts.topic_exact_field => topic,
            fts.summary_field => summary,
            fts.content_field => content,
            fts.keywords_field => keywords,
        ))?;
        Ok(())
    }

    /// Commit once, then fold the per-thread flush segments into a single
    /// segment. The log merge policy leaves fewer than eight segments alone,
    /// so without the explicit merge a bulk load lands as one segment per
    /// indexing thread.
    pub fn commit(mut self) -> Result<(), tantivy::TantivyError> {
        self.writer.commit()?;
        let segment_ids = self.fts.index.searchable_segment_ids()?;
        if segment_ids.len() > 1 {
            self.writer.merge(&segment_ids).wait()?;
        }
        self.writer.wait_merging_threads()
    }
}

impl TantivyFts {
    /// Open or create a Tantivy index at the given directory.
    /// If an old index exists without the jieba tokenizer marker, it is deleted
    /// and recreated so searches use proper CJK segmentation. Data is repopulated
    /// by the warmup path (which reads from SQLite).
    pub fn open(path: &Path) -> Result<Self, tantivy::TantivyError> {
        let index_path = path.to_path_buf();
        std::fs::create_dir_all(&index_path)
            .map_err(|e| tantivy::TantivyError::SystemError(format!("mkdir: {e}")))?;

        // Migration: if old index exists without the tokenizer marker, wipe it so
        // it gets rebuilt with the jieba tokenizer schema.
        let marker_path = index_path.join(TOKENIZER_MARKER);
        let needs_rebuild = index_path.join("meta.json").exists() && !marker_path.exists();
        if needs_rebuild {
            tracing::debug!(path = %index_path.display(), "tantivy index without the marker");
            tracing::info!("tantivy index missing jieba marker — rebuilding for CJK tokenizer");
            // Remove old index files (best-effort; errors are logged but not fatal —
            // Tantivy's create_in_dir will fail if conflicting meta.json remains)
            if let Ok(entries) = std::fs::read_dir(&index_path) {
                let mut kept = 0usize;
                for entry in entries.flatten() {
                    if let Err(e) = std::fs::remove_file(entry.path()) {
                        // The path and the error text name the directory.
                        tracing::debug!(
                            path = %entry.path().display(),
                            error = %e,
                            "tantivy migration: could not remove a file"
                        );
                        kept += 1;
                    }
                }
                if kept > 0 {
                    tracing::warn!(
                        files = kept,
                        "tantivy migration: old index files could not be removed"
                    );
                }
            }
        }

        let schema = Self::build_schema();

        let index = match Index::open_in_dir(&index_path) {
            Ok(idx) => idx,
            Err(_) => {
                // Attempt to create a fresh index.  If another process is racing the
                // same migration and holds the Tantivy writer lock, wait briefly and
                // retry the open (by then the winner will have created the index).
                match Index::create_in_dir(&index_path, schema) {
                    Ok(idx) => {
                        // Write marker only after confirmed successful creation
                        let _ = std::fs::write(&marker_path, b"jieba");
                        idx
                    }
                    Err(tantivy::TantivyError::LockFailure(..)) => {
                        std::thread::sleep(std::time::Duration::from_millis(150));
                        Index::open_in_dir(&index_path).map_err(|e| {
                            tantivy::TantivyError::SystemError(format!(
                                "tantivy open after concurrent migration: {e}"
                            ))
                        })?
                    }
                    Err(e) => return Err(e),
                }
            }
        };

        Self::from_opened_index(index, &index_path)
    }

    /// v0.30.4 D1 (deferred from v0.30.3 codex R13 P2-#2): non-creating
    /// variant of `open` for the recall read path.  Returns `Err` instead
    /// of recreating `<index_path>/` empty when the dir is missing.
    ///
    /// Why this matters: the warmup rebuild path renames the production
    /// tantivy dir to `.old` for a brief window during the staging→prod
    /// swap.  If `recall` calls `TantivyFts::open` in that window, the
    /// `std::fs::create_dir_all` at the top of `open` recreates an empty
    /// `<index_path>/`, which then makes the rebuild's
    /// `rename(staging → prod)` fail with EEXIST — promotion is lost,
    /// the backup is lost, and tantivy stays empty until the next
    /// rebuild trigger.  `open_existing` lets `recall` fall through to
    /// FTS5 in that window instead of corrupting the swap.
    ///
    /// Does NOT perform the jieba-tokenizer-marker migration (only the
    /// rebuild path needs that; reader path just opens what's there).
    pub fn open_existing(path: &Path) -> Result<Self, tantivy::TantivyError> {
        let index_path = path.to_path_buf();
        if !index_path.is_dir() {
            return Err(tantivy::TantivyError::SystemError(format!(
                "tantivy index dir does not exist: {}",
                index_path.display()
            )));
        }
        // `Index::open_in_dir` itself does NOT create the dir (only
        // `create_in_dir` does), so this is a pure read open.  Any
        // failure here (missing meta.json, corrupt segments) bubbles
        // up to the recall caller, which then falls back to FTS5.
        let index = Index::open_in_dir(&index_path)?;
        Self::from_opened_index(index, &index_path)
    }

    /// Shared post-open setup: jieba tokenizer registration, field
    /// handle derivation, dirty-marker sibling path computation.
    /// Used by both `open` (create-if-missing) and `open_existing`
    /// (read-only) so the field-derivation logic stays in one place.
    fn from_opened_index(index: Index, index_path: &Path) -> Result<Self, tantivy::TantivyError> {
        // Register the jieba tokenizer so the index (and QueryParser) can use it
        index.tokenizers().register(TOKENIZER_NAME, JiebaTokenizer);

        // Re-derive field handles from the opened index's schema
        let opened_schema = index.schema();
        let id_field = opened_schema
            .get_field("id")
            .map_err(|e| tantivy::TantivyError::SchemaError(format!("{e}")))?;
        let topic_field = opened_schema
            .get_field("topic")
            .map_err(|e| tantivy::TantivyError::SchemaError(format!("{e}")))?;
        let topic_exact_field = opened_schema
            .get_field("topic_exact")
            .unwrap_or(topic_field); // fallback for indexes without topic_exact
        let summary_field = opened_schema
            .get_field("summary")
            .map_err(|e| tantivy::TantivyError::SchemaError(format!("{e}")))?;
        let content_field = opened_schema
            .get_field("content")
            .map_err(|e| tantivy::TantivyError::SchemaError(format!("{e}")))?;
        let keywords_field = opened_schema
            .get_field("keywords")
            .map_err(|e| tantivy::TantivyError::SchemaError(format!("{e}")))?;

        let reader = index.reader()?;

        // v0.30.3 codex R21 P2: dirty marker MUST live at the SIBLING
        // path (`<index_path>.dirty`), NOT inside the directory. The
        // staging-and-swap rebuild path in `search/warmup.rs` renames
        // the entire index_path dir to `<index_path>.old` on success,
        // so a marker nested inside it gets swept away (signal lost)
        // or recreates the dir mid-swap (promotion fails EEXIST).
        // Compute the sibling: `memories.tantivy/` → `memories.tantivy.dirty`.
        let dirty_marker_path = match index_path.file_name().and_then(|s| s.to_str()) {
            Some(name) => index_path.with_file_name(format!("{name}.dirty")),
            None => index_path.join(".dirty"),
        };
        Ok(Self {
            index,
            reader,
            dirty_marker_path,
            id_field,
            topic_field,
            topic_exact_field,
            summary_field,
            content_field,
            keywords_field,
        })
    }

    /// Index a memory document. Replaces any existing doc with the same ID.
    /// CJK segmentation is handled natively by the jieba tokenizer — no pre-processing needed.
    pub fn insert(
        &self,
        id: &str,
        topic: &str,
        summary: &str,
        content: &str,
        keywords: &str,
    ) -> Result<(), tantivy::TantivyError> {
        self.insert_with_lock_policy(id, topic, summary, content, keywords, true)
    }

    /// Index a memory document during a full rebuild.
    ///
    /// Unlike hot-path `insert`, writer-lock contention is returned as an
    /// error so rebuild accounting does not count skipped documents as indexed.
    pub fn insert_strict(
        &self,
        id: &str,
        topic: &str,
        summary: &str,
        content: &str,
        keywords: &str,
    ) -> Result<(), tantivy::TantivyError> {
        self.insert_with_lock_policy(id, topic, summary, content, keywords, false)
    }

    fn insert_with_lock_policy(
        &self,
        id: &str,
        topic: &str,
        summary: &str,
        content: &str,
        keywords: &str,
        mark_dirty_on_lock: bool,
    ) -> Result<(), tantivy::TantivyError> {
        let mut writer: IndexWriter = match self.index.writer(SINGLE_WRITER_HEAP_BYTES) {
            Ok(w) => w,
            Err(e @ tantivy::TantivyError::LockFailure(..)) => {
                if mark_dirty_on_lock {
                    self.mark_dirty();
                    tracing::debug!(
                        "tantivy writer locked by another process, marking index dirty"
                    );
                    return Ok(());
                }
                return Err(e);
            }
            Err(e) => return Err(e),
        };

        // Delete old doc with same ID first
        let id_term = tantivy::Term::from_field_text(self.id_field, id);
        writer.delete_term(id_term);
        writer.add_document(doc!(
            self.id_field => id,
            self.topic_field => topic,
            self.topic_exact_field => topic,
            self.summary_field => summary,
            self.content_field => content,
            self.keywords_field => keywords,
        ))?;
        writer.commit()?;
        // Dropping the writer right after `commit` cancels the merges the
        // merge policy just scheduled, which is how a live index ended up
        // with one segment per memory. Let them finish before releasing
        // the writer lock.
        writer.wait_merging_threads()
    }

    /// Search for documents matching the query string.
    /// CJK queries are segmented by the jieba tokenizer registered on this index.
    /// When a topic filter is provided, uses BooleanQuery to filter at the index level.
    /// Returns pairs of (memory_id, BM25_score).
    /// Start a bulk load (used by the staged rebuild). Holds the index
    /// writer lock until [`TantivyBatch::commit`] or drop; a `LockFailure`
    /// here means another process is writing and the caller must back off.
    pub fn batch(&self) -> Result<TantivyBatch<'_>, tantivy::TantivyError> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, BATCH_WRITER_MAX_THREADS);
        self.batch_with_threads(threads)
    }

    fn batch_with_threads(
        &self,
        threads: usize,
    ) -> Result<TantivyBatch<'_>, tantivy::TantivyError> {
        let writer: IndexWriter = self
            .index
            .writer_with_num_threads(threads, threads * BATCH_WRITER_HEAP_PER_THREAD_BYTES)?;
        // The log merge policy schedules a background merge as soon as
        // `commit` lands eight similar segments — one per indexing thread —
        // and that merge races the explicit compaction in
        // `TantivyBatch::commit` ("segments ... could not be found in the
        // SegmentManager"). Bulk loads do their one merge themselves.
        writer.set_merge_policy(Box::new(tantivy::merge_policy::NoMergePolicy));
        Ok(TantivyBatch { fts: self, writer })
    }

    pub fn search(
        &self,
        query_str: &str,
        topic: Option<&str>,
        limit: usize,
    ) -> Result<Vec<(String, f32)>, tantivy::TantivyError> {
        // `TopDocs::with_limit(0)` panics, and release builds abort on panic:
        // a caller asking for zero results must not take the process down.
        if limit == 0 {
            return Ok(Vec::new());
        }
        self.reader.reload()?;
        let searcher = self.reader.searcher();

        let query_parser = QueryParser::for_index(
            &self.index,
            vec![
                self.summary_field,
                self.content_field,
                self.keywords_field,
                self.topic_field,
            ],
        );

        // Try to parse; on failure, strip special chars and retry
        let text_query = match query_parser.parse_query(query_str) {
            Ok(q) => q,
            Err(_) => {
                let escaped = query_str
                    .chars()
                    .filter(|c| c.is_alphanumeric() || c.is_whitespace())
                    .collect::<String>();
                if escaped.trim().is_empty() {
                    return Ok(vec![]);
                }
                match query_parser.parse_query(&escaped) {
                    Ok(q) => q,
                    Err(_) => return Ok(vec![]),
                }
            }
        };

        // Combine text query with topic filter at index level
        let final_query: Box<dyn tantivy::query::Query> = if let Some(t) = topic {
            let topic_term = tantivy::Term::from_field_text(self.topic_exact_field, t);
            let topic_query = TermQuery::new(topic_term, IndexRecordOption::Basic);
            Box::new(BooleanQuery::new(vec![
                (Occur::Must, text_query),
                (Occur::Must, Box::new(topic_query)),
            ]))
        } else {
            text_query
        };

        let top_docs = searcher.search(&final_query, &TopDocs::with_limit(limit))?;

        let mut results = Vec::new();
        for (score, doc_address) in top_docs {
            let retrieved_doc: TantivyDocument = searcher.doc(doc_address)?;
            if let Some(id_val) = retrieved_doc.get_first(self.id_field) {
                if let OwnedValue::Str(ref id_str) = id_val {
                    results.push((id_str.clone(), score));
                }
            }
        }

        Ok(results)
    }

    /// The index writer, waited for: tantivy refuses a second writer at
    /// once, and the other one is usually another request's that is done
    /// in a moment. Asks again every [`WRITER_RETRY`] for up to
    /// [`WRITER_WAIT`] (`wait`: a caller that is about to answer a request
    /// gives a shorter one); `None` when the writer is still taken then. The
    /// index is not marked dirty for that: both callers are the hub's,
    /// which keeps a record of what is still to do in the database and
    /// does it on a later call, so the index need not be built again.
    fn writer_waited_for(
        &self,
        wait: std::time::Duration,
    ) -> Result<Option<IndexWriter>, tantivy::TantivyError> {
        let give_up = std::time::Instant::now() + wait;
        loop {
            match self.index.writer(SINGLE_WRITER_HEAP_BYTES) {
                Ok(writer) => return Ok(Some(writer)),
                Err(tantivy::TantivyError::LockFailure(..)) => {
                    if std::time::Instant::now() >= give_up {
                        tracing::debug!("tantivy writer stayed locked");
                        return Ok(None);
                    }
                    std::thread::sleep(WRITER_RETRY);
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Indexes the documents `read` returns (each replacing the document
    /// with its id) and takes out the ids it returns, through one writer
    /// and one commit.
    ///
    /// A writer another handle holds is waited for
    /// ([`Self::writer_waited_for`]): the hub's requests end with this, and
    /// two that end at the same moment must both get their documents in.
    /// `read` runs only once this call has the writer. A caller that read
    /// its rows first and then waited would write what it read after a
    /// later change was indexed, and leave the index with the older text;
    /// read under the writer, the last write is of the newest rows. A
    /// writer that stays locked is not an error; `read` is not called
    /// then, and the answer is `false`: nothing was written, and the
    /// caller is to call again. `true` once the index holds what `read`
    /// returned.
    pub fn write_many(
        &self,
        read: impl FnOnce() -> (Vec<IndexedDoc>, Vec<String>),
    ) -> Result<bool, tantivy::TantivyError> {
        self.write_many_within(read, None)
    }

    /// [`Self::write_many`] that waits at most `wait` for the writer
    /// instead of [`WRITER_WAIT`]; `None` is [`Self::write_many`].
    pub fn write_many_within(
        &self,
        read: impl FnOnce() -> (Vec<IndexedDoc>, Vec<String>),
        wait: Option<std::time::Duration>,
    ) -> Result<bool, tantivy::TantivyError> {
        let Some(mut writer) = self.writer_waited_for(wait.unwrap_or_else(writer_wait))? else {
            return Ok(false);
        };
        let (upserts, deletes) = read();
        if upserts.is_empty() && deletes.is_empty() {
            return Ok(true);
        }
        for id in &deletes {
            writer.delete_term(tantivy::Term::from_field_text(self.id_field, id));
        }
        for doc in upserts {
            writer.delete_term(tantivy::Term::from_field_text(self.id_field, &doc.id));
            writer.add_document(doc!(
                self.id_field => doc.id,
                self.topic_field => doc.topic.clone(),
                self.topic_exact_field => doc.topic,
                self.summary_field => doc.summary,
                self.content_field => doc.content,
                self.keywords_field => doc.keywords,
            ))?;
        }
        writer.commit()?;
        writer.wait_merging_threads()?;
        Ok(true)
    }

    /// Delete a document by memory ID.
    pub fn delete(&self, id: &str) -> Result<(), tantivy::TantivyError> {
        let mut writer: IndexWriter = match self.index.writer(SINGLE_WRITER_HEAP_BYTES) {
            Ok(w) => w,
            Err(tantivy::TantivyError::LockFailure(..)) => {
                self.mark_dirty();
                tracing::debug!("tantivy writer locked by another process, marking index dirty");
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        let term = tantivy::Term::from_field_text(self.id_field, id);
        writer.delete_term(term);
        writer.commit()?;
        writer.wait_merging_threads()
    }

    /// Rewrites every segment that holds deleted documents without them
    /// and removes the files no segment uses any more.
    ///
    /// Deleting a document only marks it: its terms and stored fields stay
    /// in the segment's files until the segment is merged, which the merge
    /// policy does when it sees fit. This does it now, for the segments
    /// that have deletes and no others, as one merge. Returns how many
    /// segments were rewritten.
    ///
    /// A writer another handle holds is waited for, as in
    /// [`Self::write_many`]; one that stays locked is not an error. The
    /// answer is `None` then: nothing was rewritten, deleted documents may
    /// still be there, and the caller is to call again.
    pub fn purge_deleted(&self) -> Result<Option<usize>, tantivy::TantivyError> {
        let with_deletes: Vec<tantivy::SegmentId> = self
            .index
            .searchable_segment_metas()?
            .into_iter()
            .filter(|segment| segment.num_deleted_docs() > 0)
            .map(|segment| segment.id())
            .collect();
        if with_deletes.is_empty() {
            return Ok(Some(0));
        }
        let Some(mut writer) = self.writer_waited_for(writer_wait())? else {
            return Ok(None);
        };
        // Another writer may have merged or removed them while this one
        // waited.
        let with_deletes: Vec<tantivy::SegmentId> = self
            .index
            .searchable_segment_metas()?
            .into_iter()
            .filter(|segment| segment.num_deleted_docs() > 0)
            .map(|segment| segment.id())
            .collect();
        if with_deletes.is_empty() {
            return Ok(Some(0));
        }
        // The one merge in flight is this one (see `batch_with_threads`).
        writer.set_merge_policy(Box::new(tantivy::merge_policy::NoMergePolicy));
        writer.merge(&with_deletes).wait()?;
        // A searcher of this handle that still reads the old segments would
        // keep their files from being collected.
        self.reader.reload()?;
        writer.garbage_collect_files().wait()?;
        writer.wait_merging_threads()?;
        Ok(Some(with_deletes.len()))
    }

    fn mark_dirty(&self) {
        let _ = std::fs::write(&self.dirty_marker_path, b"dirty");
    }

    /// The index writer, for a test that holds it while another handle
    /// wants it.
    #[cfg(test)]
    pub(crate) fn hold_writer(&self) -> IndexWriter {
        self.index
            .writer(SINGLE_WRITER_HEAP_BYTES)
            .expect("the writer is free")
    }

    /// What the index holds on disk for one token, deleted documents
    /// included: the sum over all segments and tokenized fields of the
    /// token's document frequency. A deleted document's terms stay in its
    /// segment until the segment is merged.
    #[cfg(test)]
    pub(crate) fn term_doc_freq(&self, token: &str) -> Result<u64, tantivy::TantivyError> {
        self.reader.reload()?;
        let searcher = self.reader.searcher();
        let mut total = 0u64;
        for segment in searcher.segment_readers() {
            for field in [
                self.topic_field,
                self.topic_exact_field,
                self.summary_field,
                self.content_field,
                self.keywords_field,
            ] {
                let term = tantivy::Term::from_field_text(field, token);
                total += u64::from(segment.inverted_index(field)?.doc_freq(&term)?);
            }
        }
        Ok(total)
    }

    /// `(segments, documents, deleted documents)` of the committed index.
    #[cfg(test)]
    pub(crate) fn segment_stats(&self) -> Result<(usize, u64, u64), tantivy::TantivyError> {
        self.reader.reload()?;
        let searcher = self.reader.searcher();
        let readers = searcher.segment_readers();
        Ok((
            readers.len(),
            readers.iter().map(|r| u64::from(r.max_doc())).sum(),
            readers
                .iter()
                .map(|r| u64::from(r.num_deleted_docs()))
                .sum(),
        ))
    }

    /// Whether a document that is not deleted has this id.
    #[cfg(test)]
    pub(crate) fn has_live_doc(&self, id: &str) -> Result<bool, tantivy::TantivyError> {
        self.reader.reload()?;
        let searcher = self.reader.searcher();
        let query = TermQuery::new(
            tantivy::Term::from_field_text(self.id_field, id),
            IndexRecordOption::Basic,
        );
        Ok(searcher.search(&query, &tantivy::collector::Count)? > 0)
    }

    /// Build the schema using the jieba tokenizer for all TEXT fields.
    fn build_schema() -> Schema {
        let jieba_text = TextOptions::default().set_indexing_options(
            TextFieldIndexing::default()
                .set_tokenizer(TOKENIZER_NAME)
                .set_index_option(IndexRecordOption::WithFreqsAndPositions),
        );

        let mut schema_builder = Schema::builder();
        schema_builder.add_text_field("id", STRING | STORED);
        schema_builder.add_text_field("topic", jieba_text.clone() | STORED);
        schema_builder.add_text_field("topic_exact", STRING);
        schema_builder.add_text_field("summary", jieba_text.clone());
        schema_builder.add_text_field("content", jieba_text.clone());
        schema_builder.add_text_field("keywords", jieba_text);
        schema_builder.build()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tantivy_basic() {
        let dir = tempfile::tempdir().unwrap();
        let fts = TantivyFts::open(dir.path()).unwrap();

        fts.insert(
            "m1",
            "rust",
            "ownership rules",
            "Rust ownership and borrowing",
            "rust,memory",
        )
        .unwrap();
        fts.insert(
            "m2",
            "python",
            "decorators",
            "Python decorators for functions",
            "python,decorators",
        )
        .unwrap();

        let results = fts.search("ownership", None, 10).unwrap();
        assert!(!results.is_empty());
        assert_eq!(results[0].0, "m1");

        // A zero limit (`rein_recall` with `limit: 0`) is empty, not a panic.
        assert!(fts.search("ownership", None, 0).unwrap().is_empty());

        // Topic filter
        let results = fts.search("ownership", Some("python"), 10).unwrap();
        assert!(results.is_empty());

        // Delete
        fts.delete("m1").unwrap();
        let results = fts.search("ownership", None, 10).unwrap();
        assert!(results.is_empty());
    }

    #[test]
    fn test_tantivy_reopen() {
        let dir = tempfile::tempdir().unwrap();
        {
            let fts = TantivyFts::open(dir.path()).unwrap();
            fts.insert("m1", "rust", "traits", "Rust traits and generics", "rust")
                .unwrap();
        }
        // Reopen — jieba tokenizer must be re-registered
        let fts = TantivyFts::open(dir.path()).unwrap();
        let results = fts.search("traits", None, 10).unwrap();
        assert!(!results.is_empty());
    }

    #[test]
    fn test_tantivy_special_chars() {
        let dir = tempfile::tempdir().unwrap();
        let fts = TantivyFts::open(dir.path()).unwrap();
        fts.insert("m1", "test", "test", "some content", "test")
            .unwrap();

        // Should not crash on special characters
        let results = fts.search("\" OR 1=1; DROP TABLE --", None, 10);
        assert!(results.is_ok());

        let results = fts.search("***^^^", None, 10);
        assert!(results.is_ok());
    }

    #[test]
    fn test_tantivy_cjk_search() {
        let dir = tempfile::tempdir().unwrap();
        let fts = TantivyFts::open(dir.path()).unwrap();

        fts.insert(
            "m1",
            "ai",
            "机器学习基础",
            "机器学习是人工智能的核心技术",
            "机器学习,人工智能",
        )
        .unwrap();
        fts.insert(
            "m2",
            "programming",
            "Rust programming",
            "Rust ownership model",
            "rust,ownership",
        )
        .unwrap();

        // CJK query should find the CJK document
        let results = fts.search("机器学习", None, 10).unwrap();
        assert!(!results.is_empty(), "CJK query should return results");
        assert_eq!(results[0].0, "m1");

        // ASCII query should not find the CJK document
        let results = fts.search("ownership", None, 10).unwrap();
        assert!(!results.is_empty());
        assert_eq!(results[0].0, "m2");
    }

    #[test]
    fn test_tantivy_migration_marker() {
        let dir = tempfile::tempdir().unwrap();
        // First open creates the marker
        let _fts = TantivyFts::open(dir.path()).unwrap();
        assert!(
            dir.path().join(TOKENIZER_MARKER).exists(),
            "marker file should be created on first open"
        );
    }

    /// v0.30.4 D1: `open_existing` MUST return `Err` when the index
    /// dir does not exist.  This is the whole point: the recall read
    /// path falls back to FTS5 instead of recreating an empty dir
    /// mid-swap (which would corrupt the warmup rebuild's promotion).
    #[test]
    fn open_existing_returns_err_when_dir_missing() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("never_created.tantivy");
        assert!(!missing.exists(), "test setup: path must not pre-exist");
        let result = TantivyFts::open_existing(&missing);
        assert!(
            result.is_err(),
            "D1: open_existing must reject a missing index dir, not silently create it"
        );
        // And critically, it must NOT have created the dir as a side
        // effect — that was the v0.30.3 bug.
        assert!(
            !missing.exists(),
            "D1: open_existing must not create the index dir as a side effect"
        );
    }

    /// v0.30.4 D1: `open_existing` MUST succeed against a directory
    /// previously initialized by `open`.  This proves the refactor
    /// (extracting `from_opened_index`) didn't break the happy path.
    #[test]
    fn open_existing_succeeds_against_initialized_index() {
        let dir = tempfile::tempdir().unwrap();
        let index_path = dir.path().join("inited.tantivy");
        // Use `open` to do the first-time setup (creates dir + writes
        // marker + creates fresh index).
        {
            let fts = TantivyFts::open(&index_path).unwrap();
            // Insert a doc so the index has segments
            fts.insert("d1", "Rust topic", "Summary text", "Content text", "k1,k2")
                .unwrap();
        }
        // Now `open_existing` must succeed and behave the same as
        // `open` would for the read path.
        let fts2 = TantivyFts::open_existing(&index_path)
            .expect("D1: open_existing must succeed against an initialized index");
        let results = fts2
            .search("Rust", None, 10)
            .expect("D1: search must work against an open_existing handle");
        assert!(
            results.iter().any(|(id, _)| id == "d1"),
            "D1: open_existing handle must see previously-inserted docs"
        );
    }

    fn segment_count(fts: &TantivyFts) -> usize {
        fts.index.searchable_segment_ids().unwrap().len()
    }

    /// Regression: every `insert` used to open a writer, commit one document
    /// and drop the writer before the merge policy could run, so a live index
    /// ended up with exactly one segment per memory (10,621 segments for
    /// 10,621 rows on the 2026-10-10 audit). Single inserts must let merges
    /// complete so the segment count stays bounded.
    #[test]
    fn single_inserts_do_not_leave_one_segment_per_document() {
        let dir = tempfile::tempdir().unwrap();
        let fts = TantivyFts::open(dir.path()).unwrap();
        for i in 0..40 {
            fts.insert(
                &format!("m{i}"),
                "topic",
                "summary",
                &format!("content number {i}"),
                "kw",
            )
            .unwrap();
        }
        let segments = segment_count(&fts);
        assert!(
            segments < 40,
            "40 single inserts left {segments} segments (one per document)"
        );
        let results = fts.search("content", None, 50).unwrap();
        assert_eq!(results.len(), 40);
    }

    /// Bulk loads (the staged rebuild) must share one writer and commit once,
    /// instead of committing per document.
    #[test]
    fn batch_insert_commits_once() {
        let dir = tempfile::tempdir().unwrap();
        let fts = TantivyFts::open(dir.path()).unwrap();
        let mut batch = fts.batch().unwrap();
        for i in 0..200 {
            batch
                .insert(
                    &format!("m{i}"),
                    "topic",
                    "summary",
                    &format!("content number {i}"),
                    "kw",
                )
                .unwrap();
        }
        batch.commit().unwrap();
        let segments = segment_count(&fts);
        assert!(
            segments <= 2,
            "batch of 200 documents produced {segments} segments"
        );
        let results = fts.search("content", None, 300).unwrap();
        assert_eq!(results.len(), 200);
    }

    /// A writer another handle keeps for longer than this one waits:
    /// nothing is written and nothing is rewritten, the caller is told so,
    /// and the index is not marked dirty. The caller keeps its own record
    /// of what is still to do, so a rebuild of the whole index is not
    /// called for.
    #[test]
    fn a_writer_that_stays_locked_does_not_mark_the_index_dirty() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("idx.tantivy");
        let holder = TantivyFts::open(&path).unwrap();
        let doc = |id: &str| IndexedDoc {
            id: id.into(),
            topic: "topic".into(),
            summary: "summary".into(),
            content: "the okapi fact".into(),
            keywords: "[]".into(),
        };
        // Two documents in one segment, one of them deleted.
        assert!(holder
            .write_many(|| (vec![doc("m1"), doc("m2")], vec![]))
            .unwrap());
        holder.delete("m1").unwrap();
        let waiting = TantivyFts::open_existing(&path).unwrap();
        let writer = holder.hold_writer();
        WRITER_WAIT_FOR_TEST.with(|wait| wait.set(Some(std::time::Duration::from_millis(60))));

        let written = waiting
            .write_many(|| panic!("nothing is read without the writer"))
            .unwrap();
        assert!(!written);
        assert_eq!(waiting.purge_deleted().unwrap(), None);
        assert!(
            !waiting.dirty_marker_path.exists(),
            "the index is not left to a rebuild"
        );
        drop(writer);
        assert_eq!(waiting.purge_deleted().unwrap(), Some(1));
        WRITER_WAIT_FOR_TEST.with(|wait| wait.set(None));
    }

    /// Codex review 2026-10-10 P2: with eight indexing threads a single
    /// commit flushes eight segments, which is exactly the log merge
    /// policy's threshold — it schedules an automatic merge in the
    /// background while `commit` runs its explicit merge over the same
    /// segment ids, and tantivy rejects the explicit merge with
    /// `InvalidArgument` once the automatic one has replaced them. The
    /// batch must disable automatic merges so the final compaction is the
    /// only merge in flight.
    #[test]
    fn batch_commit_does_not_race_automatic_merges() {
        let dir = tempfile::tempdir().unwrap();
        let fts = TantivyFts::open(dir.path()).unwrap();
        for round in 0..5 {
            let mut batch = fts.batch_with_threads(8).unwrap();
            for i in 0..400 {
                batch
                    .insert(
                        &format!("r{round}-m{i}"),
                        "topic",
                        "summary",
                        &format!("content number {i} round {round}"),
                        "kw",
                    )
                    .unwrap();
            }
            batch
                .commit()
                .unwrap_or_else(|e| panic!("round {round}: batch commit failed: {e}"));
            assert_eq!(segment_count(&fts), 1, "round {round}");
        }
        let results = fts.search("content", None, 2500).unwrap();
        assert_eq!(results.len(), 2000);
    }
}
