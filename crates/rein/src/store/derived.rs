//! The derived memories of a hub database: the one path that writes them.
//!
//! On a hub every ordinary write entry point for `memories` refuses
//! (`SqliteStore::guard_memory_write`). The functions here do not go
//! through those entry points and so are the only bypass: they run plain
//! statements and the free helpers of `store/sqlite.rs` inside the
//! transaction of their caller, which has just changed the upload records
//! the row is derived from: `hub::server::ingest` for what a device
//! pushed, and `hub::server::operate` for what the operator removes
//! (through `ingest::rederive`, and directly when the whole hub is purged
//! and no upload record is left to derive from). Nothing else may call
//! them.

use super::provenance::ProvenanceRow;
use super::sqlite::clean_derived_memory_refs;
use super::{vec, SqliteStore};
use crate::hub::server::derive::{DerivedMemory, DerivedProvenance};
use crate::types::{ReinError, ReinResult};
use chrono::{DateTime, Utc};
use rusqlite::OptionalExtension;

/// What [`SqliteStore::replace_derived_memory`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DerivedWrite {
    /// There was no row with this id.
    Created,
    /// The row was replaced. `vector_kept`: the text that is embedded did
    /// not change, so the vector row and the access columns were kept.
    Replaced { vector_kept: bool },
}

/// The fields of a stored derived row that a group's derivation decides,
/// as they are stored.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StoredDerived {
    pub topic: String,
    pub summary: String,
    pub content: String,
    /// The stored JSON array; `None` when it does not read as one.
    pub keywords: Option<Vec<String>>,
    pub importance: String,
    pub source: String,
    pub layer: String,
    pub created_at: String,
    /// Ordered by `(agent, project, origin)`.
    pub provenance: Vec<DerivedProvenance>,
}

impl StoredDerived {
    /// Whether the stored row is exactly what `derived` asks for: topic,
    /// summary, content, keywords, importance, source, layer, `created_at`
    /// and the provenance set. Nothing else is compared.
    pub(crate) fn equals(&self, derived: &DerivedMemory) -> bool {
        self.topic == derived.topic
            && self.summary == derived.summary
            && self.content == derived.content
            && self.keywords.as_deref() == Some(derived.keywords.as_slice())
            && self.importance == derived.importance.as_str()
            && self.source == derived.source.as_str()
            && self.layer == layer_text(derived)
            && self.created_at == derived.created_at
            && self.provenance == derived.provenance
    }
}

fn layer_text(derived: &DerivedMemory) -> &'static str {
    match derived.layer {
        crate::types::MemoryLayer::LTM => "LTM",
        crate::types::MemoryLayer::STM => "STM",
    }
}

const NEEDS_TRANSACTION: &str = "a derived memory is written inside its upload's transaction";

/// How long a refresh of the side indexes waits for a Tantivy writer or
/// an HNSW lock another holder has (another process: a removal command, a
/// rebuild).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IndexWait {
    /// As long as the indexes wait by themselves: Tantivy's writer for
    /// its own wait, the HNSW lock until it is free.
    Patient,
    /// Tantivy's writer for its own wait, the HNSW lock not at all: for a
    /// caller that tries again anyway (an operator command before its last
    /// try). A rebuild holds the HNSW lock for as long as it takes.
    NotForTheHnswLock,
    /// For a caller that is about to answer a request: at most this long
    /// for Tantivy's writer, and not at all for the HNSW lock, which can
    /// only be waited for without a bound.
    AtMost(std::time::Duration),
}

impl IndexWait {
    fn for_the_tantivy_writer(self) -> Option<std::time::Duration> {
        match self {
            Self::Patient | Self::NotForTheHnswLock => None,
            Self::AtMost(wait) => Some(wait),
        }
    }

    fn for_the_hnsw_lock(self) -> bool {
        self == Self::Patient
    }
}

impl SqliteStore {
    fn require_transaction(&self) -> ReinResult<()> {
        if self.conn.is_autocommit() {
            return Err(ReinError::Config(NEEDS_TRANSACTION.into()));
        }
        Ok(())
    }

    /// The derived fields of the row `id` as stored, `None` without a row.
    pub(crate) fn stored_derived(&self, id: &str) -> ReinResult<Option<StoredDerived>> {
        let row = self
            .conn
            .query_row(
                "SELECT topic, summary, content, keywords, importance, source, layer, created_at
                   FROM memories WHERE id = ?1",
                rusqlite::params![id],
                |row| {
                    Ok(StoredDerived {
                        topic: row.get(0)?,
                        summary: row.get(1)?,
                        content: row.get(2)?,
                        keywords: serde_json::from_str(&row.get::<_, String>(3)?).ok(),
                        importance: row.get(4)?,
                        source: row.get(5)?,
                        layer: row.get(6)?,
                        created_at: row.get(7)?,
                        provenance: Vec::new(),
                    })
                },
            )
            .optional()?;
        let Some(mut stored) = row else {
            return Ok(None);
        };
        let mut stmt = self.conn.prepare_cached(
            "SELECT agent, project, origin, first_seen, last_seen FROM memory_provenance
              WHERE memory_id = ?1 ORDER BY agent, project, origin",
        )?;
        stored.provenance = stmt
            .query_map(rusqlite::params![id], |row| {
                Ok(DerivedProvenance {
                    agent: row.get(0)?,
                    project: row.get(1)?,
                    origin: row.get(2)?,
                    first_seen: row.get(3)?,
                    last_seen: row.get(4)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Some(stored))
    }

    /// Puts the memory `derived` at `id`, in the caller's transaction: the
    /// row that is there (if any) is deleted with everything that hangs on
    /// it, and a fresh row is inserted. It is never an `UPDATE`: a derived
    /// row has no history of its own, its status stays `active`, and no
    /// earlier text is left behind in `memory_evidence`.
    ///
    /// The new row has the derived fields, `created_at` as derived, layer
    /// `LTM`, one evidence row holding its own text, and exactly the
    /// derived provenance rows with their timestamps.
    ///
    /// When the text that is embedded (`embed::prepend_metadata` of topic,
    /// summary and content) is the same as the old row's, the vector row
    /// is left where it is and `strength`, `access_count` and
    /// `last_accessed` are carried over. Otherwise the vector row is
    /// deleted and the three start fresh; no embedding runs here.
    ///
    /// References to `id` in other rows are left alone: the id stays valid.
    /// Tantivy and HNSW are not touched; the caller brings them up to date
    /// after its transaction ([`Self::refresh_derived_indexes`]).
    pub(crate) fn replace_derived_memory(
        &self,
        id: &str,
        derived: &DerivedMemory,
        decay_lambda: f64,
        now: DateTime<Utc>,
    ) -> ReinResult<DerivedWrite> {
        self.require_transaction()?;
        let old: Option<(String, String, String, f64, i64, String)> = self
            .conn
            .query_row(
                "SELECT topic, summary, content, strength, access_count, last_accessed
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
            .optional()?;
        let now_text = now.to_rfc3339();
        let embedded =
            crate::embed::prepend_metadata(&derived.topic, &derived.summary, &derived.content);
        let kept = old.as_ref().and_then(
            |(topic, summary, content, strength, access_count, last_accessed)| {
                (crate::embed::prepend_metadata(topic, summary, content) == embedded)
                    .then(|| (*strength, *access_count, last_accessed.clone()))
            },
        );

        if old.is_some() {
            // Explicit, not left to the foreign key: the old text must be
            // gone on every connection, whatever its pragmas.
            self.conn.execute(
                "DELETE FROM memory_evidence WHERE canonical_id = ?1 OR memory_id = ?1",
                rusqlite::params![id],
            )?;
            self.conn.execute(
                "DELETE FROM cold_archive WHERE memory_id = ?1",
                rusqlite::params![id],
            )?;
            self.conn
                .execute("DELETE FROM memories WHERE id = ?1", rusqlite::params![id])?;
            if kept.is_none() {
                vec::delete_embedding(&self.conn, id)?;
            }
        }

        let (strength, access_count, last_accessed) =
            kept.clone()
                .unwrap_or((f64::from(derived.strength), 0, now_text.clone()));
        let keywords_json = serde_json::to_string(&derived.keywords)?;
        self.conn.execute(
            "INSERT INTO memories (id, layer, topic, summary, content, keywords, importance,
                 source, strength, decay_lambda, access_count, superseded_by, related_ids,
                 concept_ids, status, tier, cluster_id, created_at, updated_at, last_accessed)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, NULL, '[]', '[]', 'active',
                     ?12, NULL, ?13, ?14, ?15)",
            rusqlite::params![
                id,
                layer_text(derived),
                derived.topic,
                derived.summary,
                derived.content,
                keywords_json,
                derived.importance.as_str(),
                derived.source.as_str(),
                strength,
                decay_lambda,
                access_count,
                derived.tier.to_string(),
                derived.created_at,
                now_text,
                last_accessed,
            ],
        )?;
        self.conn.execute(
            "INSERT INTO memory_evidence (id, canonical_id, memory_id, source_topic, summary,
                 content, keywords, source, created_at, imported_at)
             VALUES (?1, ?2, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            rusqlite::params![
                ulid::Ulid::new().to_string(),
                id,
                derived.topic,
                derived.summary,
                derived.content,
                keywords_json,
                derived.source.as_str(),
                derived.created_at,
                now_text,
            ],
        )?;
        self.refresh_canonical_state(id)?;
        let rows: Vec<ProvenanceRow> = derived
            .provenance
            .iter()
            .map(|row| ProvenanceRow {
                agent: row.agent.clone(),
                project: row.project.clone(),
                origin: row.origin.clone(),
                first_seen: row.first_seen.clone(),
                last_seen: row.last_seen.clone(),
            })
            .collect();
        self.replace_provenance(id, &rows)?;

        Ok(match old {
            None => DerivedWrite::Created,
            Some(_) => DerivedWrite::Replaced {
                vector_kept: kept.is_some(),
            },
        })
    }

    /// Removes the derived memory `id`, in the caller's transaction: the
    /// references concepts and episodes hold to it are cleaned first
    /// (`clean_derived_memory_refs`, which says why no row of `memories`
    /// can refer to it), then the row goes with its evidence, provenance,
    /// canonical state and vector. Returns whether there was a row.
    pub(crate) fn remove_derived_memory(&self, id: &str) -> ReinResult<bool> {
        self.require_transaction()?;
        clean_derived_memory_refs(&self.conn, id)?;
        // Explicit, not left to the foreign key, which a connection may
        // have switched off.
        self.conn.execute(
            "DELETE FROM memory_canonical_state WHERE memory_id = ?1",
            rusqlite::params![id],
        )?;
        self.conn.execute(
            "DELETE FROM memory_evidence WHERE canonical_id = ?1 OR memory_id = ?1",
            rusqlite::params![id],
        )?;
        self.conn.execute(
            "DELETE FROM cold_archive WHERE memory_id = ?1",
            rusqlite::params![id],
        )?;
        self.conn.execute(
            "DELETE FROM memory_provenance WHERE memory_id = ?1",
            rusqlite::params![id],
        )?;
        let rows = self
            .conn
            .execute("DELETE FROM memories WHERE id = ?1", rusqlite::params![id])?;
        vec::delete_embedding(&self.conn, id)?;
        Ok(rows > 0)
    }

    /// Brings Tantivy up to date for derived memories that were written or
    /// removed, from what the database holds now. Call it after the
    /// transactions committed, once for all ids.
    ///
    /// A row that exists is indexed again and one that does not is taken
    /// out, all through one writer and one commit. The rows are read once
    /// the writer is held, so that of two callers that changed the same
    /// memory the one that writes the index last writes the row as it is
    /// then. Nothing fails the caller.
    ///
    /// Returns whether the index now agrees with the database for every
    /// id; `false` when nothing or not everything was written (the writer
    /// stayed locked, a rebuild is running, a row could not be read, the
    /// write failed). The caller keeps its record of the ids then and
    /// calls again.
    ///
    /// `wait` is how long a writer or a lock another holder has is waited
    /// for ([`IndexWait`]).
    pub(crate) fn refresh_derived_tantivy(&self, ids: &[&str], wait: IndexWait) -> bool {
        if ids.is_empty() {
            return true;
        }
        let read_all = std::cell::Cell::new(true);
        let read = || {
            let mut docs = Vec::new();
            let mut gone = Vec::new();
            let mut unreadable = false;
            for id in ids {
                let row: rusqlite::Result<Option<(String, String, String, String)>> = self
                    .conn
                    .query_row(
                        "SELECT topic, summary, content, keywords FROM memories WHERE id = ?1",
                        rusqlite::params![id],
                        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
                    )
                    .optional();
                match row {
                    Ok(Some((topic, summary, content, keywords))) => {
                        docs.push(super::tantivy_fts::IndexedDoc {
                            id: (*id).to_string(),
                            topic,
                            summary,
                            content,
                            keywords,
                        })
                    }
                    Ok(None) => gone.push((*id).to_string()),
                    Err(error) => {
                        tracing::debug!(
                            error = %error,
                            "derived row could not be read for indexing"
                        );
                        unreadable = true;
                    }
                }
            }
            if unreadable {
                self.mark_tantivy_dirty();
                read_all.set(false);
            }
            (docs, gone)
        };
        let indexed = self.write_many_to_tantivy(read, wait.for_the_tantivy_writer());
        indexed && read_all.get()
    }

    /// Takes out of HNSW every id of `ids` that has no vector row now, all
    /// of them under one lock. For derived memories whose vector may be
    /// gone, after their transactions committed. Nothing fails the caller.
    ///
    /// Returns whether HNSW now holds none of them; `false` when it could
    /// not be written and was marked dirty instead, and when its lock was
    /// taken and `wait` says not to wait for it (not marked dirty: the
    /// caller keeps its record and calls again).
    pub(crate) fn refresh_derived_hnsw(&self, ids: &[&str], wait: IndexWait) -> bool {
        self.remove_unvectored_from_hnsw(ids, wait.for_the_hnsw_lock())
    }
}
