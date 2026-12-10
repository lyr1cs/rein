//! Hub sync, device side: which memories changed since the hub last heard
//! of them.
//!
//! Schema version 6 (`store/schema.rs`, `create_hub_outbox`) adds three
//! tables and four triggers. The triggers only mark a memory id as dirty in
//! `hub_outbox`; they decide nothing. `hub_state` holds the switch and the
//! other settings, `hub_sent` what the hub holds from this device. The
//! triggers name `hub_state` and `hub_outbox`, so every database needs both
//! tables, enabled or not; an open recreates a missing one
//! (`heal_hub_tables`).
//!
//! `rein sync`, `src/sync/` and `[sync]` are the Supermemory integration and
//! have nothing to do with this module.

pub mod admin;
pub mod client;
pub mod outbox;
// The wire types are kept exactly as the protocol states them; an item is
// built once and serialized, so the variant sizes do not matter.
#[allow(clippy::large_enum_variant)]
pub mod protocol;
pub mod push;
pub mod server;
pub mod state;

#[cfg(test)]
pub(crate) mod tests {
    use super::state;
    use crate::store::provenance::{Provenance, ProvenanceOrigin};
    use crate::store::SqliteStore;
    use crate::types::traits::MemoryStore;
    use crate::types::*;
    use chrono::Utc;
    use rusqlite::Connection;

    pub(crate) fn memory(topic: &str, content: &str, layer: MemoryLayer) -> Memory {
        Memory {
            id: ulid::Ulid::new().to_string(),
            layer,
            topic: topic.to_string(),
            summary: content.chars().take(50).collect(),
            content: content.to_string(),
            keywords: vec![],
            importance: Importance::Medium,
            source: Source::Manual,
            strength: 1.0,
            decay_lambda: 0.02,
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

    /// Collects what a `tracing` subscriber writes.
    #[derive(Clone, Default)]
    pub(crate) struct Captured(pub(crate) std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for Captured {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Captured {
        type Writer = Captured;
        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    fn enabled_store() -> SqliteStore {
        let store = SqliteStore::in_memory().unwrap();
        state::set(store.conn(), state::KEY_ENABLED, "1").unwrap();
        state::set(store.conn(), state::KEY_EVER_ENABLED, "1").unwrap();
        store
    }

    pub(crate) fn who(agent: &str) -> Provenance {
        Provenance {
            agent: Some(agent.to_string()),
            project: Some("app".to_string()),
            origin: ProvenanceOrigin::Local,
        }
    }

    /// Every outbox row: `(memory_id, seq, forgotten, supersedes, enqueued_at)`.
    fn outbox(conn: &Connection) -> Vec<(String, i64, i64, String, String)> {
        conn.prepare(
            "SELECT memory_id, seq, forgotten, supersedes, enqueued_at \
             FROM hub_outbox ORDER BY memory_id",
        )
        .unwrap()
        .query_map([], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
        })
        .unwrap()
        .map(|r| r.unwrap())
        .collect()
    }

    fn seq_of(conn: &Connection, id: &str) -> Option<i64> {
        outbox(conn)
            .into_iter()
            .find(|row| row.0 == id)
            .map(|row| row.1)
    }

    fn exec(conn: &Connection, sql: &str, id: &str) -> usize {
        conn.execute(sql, rusqlite::params![id]).unwrap()
    }

    /// The SQLite behaviours the trigger design depends on, checked against
    /// the SQLite this crate links, on scratch tables.
    #[test]
    fn sqlite_trigger_semantics_the_design_relies_on() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE t (id TEXT PRIMARY KEY, a TEXT, b TEXT);
             CREATE TABLE switch (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             CREATE TABLE fired (name TEXT);
             CREATE TABLE box (id TEXT PRIMARY KEY, seq INTEGER NOT NULL, keep TEXT NOT NULL DEFAULT 'k');
             -- (a) column list without a guard, and with one.
             CREATE TRIGGER plain AFTER UPDATE OF a ON t BEGIN
                 INSERT INTO fired VALUES ('plain');
             END;
             CREATE TRIGGER guarded AFTER UPDATE OF a ON t WHEN old.a IS NOT new.a BEGIN
                 INSERT INTO fired VALUES ('guarded');
             END;
             -- (b) gate on a row that may be missing; (c) several statements.
             CREATE TRIGGER gated AFTER UPDATE OF a ON t
             WHEN (SELECT value FROM switch WHERE key = 'enabled') = '1' BEGIN
                 INSERT INTO box (id, seq) SELECT new.id, 0
                  WHERE NOT EXISTS (SELECT 1 FROM box WHERE id = new.id);
                 UPDATE box SET seq = COALESCE((SELECT MAX(seq) FROM box), 0) + 1
                  WHERE id = new.id;
             END;
             INSERT INTO t VALUES ('x', 'one', NULL), ('y', 'one', NULL);",
        )
        .unwrap();
        let fired = |name: &str| -> i64 {
            conn.query_row(
                "SELECT COUNT(*) FROM fired WHERE name = ?1",
                rusqlite::params![name],
                |r| r.get(0),
            )
            .unwrap()
        };
        let box_rows = || -> Vec<(String, i64, String)> {
            conn.prepare("SELECT id, seq, keep FROM box ORDER BY id")
                .unwrap()
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
                .unwrap()
                .map(|r| r.unwrap())
                .collect()
        };

        // (a) The statement names `a` but leaves its value as it was: the
        // column-list trigger fires anyway, the IS NOT guard suppresses it.
        conn.execute("UPDATE t SET a = 'one' WHERE id = 'x'", [])
            .unwrap();
        assert_eq!((fired("plain"), fired("guarded")), (1, 0));
        // A statement that does not name `a` fires neither.
        conn.execute("UPDATE t SET b = 'other' WHERE id = 'x'", [])
            .unwrap();
        assert_eq!((fired("plain"), fired("guarded")), (1, 0));
        // IS NOT sees a change from and to NULL, which `!=` would not.
        conn.execute("UPDATE t SET a = NULL WHERE id = 'x'", [])
            .unwrap();
        conn.execute("UPDATE t SET a = NULL WHERE id = 'x'", [])
            .unwrap();
        conn.execute("UPDATE t SET a = 'two' WHERE id = 'x'", [])
            .unwrap();
        assert_eq!((fired("plain"), fired("guarded")), (4, 2));

        // (b) No switch row: the scalar subquery is NULL, the WHEN is not
        // true, the user's write succeeds and the body does not run.
        assert!(box_rows().is_empty());
        conn.execute("INSERT INTO switch VALUES ('enabled', '0')", [])
            .unwrap();
        conn.execute("UPDATE t SET a = 'three' WHERE id = 'x'", [])
            .unwrap();
        assert!(box_rows().is_empty());

        // (c) Both statements of the body run, in order, with no conflict
        // clause: first mark inserts, later marks only move `seq`.
        conn.execute("UPDATE switch SET value = '1'", []).unwrap();
        conn.execute("UPDATE t SET a = 'four' WHERE id = 'x'", [])
            .unwrap();
        assert_eq!(box_rows(), vec![("x".into(), 1, "k".into())]);
        conn.execute("UPDATE box SET keep = 'edited'", []).unwrap();
        conn.execute("UPDATE t SET a = 'five' WHERE id = 'y'", [])
            .unwrap();
        conn.execute("UPDATE t SET a = 'six' WHERE id = 'x'", [])
            .unwrap();
        assert_eq!(
            box_rows(),
            vec![
                ("x".into(), 3, "edited".into()),
                ("y".into(), 2, "k".into())
            ]
        );
        // One statement over several rows marks each of them once.
        conn.execute("UPDATE t SET a = 'seven'", []).unwrap();
        let seqs: Vec<i64> = box_rows().into_iter().map(|r| r.1).collect();
        assert!(seqs.contains(&4) && seqs.contains(&5), "{seqs:?}");
    }

    #[test]
    fn nothing_is_marked_while_the_switch_is_off_or_unset() {
        for switch in [None, Some("0")] {
            let store = SqliteStore::in_memory().unwrap();
            let conn = store.conn();
            if let Some(value) = switch {
                state::set(conn, state::KEY_ENABLED, value).unwrap();
            }
            let id = store
                .store(memory("t", "first text", MemoryLayer::LTM))
                .unwrap();
            assert_eq!(
                exec(
                    conn,
                    "UPDATE memories SET content = 'second text' WHERE id = ?1",
                    &id
                ),
                1
            );
            // Second and later terms of the trigger's OR chain.
            assert_eq!(
                exec(
                    conn,
                    "UPDATE memories SET status = 'deprecated' WHERE id = ?1",
                    &id
                ),
                1
            );
            assert_eq!(
                exec(conn, "UPDATE memories SET layer = 'STM' WHERE id = ?1", &id),
                1
            );
            store.record_provenance(&id, &who("codex")).unwrap();
            let provenance: i64 = conn
                .query_row("SELECT COUNT(*) FROM memory_provenance", [], |r| r.get(0))
                .unwrap();
            assert_eq!(provenance, 1);
            store.delete(&id).unwrap();
            let left: i64 = conn
                .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
                .unwrap();
            assert_eq!(left, 0);
            assert!(outbox(conn).is_empty(), "switch {switch:?}");
        }
    }

    #[test]
    fn an_insert_marks_one_row_and_a_content_update_moves_its_seq() {
        let store = enabled_store();
        let conn = store.conn();
        let a = store
            .store(memory("t", "first text", MemoryLayer::LTM))
            .unwrap();
        let rows = outbox(conn);
        assert_eq!(rows.len(), 1);
        let (id, seq, forgotten, supersedes, enqueued_at) = rows[0].clone();
        assert_eq!(
            (id.as_str(), forgotten, supersedes.as_str()),
            (a.as_str(), 0, "[]")
        );
        assert!(seq > 0);
        assert!(
            chrono::DateTime::parse_from_rfc3339(&enqueued_at).is_ok(),
            "enqueued_at must be RFC 3339: {enqueued_at}"
        );

        exec(
            conn,
            "UPDATE memories SET content = 'second text' WHERE id = ?1",
            &a,
        );
        let after = outbox(conn);
        assert_eq!(after.len(), 1, "same row");
        assert!(after[0].1 > seq, "larger seq");
        assert_eq!(after[0].4, enqueued_at, "enqueued_at is set once");

        // A second memory goes behind the first.
        let b = store
            .store(memory("t", "another", MemoryLayer::STM))
            .unwrap();
        assert!(seq_of(conn, &b).unwrap() > seq_of(conn, &a).unwrap());
        // Marking the first again moves it behind the second.
        exec(
            conn,
            "UPDATE memories SET topic = 'renamed' WHERE id = ?1",
            &a,
        );
        assert!(seq_of(conn, &a).unwrap() > seq_of(conn, &b).unwrap());
    }

    #[test]
    fn unlisted_columns_and_unchanged_values_do_not_mark() {
        let store = enabled_store();
        let conn = store.conn();
        let id = store
            .store(memory("t", "first text", MemoryLayer::LTM))
            .unwrap();
        let before = outbox(conn);

        for sql in [
            "UPDATE memories SET strength = 0.25 WHERE id = ?1",
            "UPDATE memories SET access_count = access_count + 1 WHERE id = ?1",
            "UPDATE memories SET last_accessed = '2020-01-01T00:00:00+00:00' WHERE id = ?1",
            "UPDATE memories SET needs_vec_dedup = 1 WHERE id = ?1",
            "UPDATE memories SET needs_resummerize = 1 WHERE id = ?1",
            "UPDATE memories SET tier = 'cold' WHERE id = ?1",
            "UPDATE memories SET cluster_id = 7 WHERE id = ?1",
            "UPDATE memories SET related_ids = '[\"other\"]' WHERE id = ?1",
            "UPDATE memories SET concept_ids = '[\"c\"]' WHERE id = ?1",
            "UPDATE memories SET updated_at = '2020-01-01T00:00:00+00:00' WHERE id = ?1",
            "UPDATE memories SET archival_summary = 's', archival_summary_at = 't', \
             archival_summary_version = 1, needs_archival_summary = 1 WHERE id = ?1",
        ] {
            assert_eq!(exec(conn, sql, &id), 1, "{sql}");
            assert_eq!(outbox(conn), before, "{sql}");
        }

        // The statement names listed columns but changes none of them.
        for sql in [
            "UPDATE memories SET content = content WHERE id = ?1",
            "UPDATE memories SET content = 'first text' WHERE id = ?1",
            "UPDATE memories SET topic = topic, summary = summary, keywords = keywords, \
             importance = importance, layer = layer, superseded_by = superseded_by, \
             status = status, strength = 0.5 WHERE id = ?1",
        ] {
            assert_eq!(exec(conn, sql, &id), 1, "{sql}");
            assert_eq!(outbox(conn), before, "{sql}");
        }

        // The store's full-row UPDATE names every listed column. Its first
        // call on an `active` memory moves `status` to `updated`, which is a
        // listed column, so that call marks. A later call that changes only
        // bookkeeping columns does not.
        let mut same = store.get(&id).unwrap();
        assert_eq!(same.status, MemoryStatus::Active);
        store.update(&same).unwrap();
        let after_first = outbox(conn);
        assert!(after_first[0].1 > before[0].1, "active -> updated marks");
        same = store.get(&id).unwrap();
        assert_eq!(same.status, MemoryStatus::Updated);
        same.strength = 0.75;
        same.access_count += 3;
        same.tier = MemoryTier::Hot;
        same.last_accessed = Utc::now();
        store.update(&same).unwrap();
        assert_eq!(
            outbox(conn),
            after_first,
            "store.update with unchanged text"
        );
    }

    #[test]
    fn each_listed_column_a_delete_and_a_new_contributor_mark() {
        let store = enabled_store();
        let conn = store.conn();
        let id = store
            .store(memory("t", "first text", MemoryLayer::STM))
            .unwrap();
        let other = store
            .store(memory("t", "other text", MemoryLayer::STM))
            .unwrap();

        let mut last = seq_of(conn, &id).unwrap();
        for sql in [
            "UPDATE memories SET content = 'changed' WHERE id = ?1",
            "UPDATE memories SET topic = 'changed' WHERE id = ?1",
            "UPDATE memories SET summary = 'changed' WHERE id = ?1",
            "UPDATE memories SET keywords = '[\"k\"]' WHERE id = ?1",
            "UPDATE memories SET importance = 'high' WHERE id = ?1",
            "UPDATE memories SET layer = 'LTM' WHERE id = ?1",
            "UPDATE memories SET status = 'updated' WHERE id = ?1",
            "UPDATE memories SET status = 'deprecated' WHERE id = ?1",
        ] {
            assert_eq!(exec(conn, sql, &id), 1, "{sql}");
            let now = seq_of(conn, &id).unwrap();
            assert!(now > last, "{sql}");
            last = now;
        }
        // superseded_by: NULL -> id and back, both seen by IS NOT.
        conn.execute(
            "UPDATE memories SET superseded_by = ?2 WHERE id = ?1",
            rusqlite::params![id, other],
        )
        .unwrap();
        let now = seq_of(conn, &id).unwrap();
        assert!(now > last, "superseded_by set");
        last = now;
        exec(
            conn,
            "UPDATE memories SET superseded_by = NULL WHERE id = ?1",
            &id,
        );
        let now = seq_of(conn, &id).unwrap();
        assert!(now > last, "superseded_by cleared");
        last = now;

        // A new contributor marks; the same contributor again does not.
        store.record_provenance(&id, &who("codex")).unwrap();
        let now = seq_of(conn, &id).unwrap();
        assert!(now > last, "first contributor");
        last = now;
        let before = outbox(conn);
        store.record_provenance(&id, &who("codex")).unwrap();
        assert_eq!(outbox(conn), before, "same contributor again");
        store.record_provenance(&id, &who("cursor")).unwrap();
        let now = seq_of(conn, &id).unwrap();
        assert!(now > last, "second contributor");
        last = now;

        // A delete marks the deleted id, whose row stays in the outbox.
        store.delete(&id).unwrap();
        let now = seq_of(conn, &id).expect("the deleted id stays marked");
        assert!(now > last, "delete");
        assert_eq!(outbox(conn).len(), 2);

        // A memory that was never in the outbox is marked by its delete.
        conn.execute("DELETE FROM hub_outbox", []).unwrap();
        store.delete(&other).unwrap();
        assert_eq!(outbox(conn).len(), 1);
        assert_eq!(seq_of(conn, &other), Some(1));
    }

    #[test]
    fn marking_keeps_forgotten_and_supersedes() {
        let store = enabled_store();
        let conn = store.conn();
        let id = store
            .store(memory("t", "first text", MemoryLayer::LTM))
            .unwrap();
        exec(
            conn,
            "UPDATE hub_outbox SET forgotten = 1, supersedes = '[\"old-1\",\"old-2\"]' \
             WHERE memory_id = ?1",
            &id,
        );
        let kept = |conn: &Connection| {
            let row = outbox(conn).into_iter().find(|r| r.0 == id).unwrap();
            (row.2, row.3)
        };
        let expected = (1, "[\"old-1\",\"old-2\"]".to_string());

        let mut last = seq_of(conn, &id).unwrap();
        exec(
            conn,
            "UPDATE memories SET content = 'second text' WHERE id = ?1",
            &id,
        );
        assert!(seq_of(conn, &id).unwrap() > last);
        assert_eq!(kept(conn), expected, "after an update");
        last = seq_of(conn, &id).unwrap();

        store.record_provenance(&id, &who("codex")).unwrap();
        assert!(seq_of(conn, &id).unwrap() > last);
        assert_eq!(kept(conn), expected, "after a contributor");
        last = seq_of(conn, &id).unwrap();

        store.delete(&id).unwrap();
        assert!(seq_of(conn, &id).unwrap() > last);
        assert_eq!(kept(conn), expected, "after the delete");
    }

    /// The triggers that were on `memories` before this migration (FTS,
    /// canonical state, the A12 input epoch, provenance cleanup) keep
    /// working next to the outbox triggers, through a real store delete.
    #[test]
    fn the_older_triggers_on_memories_still_work_next_to_the_outbox_ones() {
        let store = enabled_store();
        let conn = store.conn();
        let epoch = |conn: &Connection| -> i64 {
            conn.query_row(
                "SELECT CAST(value AS INTEGER) FROM metadata WHERE key = 'a12_input_epoch'",
                [],
                |r| r.get(0),
            )
            .unwrap()
        };
        let count = |conn: &Connection, sql: &str, id: &str| -> i64 {
            conn.query_row(sql, rusqlite::params![id], |r| r.get(0))
                .unwrap()
        };
        const FTS: &str = "SELECT COUNT(*) FROM memories_fts WHERE id = ?1";
        const FTS_MATCH: &str =
            "SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH 'zebra' AND id = ?1";
        const CANONICAL: &str =
            "SELECT COUNT(*) FROM memory_canonical_state WHERE memory_id = ?1 AND canonical_id = ?1";
        const PROVENANCE: &str = "SELECT COUNT(*) FROM memory_provenance WHERE memory_id = ?1";

        let e0 = epoch(conn);
        let id = store
            .store(memory("t", "first text", MemoryLayer::LTM))
            .unwrap();
        let e1 = epoch(conn);
        assert!(e1 > e0, "insert advances the epoch");
        assert_eq!(count(conn, FTS, &id), 1);
        assert_eq!(count(conn, CANONICAL, &id), 1);
        assert!(seq_of(conn, &id).is_some());

        exec(
            conn,
            "UPDATE memories SET content = 'a zebra appears' WHERE id = ?1",
            &id,
        );
        let e2 = epoch(conn);
        assert!(e2 > e1, "update advances the epoch");
        assert_eq!(count(conn, FTS_MATCH, &id), 1, "FTS follows the update");

        store.record_provenance(&id, &who("codex")).unwrap();
        assert_eq!(count(conn, PROVENANCE, &id), 1);
        let before_delete = seq_of(conn, &id).unwrap();

        store.delete(&id).unwrap();
        assert!(epoch(conn) > e2, "delete advances the epoch");
        assert_eq!(count(conn, FTS, &id), 0, "FTS row removed");
        assert_eq!(count(conn, PROVENANCE, &id), 0, "provenance removed");
        assert!(matches!(store.get(&id), Err(ReinError::NotFound(_))));
        assert!(
            seq_of(conn, &id).unwrap() > before_delete,
            "the delete is marked"
        );
        assert_eq!(outbox(conn).len(), 1);
    }

    /// Routine maintenance must not queue anything: a decay pass that prunes
    /// nothing and a vec-dedup pass that finds no duplicates only write
    /// columns the hub does not mirror.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_gc_decay_pass_and_a_vec_dedup_pass_leave_the_outbox_alone() {
        use crate::embed::{EmbedderKind, MockEmbedder};

        const MEMORIES: usize = 200;
        const PER_PASS: usize = 50;
        let dims = 256usize;
        let tmp = tempfile::tempdir().unwrap();
        let db_path = tmp.path().join("hub_outbox_maintenance.db");
        let store = SqliteStore::new(&db_path, "mock-embedder", dims).unwrap();
        let conn = store.conn();
        state::set(conn, state::KEY_ENABLED, "1").unwrap();
        state::set(conn, state::KEY_EVER_ENABLED, "1").unwrap();

        for i in 0..MEMORIES {
            let layer = if i % 2 == 0 {
                MemoryLayer::LTM
            } else {
                MemoryLayer::STM
            };
            store
                .store(memory(
                    &format!("topic-{i}"),
                    &format!("memory number {i} about subject-{i}"),
                    layer,
                ))
                .unwrap();
        }
        // Old enough for the decay pass to have work, and flagged for the
        // vec-dedup sweep. Neither column is mirrored by the hub.
        conn.execute(
            "UPDATE memories SET last_accessed = '2026-01-01T00:00:00+00:00', needs_vec_dedup = 1",
            [],
        )
        .unwrap();
        let strengths = |conn: &Connection| -> Vec<f64> {
            conn.prepare("SELECT strength FROM memories ORDER BY id")
                .unwrap()
                .query_map([], |r| r.get(0))
                .unwrap()
                .map(|r| r.unwrap())
                .collect()
        };
        let strengths_before = strengths(conn);

        let before = outbox(conn);
        assert_eq!(before.len(), MEMORIES, "every insert was marked");

        // Decay without prune: no strength is below a threshold of zero.
        let (decayed, pruned, _concepts) = crate::ops::run_gc(&store, 0.0, false).unwrap();
        assert_eq!(decayed as usize, MEMORIES, "the decay pass wrote every row");
        assert_eq!(pruned, 0);
        assert_ne!(strengths(conn), strengths_before, "strengths moved");
        assert_eq!(outbox(conn), before, "after the decay pass");

        // Vec-dedup with one distinct unit vector per memory: nothing is
        // similar to anything, so nothing merges.
        let mut config = crate::config::ReinConfig::default();
        config.embedding.dimensions = dims;
        config.async_memory.max_jobs_per_run = PER_PASS;
        config.async_memory.batch_size = PER_PASS;
        let flagged = |conn: &Connection| -> usize {
            conn.query_row(
                "SELECT COUNT(*) FROM memories WHERE needs_vec_dedup = 1",
                [],
                |r| r.get::<_, i64>(0),
            )
            .unwrap() as usize
        };
        let mut passes = 0usize;
        while flagged(conn) > 0 {
            assert!(passes < MEMORIES / PER_PASS, "the sweep must finish");
            let responses = (0..PER_PASS)
                .map(|slot| {
                    let mut v = vec![0.0f32; dims];
                    v[passes * PER_PASS + slot] = 1.0;
                    Ok(v)
                })
                .collect();
            let mock = EmbedderKind::Mock(MockEmbedder::with_responses(dims, responses));
            crate::ops::dedup::run_vec_dedup_with_embedder(&store, &config, mock);
            passes += 1;
        }
        assert_eq!(passes, MEMORIES / PER_PASS);
        let vectors: i64 = conn
            .query_row("SELECT COUNT(*) FROM vec_memories", [], |r| r.get(0))
            .unwrap();
        assert_eq!(vectors as usize, MEMORIES, "every memory was embedded");
        let live: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM memories \
                 WHERE superseded_by IS NULL AND status = 'active'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(live as usize, MEMORIES, "nothing was merged");
        assert_eq!(outbox(conn), before, "after the vec-dedup passes");
    }

    /// What a write to `memories` does while one hub table is missing, as
    /// observed: SQLite resolves the tables of a trigger's program when the
    /// statement that fires it is prepared, whatever the trigger's `WHEN`
    /// then says. So without `hub_outbox` or `hub_state`, storing a memory,
    /// deleting one and changing a column the update trigger names all fail
    /// with "no such table", whether the switch is on, off or was never
    /// set. An update that names none of those columns goes through.
    /// `hub_sent` is in no trigger: plain writes go through without it, and
    /// only a forget fails (once the hub was ever enabled). The next open
    /// recreates a missing table (`store/schema.rs`, `heal_hub_tables`).
    #[test]
    fn a_missing_hub_table_fails_writes_to_memories_as_observed() {
        const NOTE: &str = crate::hub::outbox::FORGET_NOTE_FAILED;
        for table in ["hub_outbox", "hub_state", "hub_sent"] {
            for (enabled, ever) in [(Some("1"), true), (Some("0"), true), (None, false)] {
                let case = format!("{table}, switch {enabled:?}");
                let store = SqliteStore::in_memory().unwrap();
                let conn = store.conn();
                if let Some(value) = enabled {
                    state::set(conn, state::KEY_ENABLED, value).unwrap();
                }
                if ever {
                    state::set(conn, state::KEY_EVER_ENABLED, "1").unwrap();
                }
                let kept = store.store(memory("t", "kept", MemoryLayer::LTM)).unwrap();
                let gone = store.store(memory("t", "gone", MemoryLayer::LTM)).unwrap();
                let forgot = store
                    .store(memory("t", "forgot", MemoryLayer::LTM))
                    .unwrap();
                conn.execute_batch(&format!("DROP TABLE {table}")).unwrap();

                let text = |result: ReinResult<()>| match result {
                    Ok(()) => "ok".to_string(),
                    Err(error) => error.to_string(),
                };
                let stored = text(
                    store
                        .store(memory("t", "new", MemoryLayer::LTM))
                        .map(|_| ()),
                );
                let mut changed = store.get(&kept).unwrap();
                changed.content = "changed".into();
                let updated = text(store.update(&changed));
                let unnamed = conn.execute(
                    "UPDATE memories SET strength = 0.5 WHERE id = ?1",
                    rusqlite::params![kept],
                );
                let deleted = text(store.delete(&gone));
                let forgotten = text(store.delete_forgetting(&forgot));

                assert_eq!(unnamed.ok(), Some(1), "{case}");
                let no_table = format!("database error: no such table: main.{table}");
                let in_a_trigger = table != "hub_sent";
                let plain = if in_a_trigger {
                    no_table.as_str()
                } else {
                    "ok"
                };
                assert_eq!(stored, plain, "{case}: store");
                assert_eq!(updated, plain, "{case}: update");
                assert_eq!(deleted, plain, "{case}: delete");
                let forget = match (table, ever) {
                    // Nobody can say the hub was ever enabled: the note
                    // writes nothing and the delete trigger fails.
                    ("hub_state", _) | ("hub_outbox", false) => no_table.clone(),
                    ("hub_sent", false) => "ok".to_string(),
                    _ => format!("config error: {NOTE}"),
                };
                assert_eq!(forgotten, forget, "{case}: forget");
                // What failed changed nothing.
                let rows: i64 = conn
                    .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
                    .unwrap();
                let expected = match (in_a_trigger, ever) {
                    (true, _) => 3,
                    (false, true) => 3, // one stored, one deleted, the forget failed
                    (false, false) => 2, // one stored, one deleted, one forgotten
                };
                assert_eq!(rows, expected, "{case}: rows");
            }
        }
    }
}
