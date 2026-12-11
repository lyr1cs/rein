//! A hub database refuses ordinary memory writes: the store entry points,
//! the ops built on them, and every mutating op of the inventory.

use super::*;
use crate::hub::state;
use crate::hub::tests::memory;
use crate::ops::inventory::{OpsMcpEntry, OpsMetadata, OpsRestEntry};
use crate::ops::runtime::OpsRuntime;
use crate::store::provenance::Provenance;
use crate::types::traits::MemoryStore;
use crate::types::{Memory, MemoryEvidence, MemoryLayer, Source};
use std::sync::Arc;

/// Two memories with related text, then (for `hub`) the role. A hub cannot
/// be enabled on a database that holds memories, so the fixture writes the
/// role directly, which is also what a hub that derived two memories looks
/// like to the guard.
fn fixture(hub: bool) -> (SqliteStore, String, String) {
    let store = SqliteStore::in_memory().unwrap();
    let (a, b) = fill(&store);
    if hub {
        state::set(store.conn(), state::KEY_ROLE, ROLE_SERVER).unwrap();
    }
    (store, a, b)
}

fn fill(store: &SqliteStore) -> (String, String) {
    let a = store
        .store(memory(
            "deploys",
            "The deploy needs the VPN before it starts.",
            MemoryLayer::LTM,
        ))
        .unwrap();
    let b = store
        .store(memory(
            "deploys",
            "The deploy needs the VPN and a second approval.",
            MemoryLayer::STM,
        ))
        .unwrap();
    // Weak enough for the prune, were it to run.
    store
        .conn()
        .execute("UPDATE memories SET strength = 0.0001 WHERE id = ?1", [&b])
        .unwrap();
    (a, b)
}

/// Everything a guarded write could change, as text.
fn snapshot(store: &SqliteStore) -> Vec<String> {
    let mut out = Vec::new();
    for sql in [
        "SELECT 'm|' || id || '|' || layer || '|' || topic || '|' || summary || '|' || content
                || '|' || keywords || '|' || importance || '|' || status || '|'
                || COALESCE(superseded_by, '') || '|' || related_ids || '|' || concept_ids
                || '|' || COALESCE(archival_summary, '') || '|' || needs_resummerize
           FROM memories ORDER BY id",
        "SELECT 'e|' || canonical_id || '|' || content FROM memory_evidence ORDER BY id",
        "SELECT 'p|' || memory_id || '|' || agent || '|' || project || '|' || origin
           FROM memory_provenance ORDER BY 1",
        "SELECT 'c|' || name FROM concepts ORDER BY 1",
    ] {
        let mut stmt = store.conn().prepare(sql).unwrap();
        out.extend(
            stmt.query_map([], |row| row.get::<_, String>(0))
                .unwrap()
                .map(|row| row.unwrap()),
        );
    }
    out
}

fn replacement() -> Memory {
    memory("deploys", "Deploys need the VPN.", MemoryLayer::LTM)
}

fn evidence(canonical: &str) -> MemoryEvidence {
    MemoryEvidence {
        id: String::new(),
        canonical_id: canonical.to_string(),
        memory_id: None,
        source_topic: "deploys".into(),
        summary: "s".into(),
        content: "evidence text".into(),
        keywords: vec![],
        source: Source::Manual,
        created_at: chrono::Utc::now(),
        imported_at: chrono::Utc::now(),
    }
}

type Write = Box<dyn Fn(&SqliteStore, &str, &str) -> ReinResult<()>>;

fn done<T>(result: ReinResult<T>) -> ReinResult<()> {
    result.map(|_| ())
}

/// Every write entry point of the store for `memories` and their text.
fn store_writes() -> Vec<(&'static str, Write)> {
    let who = || Provenance {
        agent: Some("codex".into()),
        project: Some("app".into()),
        ..Provenance::default()
    };
    vec![
        ("store", Box::new(|s, _, _| done(s.store(replacement())))),
        (
            "update",
            Box::new(|s, a, _| {
                let mut m = s.get(a)?;
                m.content = "rewritten".into();
                s.update(&m)
            }),
        ),
        ("delete", Box::new(|s, a, _| s.delete(a))),
        (
            "delete_forgetting",
            Box::new(|s, a, _| s.delete_forgetting(a)),
        ),
        (
            "delete of an id that does not exist",
            Box::new(|s, _, _| match s.delete("no-such-id") {
                Err(ReinError::NotFound(_)) => Ok(()),
                other => other,
            }),
        ),
        (
            "consolidate",
            Box::new(|s, _, _| done(s.consolidate("deploys"))),
        ),
        (
            "store_with_dedup",
            Box::new(|s, _, _| done(s.store_with_dedup(replacement(), 0.7, 7))),
        ),
        (
            "store_with_dedup_from",
            Box::new(move |s, _, _| done(s.store_with_dedup_from(replacement(), 0.7, 7, &who()))),
        ),
        (
            "store_with_dedup_from_all",
            Box::new(|s, _, _| done(s.store_with_dedup_from_all(replacement(), 0.7, 7, &[]))),
        ),
        (
            "mark_superseded",
            Box::new(|s, a, b| s.mark_superseded(b, a)),
        ),
        (
            "add_memory_evidence",
            Box::new(|s, a, _| done(s.add_memory_evidence(evidence(a)))),
        ),
        (
            "snapshot_memory_as_evidence",
            Box::new(|s, a, _| {
                let m = s.get(a)?;
                done(s.snapshot_memory_as_evidence(a, &m))
            }),
        ),
        (
            "apply_n_merge",
            Box::new(|s, a, b| done(s.apply_n_merge(a, &[b.to_string()]))),
        ),
        (
            "apply_evolution",
            Box::new(|s, a, _| {
                let m = s.get(a)?;
                done(s.apply_evolution(a, &m.content, None))
            }),
        ),
        (
            "auto_link",
            Box::new(|s, a, _| done(s.auto_link(a, 0.1, 5))),
        ),
        ("organize", Box::new(|s, _, _| done(s.organize(0.1, 5)))),
        (
            "consolidate_topics_atomic",
            Box::new(|s, _, _| {
                done(s.consolidate_topics_atomic(&["deploys".to_string()], replacement()))
            }),
        ),
        (
            "consolidate_snapshots_atomic",
            Box::new(|s, a, b| {
                let snapshots = vec![s.get(a)?, s.get(b)?];
                done(s.consolidate_snapshots_atomic(&snapshots, replacement()))
            }),
        ),
        (
            "consolidate_by_ids_atomic",
            Box::new(|s, a, b| {
                done(s.consolidate_by_ids_atomic(&[a.to_string(), b.to_string()], replacement()))
            }),
        ),
        (
            "store_knowledge_units_with_sources",
            Box::new(|s, a, _| {
                let concept = crate::extract::ExtractedConcept {
                    name: "vpn".into(),
                    definition: "a tunnel".into(),
                    labels: vec![],
                    memoir: "infra".into(),
                    concept_type: "tool".into(),
                    quality_confidence: 0.9,
                };
                done(s.store_knowledge_units_with_sources(&[concept], &[], &[a.to_string()]))
            }),
        ),
    ]
}

#[test]
fn every_store_write_entry_point_is_refused_on_a_hub_and_changes_nothing() {
    for (name, write) in store_writes() {
        let (store, a, b) = fixture(true);
        let before = snapshot(&store);
        let result = write(&store, &a, &b);
        match &result {
            Err(error) if is_write_refusal(error) => {}
            other => panic!("{name}: expected the hub refusal, got {other:?}"),
        }
        assert_eq!(snapshot(&store), before, "{name} changed the database");
        assert!(
            store.conn().is_autocommit(),
            "{name} left a transaction open"
        );
    }
}

#[test]
fn every_store_write_entry_point_works_on_an_ordinary_database() {
    for (name, write) in store_writes() {
        let (store, a, b) = fixture(false);
        if let Err(error) = write(&store, &a, &b) {
            panic!("{name}: failed on an ordinary database: {error}");
        }
        assert!(
            store.conn().is_autocommit(),
            "{name} left a transaction open"
        );
    }
}

/// The guard's question is a read. Asked inside a write's own transaction
/// ahead of the write, it makes that write fail at once while another
/// process holds the write lock, where it otherwise waits for it. So the
/// entry points that waited before the guard existed still wait.
///
/// The ones named below do not, for reasons of their own:
/// - `store` called with no scope held asks inside its savepoint, so that
///   the answer and the insert are one transaction. Its callers hold a
///   scope (`store_with_dedup_*`, the QMD import), and then it waits.
/// - consolidation and `store_knowledge_units_with_sources` read what they
///   are about to rewrite inside their own transaction, as they did before.
#[test]
fn the_guard_makes_no_further_write_fail_on_a_held_write_lock() {
    let mut failed = Vec::new();
    for (name, write) in store_writes() {
        let dir = tempfile::tempdir().unwrap();
        let config = ReinConfig::default();
        let path = dir.path().join("memories.db");
        let store = SqliteStore::new(
            &path,
            &config.embedding_model(),
            config.embedding.dimensions,
        )
        .unwrap();
        // `fill` also attaches the full-text table to this connection,
        // which reads the database on a connection's first write.
        let (a, b) = fill(&store);
        let other = rusqlite::Connection::open(&path).unwrap();
        other.execute_batch("BEGIN IMMEDIATE").unwrap();
        let release = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            other.execute_batch("COMMIT").unwrap();
        });
        let result = write(&store, &a, &b);
        release.join().unwrap();
        if result.is_err() {
            failed.push(name);
        }
    }
    assert_eq!(
        failed,
        [
            "store",
            "consolidate",
            "consolidate_topics_atomic",
            "consolidate_snapshots_atomic",
            "consolidate_by_ids_atomic",
            "store_knowledge_units_with_sources",
        ]
    );
}

/// The role row is lost, the upload records are still there.
#[test]
fn upload_rows_without_a_role_still_refuse() {
    for rows in [
        "INSERT INTO hub_uploads (device_id, origin_id, rev, state, received_at, removed_at)
         VALUES ('d1', 'o1', 1, 'withdrawn', 't', 't')",
        "INSERT INTO hub_devices (device_id, name, token_hash, created_at)
         VALUES ('d1', 'laptop', 'hash', 't')",
        "INSERT INTO hub_groups (group_key, memory_id) VALUES ('g', 'm')",
    ] {
        let (store, a, _) = fixture(false);
        store.conn().execute(rows, []).unwrap();
        assert!(state::read(store.conn(), state::KEY_ROLE)
            .unwrap()
            .is_none());
        let refused = store.store(replacement()).unwrap_err();
        assert!(is_write_refusal(&refused), "{refused}");
        let refused = store.delete(&a).unwrap_err();
        assert!(is_write_refusal(&refused), "{refused}");
    }
}

/// The one-statement question and [`is_hub`] agree, whatever makes the
/// database a hub and whichever hub server table is missing.
#[test]
fn the_write_check_agrees_with_is_hub() {
    let makers: [Option<&str>; 5] = [
        None,
        Some("INSERT INTO hub_state (key, value) VALUES ('role', x'00')"),
        Some(
            "INSERT INTO hub_devices (device_id, name, token_hash, created_at)
             VALUES ('d1', 'laptop', 'hash', 't')",
        ),
        Some(
            "INSERT INTO hub_uploads (device_id, origin_id, rev, state, received_at)
             VALUES ('d1', 'o1', 1, 'withdrawn', 't')",
        ),
        Some("INSERT INTO hub_groups (group_key, memory_id) VALUES ('g', 'm')"),
    ];
    let drops: [Option<&str>; 6] = [
        None,
        Some("hub_audit"),
        Some("hub_devices"),
        Some("hub_groups"),
        Some("hub_upload_contributors"),
        Some("hub_uploads"),
    ];
    for maker in makers {
        for drop in drops {
            let store = SqliteStore::in_memory().unwrap();
            if let Some(sql) = maker {
                store.conn().execute(sql, []).unwrap();
            }
            if let Some(table) = drop {
                store
                    .conn()
                    .execute(&format!("DROP TABLE {table}"), [])
                    .unwrap();
            }
            let expected = is_hub(store.conn()).unwrap();
            assert_eq!(
                is_hub_for_write(store.conn()).unwrap(),
                expected,
                "{maker:?} without {drop:?}"
            );
            // An ordinary database keeps working without the tables.
            let stored = store.store(replacement());
            assert_eq!(stored.is_err(), expected, "{maker:?} without {drop:?}");
        }
    }
}

/// Without `hub_state` there is no role to read, but the upload records
/// still decide: a hub that lost the table keeps refusing, and a database
/// that never was a hub keeps the promise of hub sync that a memory write
/// needs no hub table (once the outbox triggers are gone with it).
#[test]
fn a_database_without_hub_state_is_a_hub_exactly_when_its_tables_hold_rows() {
    for hub in [false, true] {
        let store = SqliteStore::in_memory().unwrap();
        store
            .conn()
            .execute_batch(
                "DROP TRIGGER hub_outbox_memories_ai; DROP TRIGGER hub_outbox_memories_au;
                 DROP TRIGGER hub_outbox_memories_ad; DROP TRIGGER hub_outbox_provenance_ai;
                 DROP TABLE hub_state;",
            )
            .unwrap();
        if hub {
            store
                .conn()
                .execute(
                    "INSERT INTO hub_uploads (device_id, origin_id, rev, state, received_at)
                     VALUES ('d1', 'o1', 1, 'withdrawn', 't')",
                    [],
                )
                .unwrap();
        }
        assert_eq!(is_hub_for_write(store.conn()).unwrap(), hub);
        match store.store(replacement()) {
            Ok(_) => assert!(!hub),
            Err(error) => assert!(hub && is_write_refusal(&error), "{error}"),
        }
    }
}

fn checks_during(f: impl FnOnce()) -> u64 {
    let before = WRITE_CHECKS.with(|count| count.get());
    f();
    WRITE_CHECKS.with(|count| count.get()) - before
}

/// What an ordinary database pays: one question per memory write, also
/// where the write runs several guarded functions inside each other.
#[test]
fn an_ordinary_write_asks_once() {
    let (store, a, b) = fixture(false);
    assert_eq!(checks_during(|| drop(store.store(replacement()))), 1);
    assert_eq!(
        checks_during(|| {
            let mut m = store.get(&a).unwrap();
            m.content = "rewritten".into();
            store.update(&m).unwrap();
        }),
        1
    );
    assert_eq!(
        checks_during(|| {
            store
                .store_with_dedup(
                    memory("deploys", "The deploy needs the VPN.", MemoryLayer::LTM),
                    0.3,
                    7,
                )
                .unwrap();
        }),
        1
    );
    let config = ReinConfig::default();
    assert_eq!(
        checks_during(|| {
            crate::ops::store_memory(
                &store,
                &config,
                memory("billing", "Invoices go out on the first.", MemoryLayer::LTM),
                &Provenance::default(),
            )
            .unwrap();
        }),
        1
    );
    assert_eq!(checks_during(|| store.delete(&b).unwrap()), 1);
    // Reads and the columns a hub may write ask nothing.
    assert_eq!(
        checks_during(|| {
            store.get(&a).unwrap();
            store.record_access(&a).unwrap();
            store.apply_decay().unwrap();
        }),
        0
    );
}

/// The hook and ingest paths store several memories, each through several
/// guarded functions: one question for the whole batch.
#[test]
fn a_batch_of_extracted_memories_asks_once() {
    let (config, _tmp, _, _) = file_config(false);
    let two = || {
        let mut second = item();
        second.topic = "billing".into();
        second.content = "Invoices go out on the first of the month".into();
        vec![item(), second]
    };
    let stored_before = |config: &ReinConfig| -> i64 {
        config
            .open_store()
            .unwrap()
            .conn()
            .query_row("SELECT COUNT(*) FROM memories", [], |row| row.get(0))
            .unwrap()
    };
    let before = stored_before(&config);
    assert_eq!(
        checks_during(|| {
            crate::extract::hooks::persist::process_quick_extraction(
                &config,
                two(),
                "codex",
                false,
                &[],
            )
            .unwrap();
        }),
        1
    );
    assert!(stored_before(&config) > before, "the batch was stored");
    let (config, _tmp, _, _) = file_config(false);
    assert_eq!(
        checks_during(|| {
            crate::extract::hooks::persist::process_full_extraction(
                &config,
                crate::extract::llm::ExtractionResult {
                    memories: two(),
                    ..Default::default()
                },
                "codex",
                false,
                &[],
            )
            .unwrap();
        }),
        1
    );
}

/// The one statement is a prepared one on this connection, and it reads
/// what another connection committed: a role written elsewhere refuses the
/// very next write here.
#[test]
fn a_role_written_by_another_connection_refuses_the_next_write() {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("memories.db");
    let ordinary = SqliteStore::new(&path, "test-model", 3072).unwrap();
    ordinary.store(replacement()).unwrap();
    let other = SqliteStore::new(&path, "test-model", 3072).unwrap();
    state::set(other.conn(), state::KEY_ROLE, ROLE_SERVER).unwrap();
    let refused = ordinary.store(replacement()).unwrap_err();
    assert!(is_write_refusal(&refused), "{refused}");
    state::remove(other.conn(), state::KEY_ROLE).unwrap();
    ordinary.store(replacement()).unwrap();
}

/// What a hub still does to its memories: decay, access recording, and a
/// prune that deletes nothing (derived memories are `LTM`; here even a weak
/// `STM` row stays).
#[test]
fn decay_access_recording_and_gc_work_on_a_hub() {
    let (store, a, b) = fixture(true);
    store
        .conn()
        .execute(
            "UPDATE memories SET last_accessed = '2020-01-01T00:00:00+00:00'",
            [],
        )
        .unwrap();
    assert_eq!(store.apply_decay().unwrap(), 2);
    store.record_access(&a).unwrap();
    assert_eq!(store.get(&a).unwrap().access_count, 1);
    assert_eq!(store.prune(0.5).unwrap(), 0);
    assert_eq!(store.prune_memories_only(0.5, false).unwrap(), 0);
    assert_eq!(store.prune_memories_sql_only(0.5).unwrap(), 0);
    store.get(&b).expect("the weak STM row is still there");
    let (decayed, pruned, _) = crate::ops::run_gc(&store, 0.5, false).unwrap();
    assert_eq!((decayed, pruned), (0, 0));
    store.get(&b).expect("the weak STM row is still there");

    // The same prune deletes the row on an ordinary database.
    let (ordinary, _, b) = fixture(false);
    assert_eq!(ordinary.prune_memories_only(0.5, false).unwrap(), 1);
    assert!(ordinary.get(&b).is_err());
}

// ── ops ────────────────────────────────────────────────────────────────

fn file_config(hub: bool) -> (ReinConfig, tempfile::TempDir, String, String) {
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let mut config = ReinConfig::default();
    config.database.path = tmp.path().join("hub.db").to_string_lossy().into_owned();
    config.hooks.buffer_dir = tmp.path().join("buffer").to_string_lossy().into_owned();
    // `gc` on a hub runs the vector backfill: no provider, whatever key
    // the environment of a test run holds.
    config.embedding.provider = "none".to_string();
    let store = config.open_store().unwrap();
    let (a, b) = fill(&store);
    if hub {
        state::set(store.conn(), state::KEY_ROLE, ROLE_SERVER).unwrap();
    }
    (config, tmp, a, b)
}

fn item() -> crate::extract::llm::ExtractedMemory {
    crate::extract::llm::ExtractedMemory {
        topic: "docker".into(),
        summary: "compose setup".into(),
        content: "Use docker compose for local development and testing".into(),
        keywords: vec![],
        importance: "high".into(),
        should_store: true,
        quality_confidence: 0.9,
    }
}

fn assert_refused<T: std::fmt::Debug>(name: &str, result: ReinResult<T>) {
    match &result {
        Err(error) if is_write_refusal(error) => {}
        other => panic!("{name}: expected the hub refusal, got {other:?}"),
    }
}

/// The functions under the ops, called directly: each refuses before it
/// reads a memory, calls a model or queues anything.
#[tokio::test(flavor = "multi_thread")]
async fn the_functions_under_the_ops_refuse_on_a_hub() {
    let (config, _tmp, a, b) = file_config(true);
    let store = config.open_store().unwrap();
    let before = snapshot(&store);
    let groups = crate::ops::resolve_topic_groups(&store, None, &[], None, true, false).unwrap();

    assert_refused(
        "store_memory",
        crate::ops::store_memory(&store, &config, replacement(), &Provenance::default()),
    );
    assert_refused(
        "run_upgrade",
        crate::ops::run_upgrade(&store, &config, None, false).await,
    );
    assert_refused(
        "run_upgrade dry run",
        crate::ops::run_upgrade(&store, &config, None, true).await,
    );
    assert_refused(
        "run_dedup",
        crate::ops::run_dedup(&store, &config, 0.3, false, false),
    );
    assert_refused(
        "run_dedup_scoped",
        crate::ops::dedup::run_dedup_scoped(&store, &config, &groups, 0.3, false, true),
    );
    assert_refused(
        "resolve_dedup_job_async",
        crate::ops::dedup::resolve_dedup_job_async(&store, &config, &a, &b, Some(0.9), "test")
            .await,
    );
    assert_refused(
        "run_resummerize",
        crate::ops::resummerize::run_resummerize(&store, &config, None, false),
    );
    let cold = crate::ops::cold_archive_summary::ColdArchiveConfig::from_ars(&config.ars);
    assert_refused(
        "run_cold_archive_summary",
        crate::ops::cold_archive_summary::run_cold_archive_summary(&store, &config, &cold),
    );
    assert_refused(
        "refresh_one_for_handler",
        crate::ops::cold_archive_summary::refresh_one_for_handler(&store, &config, &cold, &a, true),
    );
    assert_refused(
        "run_consolidation",
        crate::ops::consolidation::run_consolidation(&store, &config, &groups, None, false),
    );
    assert_refused(
        "run_consolidation_async",
        crate::ops::consolidation::run_consolidation_async(&store, &config, &groups, None, false)
            .await,
    );
    assert_refused(
        "run_cleanup_async",
        crate::ops::consolidation::run_cleanup_async(&store, &config, &groups, true, false).await,
    );
    // Returns nothing: it must leave the rows and their flags alone.
    store
        .conn()
        .execute("UPDATE memories SET needs_vec_dedup = 1", [])
        .unwrap();
    crate::ops::dedup::run_vec_dedup(&store, &config);
    let flagged: i64 = store
        .conn()
        .query_row(
            "SELECT COUNT(*) FROM memories WHERE needs_vec_dedup = 1",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(flagged, 2);

    let session = crate::types::SessionIngest {
        schema_version: 1,
        artifact_kind: "session".into(),
        session_id: Some("s-1".into()),
        title: None,
        started_at: None,
        ended_at: None,
        summary: None,
        source_agent: None,
        source_label: None,
        compact_summary: None,
        tool_outputs: vec![],
        turns: vec![crate::types::SessionTurn {
            role: "user".into(),
            content: "We decided to deploy through the VPN from now on.".into(),
        }],
    };
    assert_refused(
        "ingest_session_sync_report",
        crate::ops::ingest_session_sync_report(
            &config,
            &session,
            None,
            false,
            &Provenance::default(),
        ),
    );
    assert_refused(
        "ingest_extraction_report",
        crate::ops::ingest_extraction_report(
            &config,
            &session,
            crate::extract::llm::ExtractionResult {
                memories: vec![item()],
                ..Default::default()
            },
            None,
            false,
            &[],
        ),
    );
    assert_refused(
        "queue_ingest_session",
        crate::ops::queue_ingest_session(
            &config,
            &session,
            None,
            false,
            crate::ops::IngestSource::Caller(Provenance::default()),
        ),
    );
    let quick = crate::extract::hooks::persist::process_quick_extraction(
        &config,
        vec![item()],
        "codex",
        false,
        &[],
    );
    assert!(
        quick.is_err_and(|e| e.to_string().contains(HUB_REFUSES_WRITE)),
        "process_quick_extraction"
    );
    let full = crate::extract::hooks::persist::process_full_extraction(
        &config,
        crate::extract::llm::ExtractionResult {
            memories: vec![item()],
            ..Default::default()
        },
        "codex",
        false,
        &[],
    );
    assert!(
        full.is_err_and(|e| e.to_string().contains(HUB_REFUSES_WRITE)),
        "process_full_extraction"
    );

    assert_eq!(snapshot(&store), before);
    assert_eq!(
        crate::extract::hooks::queue::pending_job_lines(&config).unwrap(),
        0,
        "a refused op queued a job"
    );
}

/// The adaptive pipeline returns at its gate on a hub, before it looks at
/// `[adaptive] enabled` and before it takes its lock or writes its record.
#[test]
fn the_adaptive_pipeline_does_nothing_on_a_hub() {
    for enabled in [true, false] {
        let (mut config, tmp, _, _) = file_config(true);
        config.adaptive.enabled = enabled;
        let store = config.open_store().unwrap();
        let before = snapshot(&store);
        let metadata = |store: &SqliteStore| -> Vec<String> {
            store
                .conn()
                .prepare("SELECT key || '=' || COALESCE(value, '') FROM metadata ORDER BY key")
                .unwrap()
                .query_map([], |row| row.get(0))
                .unwrap()
                .map(|row| row.unwrap())
                .collect()
        };
        let metadata_before = metadata(&store);
        assert!(
            crate::ops::adaptive::run_adaptive_pipeline_with_trigger(&store, &config, "gc")
                .is_none()
        );
        crate::ops::adaptive::run_adaptive_pipeline(&store, &config);
        assert_eq!(snapshot(&store), before);
        assert_eq!(metadata(&store), metadata_before);
        assert!(
            !crate::ops::adaptive::adaptive_pipeline_lock_path(store.db_path()).exists(),
            "the pipeline went past its gate (enabled = {enabled})"
        );
        drop(tmp);
    }
}

/// The gate itself, against the same call on an ordinary database: there
/// the pipeline runs and leaves its record.
#[test]
fn the_adaptive_pipeline_still_runs_on_an_ordinary_database() {
    let (mut config, _tmp, _, _) = file_config(false);
    config.adaptive.enabled = true;
    let store = config.open_store().unwrap();
    assert!(
        crate::ops::adaptive::run_adaptive_pipeline_with_trigger(&store, &config, "gc").is_some()
    );
}

/// The server-start drain of unfinished merge jobs leaves them where they
/// are on a hub and queues nothing.
#[test]
fn the_startup_drain_does_nothing_on_a_hub() {
    let (config, _tmp, a, b) = file_config(false);
    let store = config.open_store().unwrap();
    store
        .conn()
        .execute(
            "INSERT INTO pending_grayzone_jobs (id, candidate_id, result_id, sim, created_at)
             VALUES ('j1', ?1, ?2, 0.6, 't')",
            [&a, &b],
        )
        .unwrap();
    state::set(store.conn(), state::KEY_ROLE, ROLE_SERVER).unwrap();
    assert_eq!(store.drain_pending_grayzone_jobs(&config).unwrap(), 0);
    let left: i64 = store
        .conn()
        .query_row("SELECT COUNT(*) FROM pending_grayzone_jobs", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert_eq!(left, 1);
    assert_eq!(
        crate::extract::hooks::queue::pending_job_lines(&config).unwrap(),
        0
    );
}

/// What each mutating op of the inventory is called with on a hub. The
/// ids are replaced by those of the fixture.
fn op_fixture(op: &str, a: &str, b: &str) -> Option<serde_json::Value> {
    use serde_json::json;
    Some(match op {
        "store" => json!({"topic": "deploys", "content": "A new fact about deploys."}),
        "update" => json!({"id": a, "content": "rewritten"}),
        "forget" => json!({"id": b}),
        "ingest_session" => json!({"content": "user: we deploy through the VPN from now on"}),
        "dedup" => json!({}),
        "organize" => json!({}),
        "consolidate" => json!({"topic": "deploys"}),
        "cleanup" => json!({"all": true}),
        "resummerize" => json!({}),
        "archive_summary_refresh" => json!({"memory_id": a, "force": true}),
        _ => return None,
    })
}

/// Mutating ops a hub still runs, each with the reason.
const ALLOWED_ON_A_HUB: [(&str, &str); 13] = [
    (
        "gc",
        "decay writes `strength` only; the prune deletes nothing on a hub and its concept \
         prune writes no memory row there; the adaptive pipeline returns at its gate; the vector backfill that follows on a hub writes \
         vector rows and no memory row",
    ),
    (
        "feedback",
        "records feedback events and access columns, which are not derived",
    ),
    (
        "doctor_fix",
        "repairs indexes, markers and settings; it writes no memory text, and any store \
         write it reached would be refused by the store",
    ),
    (
        "migrate",
        "`--reindex` writes vectors only; the QMD import stores through `SqliteStore::store`, \
         which refuses (covered by `the_qmd_import_is_refused_on_a_hub`)",
    ),
    (
        "dedup_concepts",
        "merges concepts; on a hub it leaves every memory row as it is \
         (`concept_maintenance_writes_no_memory_row_on_a_hub`)",
    ),
    ("memoir_create", "writes the concept graph, not memories"),
    (
        "memoir_add_concept",
        "writes the concept graph, not memories",
    ),
    ("memoir_refine", "writes the concept graph, not memories"),
    ("memoir_link", "writes the concept graph, not memories"),
    (
        "concept_summary_refresh",
        "writes a concept's summary, not memories",
    ),
    (
        "feedback_concept_summary",
        "records feedback on a concept summary",
    ),
    (
        "judge_synthesis",
        "queues a judge job for a cached synthesis",
    ),
    (
        "judge_concept_summary",
        "queues a judge job for a concept summary",
    ),
];

async fn invoke(
    op: &str,
    runtime: Arc<OpsRuntime>,
    params: serde_json::Value,
) -> ReinResult<String> {
    if let Some(entry) = inventory::iter::<OpsMcpEntry>().find(|entry| entry.op_name == op) {
        return (entry.invoke)(runtime, params).await;
    }
    if let Some(entry) = inventory::iter::<OpsRestEntry>().find(|entry| entry.op_name == op) {
        let body = bytes::Bytes::from(serde_json::to_vec(&params).unwrap());
        return (entry.invoke)(runtime, Default::default(), String::new(), Some(body))
            .await
            .map(|(_, body, _)| String::from_utf8_lossy(&body).into_owned());
    }
    panic!("{op}: a mutating op with a fixture needs an MCP or REST surface to be called through");
}

#[tokio::test(flavor = "multi_thread")]
async fn every_mutating_op_is_refused_on_a_hub_or_allowed_with_a_reason() {
    let mutating: Vec<&OpsMetadata> = inventory::iter::<OpsMetadata>()
        .filter(|op| op.mutating)
        .collect();
    assert!(mutating.len() >= 20, "the inventory was not collected");
    for op in mutating {
        let allowed = ALLOWED_ON_A_HUB
            .iter()
            .find(|(name, _)| *name == op.name)
            .map(|(_, reason)| *reason);
        let (config, _tmp, a, b) = file_config(true);
        let fixture = op_fixture(op.name, &a, &b);
        match (allowed, fixture) {
            (Some(reason), None) => assert!(!reason.is_empty()),
            (None, Some(params)) => {
                let store = config.open_store().unwrap();
                let before = snapshot(&store);
                let runtime = Arc::new(OpsRuntime::for_mcp(Arc::new(config.clone())));
                let result = invoke(op.name, runtime, params).await;
                assert_refused(op.name, result);
                assert_eq!(snapshot(&store), before, "{} changed the hub", op.name);
                assert_eq!(
                    crate::extract::hooks::queue::pending_job_lines(&config).unwrap(),
                    0,
                    "{} queued a job on a hub",
                    op.name
                );
            }
            (Some(_), Some(_)) => panic!("{}: both allowed and expected to refuse", op.name),
            (None, None) => panic!(
                "{}: a mutating op must be refused on a hub (add a fixture) or be on the \
                 allow-list with a reason",
                op.name
            ),
        }
    }
    // The allow-list names real ops only.
    for (name, _) in ALLOWED_ON_A_HUB {
        assert!(
            inventory::iter::<OpsMetadata>().any(|op| op.name == name && op.mutating),
            "{name} is not a mutating op"
        );
    }
}

/// `gc` is on the allow-list: it must succeed on a hub and delete nothing.
#[tokio::test(flavor = "multi_thread")]
async fn the_gc_op_succeeds_on_a_hub_and_deletes_nothing() {
    let (config, _tmp, _, b) = file_config(true);
    let store = config.open_store().unwrap();
    let runtime = Arc::new(OpsRuntime::for_mcp(Arc::new(config.clone())));
    invoke("gc", runtime, serde_json::json!({}))
        .await
        .expect("gc succeeds on a hub");
    store.get(&b).expect("the weak STM row is still there");
}

/// The QMD import behind `rein migrate` stores through the store and is
/// refused there, before the source database is opened.
#[tokio::test(flavor = "multi_thread")]
async fn the_qmd_import_is_refused_on_a_hub() {
    let (config, tmp, _, _) = file_config(true);
    let store = config.open_store().unwrap();
    let result = crate::store::migrate::migrate_from_qmd(
        &tmp.path().join("no-such-qmd.sqlite"),
        &store,
        &config,
        None::<&crate::embed::EmbedderKind>,
    )
    .await;
    assert!(
        result.is_err_and(|e| e.to_string().contains(HUB_REFUSES_WRITE)),
        "migrate_from_qmd"
    );
}

/// The two concept maintenance paths that a hub still runs
/// (`dedup_concepts`, and the concept prune inside `gc`) rewrite
/// `memories.concept_ids` on an ordinary database. On a hub they leave
/// every memory row as it is, also one that names a concept, which no hub
/// code writes.
#[test]
fn concept_maintenance_writes_no_memory_row_on_a_hub() {
    // Last: an ordinary database whose settings table is gone. It cannot
    // be asked for a role and holds no upload: not a hub.
    for (hub, without_settings) in [(true, false), (false, false), (false, true)] {
        let (store, a, b) = fixture(hub);
        let conn = store.conn();
        conn.execute_batch(
            "INSERT INTO memoirs (id, name, created_at, updated_at) VALUES ('m', 'm', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
             INSERT INTO concepts (id, memoir_id, name, definition, created_at, updated_at)
             VALUES ('c-keep', 'm', 'adaptive-engine', 'the longer definition', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00'),
                    ('c-dupe', 'm', 'Adaptive Engine', 'short', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');",
        )
        .unwrap();
        // A spelling of the stored arrays that only a rewrite changes.
        conn.execute(
            "UPDATE memories SET concept_ids = '[ \"c-dupe\" ]' WHERE id = ?1",
            [&a],
        )
        .unwrap();
        conn.execute(
            "UPDATE memories SET concept_ids = '[ ]' WHERE id = ?1",
            [&b],
        )
        .unwrap();
        // A concept the prune removes: low confidence, and its one source
        // was recalled often and never opened.
        conn.execute(
            "INSERT INTO concepts (id, memoir_id, name, definition, source_memory_ids,
                                   confidence, created_at, updated_at)
             VALUES ('c-weak', 'm', 'weak', 'd', json_array(?1), 0.1, '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')",
            [&b],
        )
        .unwrap();
        for _ in 0..6 {
            store.record_recall_hit(std::slice::from_ref(&b));
        }
        let memories = |store: &SqliteStore| -> Vec<String> {
            snapshot(store)
                .into_iter()
                .filter(|row| row.starts_with("m|"))
                .collect()
        };
        let before = memories(&store);
        if without_settings {
            conn.execute_batch("DROP TABLE hub_state").unwrap();
        }

        assert_eq!(store.dedup_concepts().unwrap(), (1, 1));
        assert_eq!(store.prune_low_quality_concepts().unwrap(), 1);
        let concepts: Vec<String> = snapshot(&store)
            .into_iter()
            .filter(|row| row.starts_with("c|"))
            .collect();
        assert_eq!(
            concepts,
            ["c|adaptive-engine"],
            "hub: {hub}, without settings: {without_settings}"
        );

        if hub {
            assert_eq!(memories(&store), before, "no memory row was written");
        } else {
            // What the two do on an ordinary database.
            let ids = |id: &str| -> String {
                store
                    .conn()
                    .query_row(
                        "SELECT concept_ids FROM memories WHERE id = ?1",
                        [id],
                        |r| r.get(0),
                    )
                    .unwrap()
            };
            assert_eq!(ids(&a), "[ \"c-keep\" ]");
            assert_eq!(ids(&b), "[]");
        }
    }
}
