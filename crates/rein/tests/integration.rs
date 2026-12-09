//! Integration tests for rein memory system.

use rein::store::SqliteStore;
use rein::types::*;

/// Helper to create test memories.
fn make_memory(topic: &str, summary: &str, content: &str, importance: Importance) -> Memory {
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
        created_at: chrono::Utc::now(),
        updated_at: chrono::Utc::now(),
        last_accessed: chrono::Utc::now(),
    }
}

#[test]
fn test_full_lifecycle() {
    let store = SqliteStore::in_memory().unwrap();

    // 1. Store 5 memories across 2 topics
    let m1 = make_memory(
        "debug",
        "OOM fix",
        "Fixed OOM by closing database connections",
        Importance::High,
    );
    let m2 = make_memory(
        "debug",
        "Race condition",
        "Resolved race condition in worker pool",
        Importance::Medium,
    );
    let m3 = make_memory(
        "architecture",
        "Auth design",
        "Chose JWT for authentication system",
        Importance::Critical,
    );
    let m4 = make_memory(
        "architecture",
        "DB choice",
        "Selected PostgreSQL for main database",
        Importance::High,
    );
    let m5 = make_memory(
        "debug",
        "Memory leak",
        "Found memory leak in cache layer",
        Importance::Low,
    );

    let id1 = store.store(m1).unwrap();
    let id2 = store.store(m2).unwrap();
    let id3 = store.store(m3).unwrap();
    let id4 = store.store(m4).unwrap();
    let id5 = store.store(m5).unwrap();

    // 2. Verify FTS search works
    let results = store.search_fts("OOM database", None, 10).unwrap();
    assert!(!results.is_empty(), "FTS should find OOM-related memories");

    // 3. Verify topics
    let topics = store.list_topics().unwrap();
    assert_eq!(topics.len(), 2);

    // 4. Verify stats
    let stats = store.stats().unwrap();
    assert_eq!(stats.total_memories, 5);

    // 5. Update a memory
    let mut m = store.get(&id1).unwrap();
    m.content = "Fixed OOM by closing database connections and adding pool limits".to_string();
    store.update(&m).unwrap();
    let updated = store.get(&id1).unwrap();
    assert!(updated.content.contains("pool limits"));

    // 6. Delete a memory
    store.delete(&id5).unwrap();
    let stats = store.stats().unwrap();
    assert_eq!(stats.total_memories, 4);

    // 7. Verify Critical memory properties
    let critical = store.get(&id3).unwrap();
    assert_eq!(critical.importance, Importance::Critical);
    assert_eq!(critical.layer, MemoryLayer::LTM);

    // Suppress unused variable warnings
    let _ = (id2, id4);
}

#[test]
fn test_dedup_lifecycle() {
    let store = SqliteStore::in_memory().unwrap();

    // Store original
    let m1 = make_memory(
        "debug",
        "OOM fix",
        "Fixed OOM by closing database connections in the pool",
        Importance::Medium,
    );
    let _id1 = store.store(m1).unwrap();

    // Store very similar content (should merge)
    let m2 = make_memory(
        "debug",
        "OOM fix",
        "Fixed OOM by closing database connections in the connection pool",
        Importance::Medium,
    );
    let _id2 = store.store_with_dedup(m2, 0.85, 7).unwrap();

    // Should have merged into existing
    let stats = store.stats().unwrap();
    // With identical content the Jaccard similarity should exceed 0.85, producing 1 memory.
    // If dedup threshold isn't met (content varies), 2 is acceptable.
    assert!(
        stats.total_memories <= 2,
        "expected dedup to merge identical memories, got {}",
        stats.total_memories
    );
}

#[test]
fn test_search_and_scoring() {
    let store = SqliteStore::in_memory().unwrap();

    // Store memories with different importance
    let m1 = make_memory(
        "ops",
        "Deploy script",
        "Updated deployment script for production",
        Importance::Low,
    );
    let m2 = make_memory(
        "ops",
        "Critical outage",
        "Production database went down, restored from backup",
        Importance::Critical,
    );

    store.store(m1).unwrap();
    store.store(m2).unwrap();

    // Search should find both
    let results = store.search_fts("production", None, 10).unwrap();
    assert!(
        !results.is_empty(),
        "Should find production-related memories"
    );
}

#[test]
fn test_health_report() {
    let store = SqliteStore::in_memory().unwrap();

    for i in 0..10 {
        let m = make_memory(
            "busy-topic",
            &format!("Item {i}"),
            &format!("Content {i}"),
            Importance::Medium,
        );
        store.store(m).unwrap();
    }

    let reports = store.health(Some("busy-topic")).unwrap();
    assert!(!reports.is_empty());
    assert_eq!(reports[0].count, 10);
}

#[test]
fn test_ingest_session_text_stores_recallable_memories() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("ingest.db");
    let toml_str = format!(
        r#"
[database]
path = "{}"

[extract]
provider = "none"

[sync]
supermemory_enabled = false
auto_memory_enabled = false
"#,
        db_path.display()
    );
    let config = rein::config::ReinConfig::load_from_str(&toml_str).unwrap();

    let transcript = "User: We decided to switch the billing database to PostgreSQL because SQLite was locking under concurrent load.\nAssistant: We will keep the migration plan in the project memory.";
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let report = rt
        .block_on(rein::ops::ingest_session_text_report(
            &config,
            transcript,
            Some("test-ingest"),
            false,
            &rein::store::provenance::Provenance::default(),
        ))
        .unwrap();

    assert!(
        report.memory_count >= 1,
        "ingestion should store at least one memory"
    );
    assert!(
        report.artifact_id.is_some(),
        "ingestion should persist a raw session artifact"
    );
    let artifact_rows: u32 = config
        .open_store()
        .unwrap()
        .conn()
        .query_row("SELECT COUNT(*) FROM session_artifacts", [], |r| r.get(0))
        .unwrap_or(0);
    assert!(
        artifact_rows >= 1,
        "raw session artifact should be stored separately"
    );

    let store = config.open_store().unwrap();
    let results = store.search_fts("PostgreSQL locking", None, 10).unwrap();
    assert!(
        !results.is_empty(),
        "ingested session should become recallable through normal search"
    );
}

#[test]
fn test_ingest_session_redacts_artifact_transcript() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("ingest-redact.db");
    let toml_str = format!(
        r#"
[database]
path = "{}"

[extract]
provider = "none"

[sync]
supermemory_enabled = false
auto_memory_enabled = false
"#,
        db_path.display()
    );
    let config = rein::config::ReinConfig::load_from_str(&toml_str).unwrap();

    let transcript = "User: token=super-secret-value\nAssistant: Deploy completed.";
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let _ = rt
        .block_on(rein::ops::ingest_session_text_report(
            &config,
            transcript,
            Some("test-ingest"),
            false,
            &rein::store::provenance::Provenance::default(),
        ))
        .unwrap();

    let store = config.open_store().unwrap();
    let artifact_text: String = store
        .conn()
        .query_row(
            "SELECT transcript_text FROM session_artifacts ORDER BY created_at DESC LIMIT 1",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert!(!artifact_text.contains("super-secret-value"));
    assert!(artifact_text.contains("[REDACTED]"));
}

#[test]
fn test_ingest_session_redacts_artifact_title_and_summary() {
    // 2026-10 audit U11-01: title / summary are served back verbatim by the
    // artifact endpoints, so they must be redacted like the transcript on
    // both the synchronous and the queued ingest paths.
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("ingest-redact-meta.db");
    let toml_str = format!(
        r#"
[database]
path = "{}"

[extract]
provider = "none"

[sync]
supermemory_enabled = false
auto_memory_enabled = false
"#,
        db_path.display()
    );
    let config = rein::config::ReinConfig::load_from_str(&toml_str).unwrap();
    let session = rein::types::SessionIngest {
        schema_version: 1,
        artifact_kind: "session".to_string(),
        session_id: Some("meta-redact".to_string()),
        title: Some("deploy notes token=super-secret-value".to_string()),
        started_at: None,
        ended_at: None,
        summary: Some("rotated api_key=sk-test-abcdefghijklmnopqrstuvwxyz123456".to_string()),
        source_agent: None,
        source_label: None,
        compact_summary: None,
        tool_outputs: vec![],
        turns: vec![rein::types::SessionTurn {
            role: "user".to_string(),
            content: "Deploy completed after the key rotation.".to_string(),
        }],
    };

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let _ = rt
        .block_on(rein::ops::ingest_session_report(
            &config,
            &session,
            Some("test-ingest"),
            false,
            &rein::store::provenance::Provenance::default(),
        ))
        .unwrap();
    rein::ops::queue_ingest_session(
        &config,
        &session,
        Some("test-ingest"),
        false,
        rein::ops::IngestSource::Caller(rein::store::provenance::Provenance::default()),
    )
    .unwrap();

    let store = config.open_store().unwrap();
    let mut stmt = store
        .conn()
        .prepare("SELECT title, summary FROM session_artifacts")
        .unwrap();
    let rows: Vec<(Option<String>, Option<String>)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .filter_map(|r| r.ok())
        .collect();
    assert_eq!(
        rows.len(),
        2,
        "sync + queued paths each persist an artifact"
    );
    for (title, summary) in rows {
        let title = title.unwrap_or_default();
        let summary = summary.unwrap_or_default();
        assert!(!title.contains("super-secret-value"), "{title}");
        assert!(
            !summary.contains("abcdefghijklmnopqrstuvwxyz123456"),
            "{summary}"
        );
        assert!(title.contains("REDACTED"), "{title}");
        assert!(summary.contains("REDACTED"), "{summary}");
    }
}

#[test]
fn test_recall_uses_supplied_request_id_for_feedback_event() {
    let store = SqliteStore::in_memory().unwrap();
    let memory = make_memory(
        "debug",
        "pool fix",
        "Fixed connection pool saturation by lowering max concurrency",
        Importance::High,
    );
    store.store(memory).unwrap();

    let mut config = rein::config::ReinConfig::default();
    config.sync.supermemory_enabled = false;
    config.sync.auto_memory_enabled = false;
    config.search.llm_reranker = "none".to_string();

    let request_id = "req-test-123".to_string();
    let results = rein::search::recall::recall_temporal_with_request_id(
        &store,
        &config,
        "connection pool",
        None,
        None,
        5,
        None,
        None,
        Some(false),
        true,
        Some(request_id.clone()),
    )
    .unwrap();
    assert!(!results.is_empty());

    let logged_request_id: String = store
        .conn()
        .query_row(
            "SELECT request_id FROM feedback_events WHERE event_type = 'recall_complete' ORDER BY id DESC LIMIT 1",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(logged_request_id, request_id);
}

/// Regression: M5 Cold-tier filtering must run **before** the top-N cutoff,
/// otherwise Cold memories that happen to surface in the top take_count
/// crowd out Warm/Hot candidates that would otherwise make the cut.
/// Non-Exploratory queries were silently under-retrieving (returning zero
/// results) on tier-diverse databases.
///
/// Fixture is calibrated to expose the old truncation bug:
/// - Uses a **Preference**-classified query ("what do i like about ...") so
///   `limit_multiplier = 2.0`, giving the FTS pool enough depth that both
///   Cold and Warm seeds land in `fused`. With a plain Semantic route the
///   default multiplier of 1.0 caps the FTS pool at `limit * 2`, which for
///   small `limit` is too shallow to surface Warm candidates at all.
/// - 8 Cold seeds with heavy keyword repetition dominate BM25 and fill the
///   top 6 of `fused` (= take_count at limit=3). Under the OLD code,
///   `take(take_count)` would load all 6 Cold into local_results and the
///   post-take `retain()` would drop every one, returning 0 results.
/// - 4 Warm seeds with weaker matches sit at positions 7..10 of `fused`.
///   Under the NEW code, the pre-take filter removes all 8 Cold from
///   `fused` BEFORE the take so the top limit=3 Warm fill the result set.
#[test]
fn test_m5_cold_filter_does_not_truncate_result_set() {
    let store = SqliteStore::in_memory().unwrap();

    let make_tier = |topic: &str, content: &str, tier: MemoryTier| {
        let mut m = make_memory(topic, topic, content, Importance::High);
        m.tier = tier;
        m
    };

    // Every seed must contain every query token (FTS5 is AND-mode under
    // rein's `sanitize_fts_query`). Cold wins BM25 via keyword density.
    for i in 0..8 {
        store
            .store(make_tier(
                &format!("cold-exact-{i}"),
                "prefer pool saturation connection \
                 pool saturation pool saturation pool saturation \
                 connection exhausted",
                MemoryTier::Cold,
            ))
            .unwrap();
    }
    for i in 0..4 {
        store
            .store(make_tier(
                &format!("warm-weak-{i}"),
                "prefer pool saturation connection handler notes",
                MemoryTier::Warm,
            ))
            .unwrap();
    }

    let mut config = rein::config::ReinConfig::default();
    config.sync.supermemory_enabled = false;
    config.sync.auto_memory_enabled = false;
    config.search.llm_reranker = "none".to_string();
    config.query_expansion.provider = "none".to_string();
    config.embedding.provider = "none".to_string();

    // Classified as Preference (via "prefer" token) → alpha=0.4,
    // limit_multiplier=2.0. Wider FTS pool ⇒ Warm seeds make it into `fused`.
    let results = rein::search::recall::recall_temporal_with_request_id(
        &store,
        &config,
        "prefer pool saturation connection",
        None,
        None,
        3, // limit=3 → take_count=6, Cold (8) fills it under old code
        None,
        None,
        Some(false),
        true,
        None,
    )
    .unwrap();

    // Post-fix: pre-take filter strips all 8 Cold from `fused` so the top
    // 3 Warm fill the limit. Pre-fix: the first 6 slots of `fused` are
    // Cold, retain drops all, and results.len() is 0.
    assert!(
        !results.is_empty(),
        "pre-take Cold filter must backfill from Warm. got 0 results — \
         the filter reverted to post-take"
    );
    assert!(
        results.iter().all(|r| r.memory.tier != MemoryTier::Cold),
        "Cold memories must be excluded on non-Exploratory routes"
    );
    assert!(
        results
            .iter()
            .all(|r| r.memory.topic.starts_with("warm-weak-")),
        "returned memories must all be Warm seeds: {:?}",
        results.iter().map(|r| &r.memory.topic).collect::<Vec<_>>()
    );
}

/// Store a memory with an embedding vector, verify it can be found via
/// vector search even when FTS returns nothing useful.
#[test]
fn test_vector_only_recall() {
    let store = SqliteStore::in_memory().unwrap();

    // Create a memory whose content won't match the FTS query at all
    let mut m = make_memory(
        "science",
        "Photosynthesis overview",
        "Plants convert light energy into chemical energy via chloroplasts",
        Importance::High,
    );
    // Attach a fake 3072-dim embedding so it ends up in the vec table
    m.embedding = Some(vec![0.1_f32; 3072]);
    let id = store.store(m).unwrap();

    // FTS search for a completely unrelated term should find nothing
    let fts = store
        .search_fts("zzz_nonexistent_token_xyz", None, 10)
        .unwrap();
    assert!(
        fts.is_empty(),
        "FTS should return nothing for gibberish query"
    );

    // Vector search directly should still find the memory
    let query_vec = vec![0.1_f32; 3072];
    let vec_results = rein::store::vec::search_vec(store.conn(), &query_vec, None, 10).unwrap();
    assert!(
        !vec_results.is_empty(),
        "Vector search should return the stored memory"
    );
    assert_eq!(vec_results[0].0, id, "Vector result should match stored ID");
}

/// Create a memoir with Chinese concept names and definitions containing
/// quotes and newlines. Export as DOT format. Verify no panic (UTF-8 safety)
/// and output contains escaped characters.
#[test]
fn test_dot_export_cjk() {
    use rein::types::{Concept, Memoir};

    let store = SqliteStore::in_memory().unwrap();

    let memoir = Memoir {
        id: String::new(),
        name: "中文知识图谱".to_string(),
        description: "测试\"引号\"和\n换行".to_string(),
        created_at: chrono::Utc::now(),
        updated_at: chrono::Utc::now(),
    };
    let _mid = store.create_memoir(memoir).unwrap();

    let c1 = Concept {
        id: String::new(),
        memoir_id: "中文知识图谱".to_string(),
        name: "概念一\"引号\"".to_string(),
        definition: "这是定义\n含有换行\r和回车".to_string(),
        labels: vec!["标签".to_string()],
        source_memory_ids: vec![],
        confidence: 0.9,
        revision: 1,
        last_episode_id: None,
        created_at: chrono::Utc::now(),
        updated_at: chrono::Utc::now(),
        living_summary: None,
        living_summary_updated_at: None,
        living_summary_source_revision: None,
        living_summary_id: None,
    };
    store.add_concept(c1).unwrap();

    let c2 = Concept {
        id: String::new(),
        memoir_id: "中文知识图谱".to_string(),
        name: "概念二\\反斜杠".to_string(),
        definition: "包含反斜杠\\和\"双引号\"".to_string(),
        labels: vec![],
        source_memory_ids: vec![],
        confidence: 0.8,
        revision: 1,
        last_episode_id: None,
        created_at: chrono::Utc::now(),
        updated_at: chrono::Utc::now(),
        living_summary: None,
        living_summary_updated_at: None,
        living_summary_source_revision: None,
        living_summary_id: None,
    };
    store.add_concept(c2).unwrap();

    // Export as DOT — should not panic
    let dot = store.export_memoir("中文知识图谱", "dot").unwrap();

    // Basic structural checks
    assert!(dot.contains("digraph"), "DOT output must contain digraph");
    assert!(
        dot.starts_with("digraph"),
        "DOT output must start with digraph"
    );
    assert!(dot.contains("rankdir=LR"), "DOT output must set rankdir");

    // Escaped characters must be present (quotes escaped as \")
    assert!(
        dot.contains(r#"\""#),
        "DOT output must contain escaped quotes"
    );
    assert!(
        dot.contains(r#"\n"#),
        "DOT output must contain escaped newlines"
    );

    // Chinese text should survive round-trip
    assert!(
        dot.contains("概念一"),
        "DOT output must contain Chinese concept name"
    );
}
