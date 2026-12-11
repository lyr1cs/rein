//! Vectors for a hub's derived memories.
//!
//! A push stores a derived memory without a vector: no embedding runs in
//! the request. The vector rows are written later by the same backfill
//! every database uses (`search::warmup::backfill_missing_vec_rows`), at
//! two moments: when a server starts (its background warmup) and after
//! `rein gc` on a hub ([`backfill_after_gc`]), where the adaptive pipeline
//! that embeds on an ordinary database does not run. The backfill embeds
//! and writes vector rows; it merges nothing and changes no memory row, so
//! every memory stays what its uploads derive to. Until it has run, a new
//! derived memory is found by full-text search only.

use crate::config::ReinConfig;
use crate::embed::EmbedderKind;
use crate::search::warmup::WarmupReport;
use crate::store::SqliteStore;

/// What `rein gc` reports about the backfill on a hub.
pub fn render(report: &WarmupReport) -> String {
    let mut out = format!(
        "{} embedded, {} restored from the cache",
        report.embedded, report.backfilled_from_cache
    );
    if report.skipped_no_provider > 0 {
        out.push_str(&format!(
            ", {} waiting for an embedding provider",
            report.skipped_no_provider
        ));
    }
    if report.errors > 0 {
        out.push_str(&format!(", {} errors", report.errors));
    }
    out
}

/// On a hub, after a real `rein gc`: gives every derived memory that has
/// no vector row one, with the configured embedding provider, and brings
/// HNSW up to date. `None` on a database that is not a hub, where the
/// adaptive pipeline does this.
///
/// Never fails the gc: what could not be embedded is counted in the report
/// and tried again by the next run.
pub fn backfill_after_gc(store: &SqliteStore, config: &ReinConfig) -> Option<WarmupReport> {
    if !matches!(super::is_hub(store.conn()), Ok(true)) {
        return None;
    }
    let embedder = crate::embed::create_embedder(config);
    Some(backfill_with(store, config, embedder.as_ref()))
}

/// [`backfill_after_gc`] with an explicit provider (tests pass a mock),
/// whatever the database is.
pub(crate) fn backfill_with(
    store: &SqliteStore,
    config: &ReinConfig,
    embedder: Option<&EmbedderKind>,
) -> WarmupReport {
    use crate::search::warmup::{
        backfill_missing_vec_rows, publish_hnsw_after_backfill, WarmupOptions,
    };
    let run = backfill_missing_vec_rows(store, config, embedder, WarmupOptions::default());
    // `gc` is a synchronous op that runs on a runtime thread under the
    // servers and on a plain thread elsewhere.
    let report = if let Ok(handle) = tokio::runtime::Handle::try_current() {
        tokio::task::block_in_place(|| handle.block_on(run))
    } else {
        match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(runtime) => runtime.block_on(run),
            Err(_) => {
                tracing::warn!("the vector backfill of a hub could not start");
                return WarmupReport {
                    errors: 1,
                    ..WarmupReport::default()
                };
            }
        }
    };
    publish_hnsw_after_backfill(store, config, &report, false);
    report
}

#[cfg(test)]
mod tests {
    use super::super::{devices, ingest};
    use super::*;
    use crate::embed::MockEmbedder;
    use crate::hub::protocol::HUB_PROTOCOL_VERSION;
    use crate::hub::protocol::{PushItem, PushRequest, PushStatus, WireContributor};

    const DIMS: usize = 8;
    const T1: &str = "2026-03-02T10:00:00+00:00";

    struct Hub {
        dir: tempfile::TempDir,
        config: ReinConfig,
        device: String,
    }

    fn config_in(dir: &tempfile::TempDir) -> ReinConfig {
        let mut config = ReinConfig::default();
        config.database.path = dir.path().join("hub.db").to_string_lossy().into_owned();
        config.hooks.buffer_dir = dir.path().join("buffer").to_string_lossy().into_owned();
        config.embedding.provider = "none".to_string();
        config.embedding.dimensions = DIMS;
        config.query_expansion.provider = "none".to_string();
        config.sync.supermemory_enabled = false;
        config.sync.auto_memory_enabled = false;
        config
    }

    fn hub() -> Hub {
        let dir = tempfile::TempDir::new().unwrap();
        let config = config_in(&dir);
        let store = config.open_store().unwrap();
        super::super::enable(&store, &config).unwrap();
        let device = devices::add(&store, "laptop").unwrap().device_id;
        Hub {
            dir,
            config,
            device,
        }
    }

    fn upsert(origin_id: &str, rev: u64, topic: &str, content: &str) -> PushItem {
        PushItem::Upsert {
            origin_id: origin_id.into(),
            rev,
            content_hash: "not looked at".into(),
            supersedes: vec![],
            topic: topic.into(),
            summary: "a summary".into(),
            content: content.into(),
            keywords: vec!["vpn".into()],
            importance: "medium".into(),
            layer: "LTM".into(),
            source: "hook".into(),
            created_at: T1.into(),
            updated_at: T1.into(),
            contributors: vec![WireContributor {
                agent: "codex".into(),
                project: "app".into(),
                origin: "hook".into(),
                first_seen: T1.into(),
                last_seen: T1.into(),
            }],
        }
    }

    impl Hub {
        fn store(&self) -> SqliteStore {
            self.config.open_store().unwrap()
        }

        fn push(&self, items: Vec<PushItem>) {
            let count = items.len();
            let request = PushRequest {
                protocol: HUB_PROTOCOL_VERSION,
                items,
            };
            let response =
                ingest::receive(&self.store(), &self.config, &self.device, &request).unwrap();
            assert_eq!(response.results.len(), count);
            assert!(response
                .results
                .iter()
                .all(|result| result.status == PushStatus::Stored));
        }

        fn three_notes(&self) {
            self.push(vec![
                upsert("o1", 1, "deploys", "The deploy needs the VPN."),
                // Nearly the same text: two uploads, two memories.
                upsert("o2", 1, "deploys", "The deploy needs the VPN!"),
                upsert("o3", 1, "releases", "Releases are cut on Thursdays."),
            ]);
        }

        fn count(&self, sql: &str) -> i64 {
            self.store()
                .conn()
                .query_row(sql, [], |row| row.get(0))
                .unwrap()
        }

        /// Ids of the memories without a vector row, and of all memories.
        fn unvectored_and_all(&self) -> (Vec<String>, Vec<String>) {
            let store = self.store();
            let ids = |sql: &str| -> Vec<String> {
                store
                    .conn()
                    .prepare(sql)
                    .unwrap()
                    .query_map([], |row| row.get(0))
                    .unwrap()
                    .collect::<Result<_, _>>()
                    .unwrap()
            };
            (
                ids("SELECT id FROM memories
                      WHERE id NOT IN (SELECT id FROM vec_memories) ORDER BY id"),
                ids("SELECT id FROM memories ORDER BY id"),
            )
        }

        fn rows(&self) -> Vec<String> {
            let store = self.store();
            let rows = store
                .conn()
                .prepare(
                    "SELECT id || '|' || topic || '|' || content || '|' || status || '|'
                         || created_at || '|' || updated_at FROM memories ORDER BY id",
                )
                .unwrap()
                .query_map([], |row| row.get(0))
                .unwrap()
                .collect::<Result<Vec<String>, _>>()
                .unwrap();
            rows
        }

        fn in_hnsw(&self, id: &str) -> bool {
            crate::store::hnsw::HnswIndex::open(&self.dir.path().join("hub"), DIMS)
                .unwrap()
                .contains(id)
        }

        fn assert_verified(&self) {
            let report = ingest::verify(&self.store()).unwrap();
            assert!(report.is_clean(), "{report:?}");
        }
    }

    fn mock() -> EmbedderKind {
        EmbedderKind::Mock(MockEmbedder::always(DIMS, vec![0.25; DIMS]))
    }

    #[test]
    fn the_backfill_gives_every_derived_memory_a_vector_and_changes_no_memory() {
        let hub = hub();
        hub.three_notes();
        let (unvectored, all) = hub.unvectored_and_all();
        assert_eq!(all.len(), 3);
        assert_eq!(unvectored, all, "a push writes no vector");
        let before = hub.rows();

        let embedder = mock();
        let report = backfill_with(&hub.store(), &hub.config, Some(&embedder));
        assert_eq!((report.embedded, report.errors), (3, 0), "{report:?}");
        assert_eq!(hub.unvectored_and_all().0, Vec::<String>::new());
        for id in &all {
            assert!(hub.in_hnsw(id), "{id} is in the HNSW index");
        }
        // It embeds; it merges nothing and rewrites no memory.
        assert_eq!(hub.rows(), before);
        hub.assert_verified();
        assert_eq!(render(&report), "3 embedded, 0 restored from the cache");

        // Nothing left to do.
        let again = backfill_with(&hub.store(), &hub.config, Some(&embedder));
        assert_eq!(again.rows_added(), 0, "{again:?}");

        // A changed topic changes the text that is embedded: the row is
        // replaced without its vector, and the next backfill gives it one.
        hub.push(vec![upsert(
            "o3",
            2,
            "release days",
            "Releases are cut on Thursdays.",
        )]);
        assert_eq!(hub.unvectored_and_all().0.len(), 1);
        let third = backfill_with(&hub.store(), &hub.config, Some(&embedder));
        assert_eq!(third.embedded, 1, "{third:?}");
        assert!(hub.unvectored_and_all().0.is_empty());
        hub.assert_verified();
    }

    /// After a gc, with its backfill, the hub is still exactly what
    /// its upload records derive to.
    #[test]
    fn verify_is_clean_after_a_gc_with_its_backfill() {
        let hub = hub();
        hub.three_notes();
        let store = hub.store();
        // Decay has something to do.
        store
            .conn()
            .execute(
                "UPDATE memories SET last_accessed = '2020-01-01T00:00:00+00:00'",
                [],
            )
            .unwrap();
        let outcome = crate::ops::run_gc_adaptive(&store, &hub.config, 0.1, false).unwrap();
        assert_eq!((outcome.decayed, outcome.pruned), (3, 0));
        assert!(outcome.pipeline.is_none(), "no pipeline on a hub");
        let embedder = mock();
        let report = backfill_with(&store, &hub.config, Some(&embedder));
        assert_eq!(report.embedded, 3, "{report:?}");
        hub.assert_verified();
        assert_eq!(hub.count("SELECT COUNT(*) FROM memories"), 3);
    }

    /// Without a provider the backfill restores what the cache holds and
    /// counts the rest as waiting.
    #[test]
    fn without_a_provider_the_backfill_restores_from_the_cache_only() {
        let hub = hub();
        hub.three_notes();
        let store = hub.store();
        let (topic, summary, content): (String, String, String) = store
            .conn()
            .query_row(
                "SELECT topic, summary, content FROM memories WHERE content LIKE 'Releases%'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        crate::embed::EmbedCache::put(
            store.conn(),
            &crate::embed::prepend_metadata(&topic, &summary, &content),
            &hub.config.embedding_model(),
            &[0.5; DIMS],
        )
        .unwrap();
        let report = backfill_with(&store, &hub.config, None);
        assert_eq!(
            (report.backfilled_from_cache, report.skipped_no_provider),
            (1, 2),
            "{report:?}"
        );
        assert_eq!(
            render(&report),
            "0 embedded, 1 restored from the cache, 2 waiting for an embedding provider"
        );
        assert_eq!(hub.unvectored_and_all().0.len(), 2);
    }

    /// The gc op runs the backfill on a hub, and only there, and not for a
    /// dry run. No provider is configured: what the cache holds is restored.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_gc_op_backfills_on_a_hub_and_reports_it() {
        use crate::ops::handlers::maintenance::GcParams;
        use crate::ops::render::IntoCliText;
        use crate::ops::runtime::OpsRuntime;
        use std::sync::Arc;

        let hub = hub();
        hub.three_notes();
        let runtime = OpsRuntime::for_cli(Arc::new(hub.config.clone()));
        let dry = runtime
            .gc(GcParams {
                dry_run: true,
                threshold: None,
            })
            .unwrap();
        assert_eq!(dry.hub_vectors, None);

        let real = runtime.gc(GcParams::default()).unwrap();
        assert_eq!(
            real.hub_vectors.as_deref(),
            Some("0 embedded, 0 restored from the cache, 3 waiting for an embedding provider")
        );
        assert!(real
            .to_cli_text()
            .contains("\nHub vectors: 0 embedded, 0 restored from the cache, 3 waiting"));
        assert_eq!(real.pruned, 0);
        hub.assert_verified();

        // An ordinary database: the field is absent.
        let dir = tempfile::TempDir::new().unwrap();
        let ordinary = config_in(&dir);
        ordinary.open_store().unwrap();
        let out = OpsRuntime::for_cli(Arc::new(ordinary))
            .gc(GcParams::default())
            .unwrap();
        assert_eq!(out.hub_vectors, None);
        assert!(!serde_json::to_string(&out).unwrap().contains("hub_vectors"));
    }

    /// The other moment: a server's start runs the warmup, whose backfill
    /// covers a hub's derived memories like any others.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_startup_warmup_gives_derived_memories_their_vectors() {
        let hub = hub();
        hub.three_notes();
        let before = hub.rows();
        let embedder = mock();
        let report = crate::search::warmup::warmup_with_embedder(
            &hub.store(),
            &hub.config,
            Some(&embedder),
            crate::search::warmup::WarmupOptions::default(),
        )
        .await;
        assert_eq!(report.embedded, 3, "{report:?}");
        assert!(hub.unvectored_and_all().0.is_empty());
        assert_eq!(hub.rows(), before);
        hub.assert_verified();
    }

    /// Runs `body` and returns what it logged at INFO and above.
    fn logged<T>(body: impl FnOnce() -> T) -> (T, String) {
        let captured = crate::hub::tests::Captured::default();
        let capture = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::INFO)
                .with_ansi(false)
                .with_writer(captured.clone())
                .finish(),
        );
        // A second dispatcher keeps the statements enabled for this thread
        // (see the note in the hub push tests).
        let _second = tracing::Dispatch::new(tracing_subscriber::registry());
        let out = tracing::dispatcher::with_default(&capture, body);
        let log = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
        (out, log)
    }

    /// What the backfill logs about a memory it could not give a
    /// vector names no memory: no id, no text, no path.
    #[test]
    fn the_backfill_logs_no_memory_id_text_or_path() {
        let hub = hub();
        hub.three_notes();
        let (_, all) = hub.unvectored_and_all();
        // One text the provider refuses on its own, and vectors of the
        // wrong size for the rest.
        let refusing = EmbedderKind::Mock(
            MockEmbedder::always(DIMS, vec![0.25; DIMS]).rejecting_texts_containing("Thursdays"),
        );
        let wrong_size = EmbedderKind::Mock(MockEmbedder::always(DIMS, vec![0.25; DIMS + 1]));
        let (reports, log) = logged(|| {
            let store = hub.store();
            let first = backfill_with(&store, &hub.config, Some(&wrong_size));
            let second = backfill_with(&store, &hub.config, Some(&refusing));
            (first, second)
        });
        assert_eq!(reports.0.errors, 3, "{:?}", reports.0);
        assert!(
            reports.1.errors + reports.1.unembeddable > 0,
            "{:?}",
            reports.1
        );
        assert!(log.contains("WARN"), "something was reported: {log}");
        for id in &all {
            assert!(!log.contains(id.as_str()), "a memory id: {log}");
        }
        for text in [
            "Thursdays",
            "VPN",
            "hub.db",
            hub.dir.path().to_str().unwrap(),
        ] {
            assert!(!log.contains(text), "{text}: {log}");
        }
    }

    /// A re-embedding of the whole store (`rein migrate --reindex`, or a
    /// warmup after the model changed) names no memory either when one
    /// text is refused or a vector comes back with the wrong size.
    #[test]
    fn a_reindex_logs_no_memory_id_text_or_path() {
        let hub = hub();
        hub.three_notes();
        let (_, all) = hub.unvectored_and_all();
        let refusing = EmbedderKind::Mock(
            MockEmbedder::always(DIMS, vec![0.25; DIMS])
                .rejecting_texts_containing("Thursdays")
                .rejecting_with_status(reqwest::StatusCode::BAD_REQUEST),
        );
        let wrong_size = EmbedderKind::Mock(MockEmbedder::always(DIMS, vec![0.25; DIMS + 1]));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (_, log) = logged(|| {
            let store = hub.store();
            for embedder in [&wrong_size, &refusing] {
                let _ = runtime.block_on(crate::store::migrate::reindex_with_embedder(
                    &store,
                    &hub.config,
                    embedder,
                    crate::store::migrate::ReindexScope::All,
                ));
            }
        });
        assert!(log.contains("WARN"), "something was reported: {log}");
        for id in &all {
            assert!(!log.contains(id.as_str()), "a memory id: {log}");
        }
        for text in [
            "Thursdays",
            "VPN",
            "hub.db",
            hub.dir.path().to_str().unwrap(),
        ] {
            assert!(!log.contains(text), "{text}: {log}");
        }
    }
}
