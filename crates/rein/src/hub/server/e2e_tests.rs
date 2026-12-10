//! The device's push against the hub's handler, end to end: two device
//! databases, the real `Pusher` (`hub::push::run_push_with`) with the real
//! HTTP client, and a hub database served on a loopback port by the
//! server's own per-request function (`mcp::server::serve_request`, which
//! `run_http` calls for every request). Nothing answers in the hub's
//! place.
//!
//! The harness adds two things around `serve_request`, both outside it: it
//! reads a request's body before handing it on, to keep the bytes for a
//! replay, and it can drop an answer after the hub has applied the request
//! (the connection is closed without a response).
//!
//! Every scenario looks at both sides: what the device recorded
//! (`hub_sent`, `hub_outbox`, the push report) and what the hub holds
//! (`hub_uploads`, groups, the derived memories and their provenance,
//! `ingest::verify`).

use super::{devices, ingest};
use crate::auth::AuthPolicy;
use crate::config::ReinConfig;
use crate::hub::admin::{self, EnableOptions};
use crate::hub::client::{HubClient, PushError, Transport};
use crate::hub::outbox;
use crate::hub::protocol::{PushResponse, PushStatus};
use crate::hub::push::{run_push_with, PushOptions, PushReport, Settings, TokenSource};
use crate::hub::state;
use crate::hub::tests::memory;
use crate::mcp::server::{build_mcp_http_service, serve_request, HttpServing};
use crate::store::provenance::{Provenance, ProvenanceOrigin};
use crate::store::SqliteStore;
use crate::types::traits::MemoryStore;
use crate::types::{MemoryLayer, MemoryStatus};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

const OWNER: &str = "owner-token-TESTVALUE-3f2a";
const DIMS: usize = 8;

// ── the hub ────────────────────────────────────────────────────────────

/// One push request as it arrived.
#[derive(Clone)]
struct Recorded {
    /// The token it carried.
    token: String,
    body: Vec<u8>,
}

/// A hub database served on a loopback port.
struct HubServer {
    _dir: tempfile::TempDir,
    config: ReinConfig,
    url: String,
    /// How many of the next answers are dropped after the hub applied
    /// their request.
    drop_answers: Arc<Mutex<usize>>,
    recorded: Arc<Mutex<Vec<Recorded>>>,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for HubServer {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl HubServer {
    /// Makes a hub database (`rein hub server enable`) and serves it under
    /// `policy`, with an owner token configured that no device has.
    fn start(policy: AuthPolicy) -> Self {
        Self::start_on(policy, true)
    }

    /// [`Self::start`], or the same server on a database that is no hub.
    fn start_on(policy: AuthPolicy, hub: bool) -> Self {
        use http_body_util::BodyExt;
        let dir = tempfile::TempDir::new().unwrap();
        // The port first: the server's host guard goes by the bind address.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let mut config = ReinConfig::default();
        config.database.path = dir.path().join("hub.db").to_string_lossy().into_owned();
        config.hooks.buffer_dir = dir.path().join("buffer").to_string_lossy().into_owned();
        config.embedding.provider = "none".to_string();
        config.embedding.dimensions = DIMS;
        config.query_expansion.provider = "none".to_string();
        config.sync.supermemory_enabled = false;
        config.sync.auto_memory_enabled = false;
        config.server.sse_bind = "127.0.0.1".to_string();
        config.server.sse_port = port;
        config.server.gui_enabled = false;
        {
            let store = config.open_store().unwrap();
            if hub {
                super::enable(&store, &config).unwrap();
            }
        }

        let drop_answers = Arc::new(Mutex::new(0usize));
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let (stop, mut stopped) = tokio::sync::oneshot::channel::<()>();
        let served = config.clone();
        let (dropping, recording) = (drop_answers.clone(), recorded.clone());
        let thread = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async move {
                let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                let cancel = tokio_util::sync::CancellationToken::new();
                let sessions = Arc::new(crate::mcp::session_store::PersistentSessionStore::open(
                    crate::mcp::session_store::mcp_session_store_path(&served),
                ));
                let service = build_mcp_http_service(
                    served.clone(),
                    cancel.clone(),
                    Arc::new(Default::default()),
                    sessions,
                );
                let serving = Arc::new(HttpServing {
                    service,
                    auth_token: Some(OWNER.to_string()),
                    config: served,
                    auth_policy: policy,
                });
                loop {
                    let (stream, peer) = tokio::select! {
                        accepted = listener.accept() => accepted.unwrap(),
                        _ = &mut stopped => break,
                    };
                    let (serving, dropping, recording) =
                        (serving.clone(), dropping.clone(), recording.clone());
                    tokio::spawn(async move {
                        let service = hyper::service::service_fn(
                            move |req: hyper::Request<hyper::body::Incoming>| {
                                let (serving, dropping, recording) =
                                    (serving.clone(), dropping.clone(), recording.clone());
                                async move {
                                    let (parts, body) = req.into_parts();
                                    let bytes = body
                                        .collect()
                                        .await
                                        .map_err(|error| std::io::Error::other(error.to_string()))?
                                        .to_bytes();
                                    let token = parts
                                        .headers
                                        .get(hyper::header::AUTHORIZATION)
                                        .and_then(|value| value.to_str().ok())
                                        .and_then(|value| value.strip_prefix("Bearer "))
                                        .unwrap_or_default()
                                        .to_string();
                                    recording.lock().unwrap().push(Recorded {
                                        token,
                                        body: bytes.to_vec(),
                                    });
                                    let req = hyper::Request::from_parts(
                                        parts,
                                        http_body_util::Full::new(bytes),
                                    );
                                    let response = match serve_request(&serving, peer, req).await {
                                        Ok(response) => response,
                                        Err(never) => match never {},
                                    };
                                    let drop_it = {
                                        let mut left = dropping.lock().unwrap();
                                        let drop_it = *left > 0;
                                        *left = left.saturating_sub(1);
                                        drop_it
                                    };
                                    if drop_it {
                                        // The hub has applied the request;
                                        // the device never hears of it.
                                        return Err(std::io::Error::other("answer dropped"));
                                    }
                                    Ok(response)
                                }
                            },
                        );
                        let _ = hyper_util::server::conn::auto::Builder::new(
                            hyper_util::rt::TokioExecutor::new(),
                        )
                        .serve_connection(hyper_util::rt::TokioIo::new(stream), service)
                        .await;
                    });
                }
                cancel.cancel();
            });
        });
        Self {
            _dir: dir,
            config,
            url: format!("http://127.0.0.1:{port}"),
            drop_answers,
            recorded,
            stop: Some(stop),
            thread: Some(thread),
        }
    }

    fn store(&self) -> SqliteStore {
        self.config.open_store().unwrap()
    }

    /// `rein hub device add`.
    fn add_device(&self, name: &str) -> devices::AddedDevice {
        devices::add(&self.store(), name).unwrap()
    }

    /// Waits until the scrub a forget's answer left for later has run:
    /// its record in `hub_state` is gone.
    fn wait_for_the_scrub(&self) {
        let give_up = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            let pending = self.rows(
                "SELECT COUNT(*) FROM hub_state WHERE key = 'scrub_pending'",
                &[],
            );
            if pending[0][0] == "0" {
                return;
            }
            assert!(
                std::time::Instant::now() < give_up,
                "the scrub never ran after the answer"
            );
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }

    fn drop_next_answers(&self, count: usize) {
        *self.drop_answers.lock().unwrap() = count;
    }

    fn recorded(&self) -> Vec<Recorded> {
        self.recorded.lock().unwrap().clone()
    }

    fn rows(&self, sql: &str, params: &[&dyn rusqlite::ToSql]) -> Vec<Vec<String>> {
        let store = self.store();
        let mut stmt = store.conn().prepare(sql).unwrap();
        let columns = stmt.column_count();
        let rows = stmt
            .query_map(params, |row| {
                (0..columns)
                    .map(|index| {
                        row.get_ref(index).map(|value| match value {
                            rusqlite::types::ValueRef::Null => "NULL".to_string(),
                            rusqlite::types::ValueRef::Integer(n) => n.to_string(),
                            rusqlite::types::ValueRef::Real(n) => n.to_string(),
                            rusqlite::types::ValueRef::Text(text) => {
                                String::from_utf8_lossy(text).into_owned()
                            }
                            rusqlite::types::ValueRef::Blob(blob) => format!("{blob:?}"),
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        rows
    }

    /// What the hub holds for a device: origin id → content.
    fn held(&self, device_id: &str) -> BTreeMap<String, String> {
        self.rows(
            "SELECT origin_id, content FROM hub_uploads WHERE device_id = ?1 AND state = 'held'",
            &[&device_id],
        )
        .into_iter()
        .map(|row| (row[0].clone(), row[1].clone()))
        .collect()
    }

    /// `(state, rev)` of one upload record, text columns checked to be
    /// empty unless it is held.
    fn upload(&self, device_id: &str, origin_id: &str) -> Option<(String, i64)> {
        let rows = self.rows(
            "SELECT state, rev, content IS NULL AND topic IS NULL AND summary IS NULL
                    AND keywords IS NULL AND group_key IS NULL,
                    (SELECT COUNT(*) FROM hub_upload_contributors c
                      WHERE c.device_id = u.device_id AND c.origin_id = u.origin_id)
               FROM hub_uploads u WHERE device_id = ?1 AND origin_id = ?2",
            &[&device_id, &origin_id],
        );
        let row = rows.first()?;
        if row[0] != "held" {
            assert_eq!(row[2], "1", "a removed upload keeps no text");
            assert_eq!(row[3], "0", "a removed upload keeps no contributor");
        }
        Some((row[0].clone(), row[1].parse().unwrap()))
    }

    fn state(&self, device_id: &str, origin_id: &str) -> Option<String> {
        self.upload(device_id, origin_id).map(|(state, _)| state)
    }

    /// The derived memory of a held upload: `(memory id, content)`.
    fn memory_of(&self, device_id: &str, origin_id: &str) -> Option<(String, String)> {
        self.rows(
            "SELECT m.id, m.content FROM hub_uploads u
               JOIN hub_groups g ON g.group_key = u.group_key
               JOIN memories m ON m.id = g.memory_id
              WHERE u.device_id = ?1 AND u.origin_id = ?2 AND u.state = 'held'",
            &[&device_id, &origin_id],
        )
        .into_iter()
        .next()
        .map(|row| (row[0].clone(), row[1].clone()))
    }

    /// The devices whose held uploads stand behind a memory.
    fn origins(&self, memory_id: &str) -> BTreeSet<String> {
        self.rows(
            "SELECT u.device_id FROM hub_uploads u
               JOIN hub_groups g ON g.group_key = u.group_key
              WHERE g.memory_id = ?1 AND u.state = 'held'",
            &[&memory_id],
        )
        .into_iter()
        .map(|row| row[0].clone())
        .collect()
    }

    /// The agents in a memory's provenance.
    fn agents(&self, memory_id: &str) -> Vec<String> {
        self.rows(
            "SELECT agent FROM memory_provenance WHERE memory_id = ?1 ORDER BY agent",
            &[&memory_id],
        )
        .into_iter()
        .map(|row| row[0].clone())
        .collect()
    }

    /// `(origin id, action)` of a device's audit rows, in order.
    fn audit(&self, device_id: &str) -> Vec<(String, String)> {
        self.rows(
            "SELECT COALESCE(origin_id, ''), action FROM hub_audit WHERE device_id = ?1
              ORDER BY seq",
            &[&device_id],
        )
        .into_iter()
        .map(|row| (row[0].clone(), row[1].clone()))
        .collect()
    }

    /// Everything a push can change, except when a device last pushed.
    fn dump(&self) -> Vec<String> {
        let mut all = Vec::new();
        for sql in [
            "SELECT 'upload', * FROM hub_uploads ORDER BY device_id, origin_id",
            "SELECT 'contributor', * FROM hub_upload_contributors ORDER BY 2, 3, 4, 5, 6",
            "SELECT 'group', * FROM hub_groups ORDER BY group_key",
            "SELECT 'audit', * FROM hub_audit ORDER BY seq",
            "SELECT 'memory', id, layer, topic, summary, content, keywords, importance, source,
                    status, created_at, updated_at FROM memories ORDER BY id",
            "SELECT 'evidence', canonical_id, summary, content FROM memory_evidence ORDER BY 2, 4",
            "SELECT 'provenance', * FROM memory_provenance ORDER BY 2, 3, 4, 5",
            "SELECT 'device', device_id, name, token_hash, revoked_at FROM hub_devices ORDER BY 2",
        ] {
            all.extend(self.rows(sql, &[]).into_iter().map(|row| row.join("|")));
        }
        all
    }

    /// Every memory is exactly what the upload records derive to, and no
    /// two memories have the same text.
    fn assert_verified(&self) {
        let report = ingest::verify(&self.store()).unwrap();
        assert!(report.is_clean(), "{report:?}");
        let counts = self.rows(
            "SELECT COUNT(*), COUNT(DISTINCT content) FROM memories",
            &[],
        );
        assert_eq!(counts[0][0], counts[0][1], "one memory per text");
        let groups = self.rows("SELECT COUNT(*) FROM hub_groups", &[]);
        assert_eq!(groups[0][0], counts[0][0], "one memory per group");
    }

    /// Sends recorded bytes again, with the token they came with.
    fn replay(&self, recorded: &Recorded) -> Result<PushResponse, PushError> {
        let client = HubClient::with_transport(&self.url, &recorded.token, false, transport())
            .expect("a client for the loopback hub");
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(client.push_body(recorded.body.clone()))
    }
}

/// The test client's settings, with the time a real push allows a request:
/// a hub in an unoptimized build under a parallel test run is slow.
fn transport() -> Transport {
    Transport {
        timeout: std::time::Duration::from_secs(30),
        ..Transport::for_test()
    }
}

// ── a device ───────────────────────────────────────────────────────────

/// A device database with hub sync enabled for the hub (`rein hub enable`).
struct Device {
    dir: tempfile::TempDir,
    store: SqliteStore,
    config: ReinConfig,
    url: String,
    token: String,
    /// The agent its memories are recorded under.
    agent: &'static str,
}

impl Device {
    fn new(url: &str, token: &str, agent: &'static str) -> Self {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("memories.db");
        let store = SqliteStore::new(&path, "test-model", DIMS).unwrap();
        let mut config = ReinConfig::default();
        config.database.path = path.to_string_lossy().into_owned();
        let device = Self {
            dir,
            store,
            config,
            url: url.to_string(),
            token: token.to_string(),
            agent,
        };
        let outcome = device.enable(false, false);
        assert!(!outcome.token_missing);
        device
    }

    fn token_source(&self) -> TokenSource {
        TokenSource::Fixed(Some(self.token.clone()))
    }

    /// `rein hub enable --hub <url> [--moved | --reset]`.
    fn enable(&self, moved: bool, reset: bool) -> admin::EnableOutcome {
        admin::enable_with(
            &self.store,
            &self.config,
            &EnableOptions {
                hub_url: self.url.clone(),
                allow_http: false,
                push_after_gc: false,
                moved,
                reset,
            },
            &self.token_source(),
        )
        .unwrap()
    }

    /// `rein hub push`.
    fn push(&self) -> PushReport {
        push_from(&self.store, &self.config, self.token_source())
    }

    /// Pushes until nothing is pending. A push that leaves something
    /// pending is not a failure (a `stale` item goes out again with the
    /// next one); not getting there is.
    fn settle(&self) -> Vec<PushReport> {
        let mut reports = Vec::new();
        for _ in 0..8 {
            let report = self.push();
            let done = report.result == "ok" && report.remaining == 0;
            reports.push(report);
            if done {
                return reports;
            }
        }
        panic!("the device did not settle: {reports:#?}");
    }

    fn who(&self) -> Provenance {
        Provenance {
            agent: Some(self.agent.to_string()),
            project: Some("app".to_string()),
            origin: ProvenanceOrigin::Local,
        }
    }

    fn remember(&self, text: &str, layer: MemoryLayer) -> String {
        let id = self.store.store(memory("notes", text, layer)).unwrap();
        self.store.record_provenance(&id, &self.who()).unwrap();
        id
    }

    fn ltm(&self, text: &str) -> String {
        self.remember(text, MemoryLayer::LTM)
    }

    fn stm(&self, text: &str) -> String {
        self.remember(text, MemoryLayer::STM)
    }

    fn edit(&self, id: &str, text: &str) {
        let mut memory = self.store.get(id).unwrap();
        memory.content = text.to_string();
        self.store.update(&memory).unwrap();
    }

    fn deprecate(&self, id: &str) {
        let mut memory = self.store.get(id).unwrap();
        memory.status = MemoryStatus::Deprecated;
        self.store.update(&memory).unwrap();
        let status: String = self
            .store
            .conn()
            .query_row(
                "SELECT status FROM memories WHERE id = ?1",
                rusqlite::params![id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(status, "deprecated");
    }

    fn supersede(&self, old: &str, new: &str) {
        self.store.mark_superseded(old, new).unwrap();
    }

    fn delete(&self, id: &str) {
        self.store.delete(id).unwrap();
    }

    fn forget(&self, id: &str) {
        self.store.delete_forgetting(id).unwrap();
    }

    /// The device's record of the hub for one id (`hub_sent.content_hash`).
    fn sent(&self, id: &str) -> Option<String> {
        use rusqlite::OptionalExtension;
        self.store
            .conn()
            .query_row(
                "SELECT content_hash FROM hub_sent WHERE memory_id = ?1",
                rusqlite::params![id],
                |row| row.get(0),
            )
            .optional()
            .unwrap()
    }

    /// The hub holds it: the record is the hash of an acknowledged upload.
    fn holds(&self, id: &str) -> bool {
        self.sent(id)
            .is_some_and(|hash| !hash.is_empty() && hash != outbox::MAYBE_HASH)
    }

    /// The hub may hold it: sent, no answer recorded.
    fn may_hold(&self, id: &str) -> bool {
        self.sent(id).as_deref() == Some(outbox::MAYBE_HASH)
    }

    /// The hub does not hold it: no record, or the record of a removal.
    fn holds_not(&self, id: &str) -> bool {
        matches!(self.sent(id).as_deref(), None | Some(""))
    }

    fn pending(&self) -> BTreeSet<String> {
        outbox::pending(&self.store, 100_000)
            .unwrap()
            .into_iter()
            .map(|entry| entry.memory_id)
            .collect()
    }

    fn rev_counter(&self) -> u64 {
        state::get(self.store.conn(), state::KEY_REV)
            .unwrap()
            .unwrap()
            .parse()
            .unwrap()
    }

    /// Makes the next push begin with the daily reconciliation.
    fn reconcile_is_due(&self) {
        let long_ago = (chrono::Utc::now()
            - chrono::Duration::seconds(state::RECONCILE_INTERVAL_SECS + 60))
        .to_rfc3339();
        state::set(self.store.conn(), state::KEY_LAST_RECONCILE_AT, &long_ago).unwrap();
    }

    /// A copy of this device's database, as a restored backup would be:
    /// the same memories, the same record of the hub, the same `rev`
    /// counter. Enabled for the same hub under the copy's own path.
    fn copy(&self, name: &str) -> (SqliteStore, ReinConfig) {
        let path = self.dir.path().join(name);
        self.store
            .conn()
            .execute("VACUUM INTO ?1", rusqlite::params![path.to_string_lossy()])
            .unwrap();
        let store = SqliteStore::new(&path, "test-model", DIMS).unwrap();
        let mut config = ReinConfig::default();
        config.database.path = path.to_string_lossy().into_owned();
        (store, config)
    }

    /// The ids this device's own rules say belong at the hub: every memory
    /// for which the device's resolution (`outbox::resolve`, the function a
    /// push decides with) answers "upload" when the hub is taken to hold
    /// none of its texts. Worked out on a copy, where every record of the
    /// hub is turned into the record of a removal: that keeps what the
    /// record contributes to eligibility and makes every text differ.
    fn eligible(&self) -> BTreeMap<String, String> {
        let (copy, _) = self.copy(&format!("eligible-{}.db", ulid::Ulid::new()));
        copy.conn()
            .execute("UPDATE hub_sent SET content_hash = ''", [])
            .unwrap();
        let lists: BTreeMap<String, Vec<String>> = outbox::pending(&copy, 100_000)
            .unwrap()
            .into_iter()
            .map(|entry| (entry.memory_id, entry.supersedes))
            .collect();
        let ids: Vec<String> = copy
            .conn()
            .prepare("SELECT id FROM memories ORDER BY id")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        let mut eligible = BTreeMap::new();
        for id in ids {
            let entry = outbox::Pending {
                memory_id: id.clone(),
                seq: 1,
                forgotten: false,
                supersedes: lists.get(&id).cloned().unwrap_or_default(),
                supersedes_unreadable: false,
            };
            if let outbox::Resolution::Upsert { .. } =
                outbox::resolve(&copy, &entry, false).unwrap()
            {
                let content = copy.get(&id).unwrap().content;
                eligible.insert(id, content.trim().to_string());
            }
        }
        eligible
    }
}

fn push_from(store: &SqliteStore, config: &ReinConfig, token: TokenSource) -> PushReport {
    run_push_with(
        store,
        config,
        PushOptions::default(),
        Settings {
            transport: transport(),
            token,
            ..Settings::default()
        },
    )
    .unwrap()
}

/// What the report counts, in the order `(upserted, unchanged, withdrawn,
/// forgotten, stale, rejected + unanswered + errors, remaining)`.
fn counts(report: &PushReport) -> (usize, usize, usize, usize, usize, usize, usize) {
    (
        report.upserted,
        report.unchanged,
        report.withdrawn,
        report.forgotten,
        report.stale,
        report.rejected + report.unanswered + report.errors,
        report.remaining,
    )
}

// ── the world of the scenarios ─────────────────────────────────────────

/// A hub and two devices of it.
struct World {
    hub: HubServer,
    a: Device,
    b: Device,
    /// The hub's ids for the two devices.
    a_id: String,
    b_id: String,
}

fn world(policy: AuthPolicy) -> World {
    let hub = HubServer::start(policy);
    let a = hub.add_device("device-a");
    let b = hub.add_device("device-b");
    World {
        a: Device::new(&hub.url, &a.token, "agent-a"),
        b: Device::new(&hub.url, &b.token, "agent-b"),
        a_id: a.device_id,
        b_id: b.device_id,
        hub,
    }
}

/// The hub holds for the device exactly what the device's own rules say,
/// with the device's text.
fn assert_hub_matches(world: &World, device: &Device, device_id: &str) {
    assert_eq!(world.hub.held(device_id), device.eligible());
}

const SHARED: &str = "s1: both devices know that the deploy needs the VPN";
const EDITED: &str = "s2: device a now knows that the deploy needs the new VPN";

/// What scenario 1 made, for the scenarios that build on it.
struct FirstUpload {
    a_shared: String,
    b_shared: String,
}

/// 1. The first upload of several long-term memories from each device;
/// the text both have becomes one hub memory with both as origins.
fn first_upload(w: &World) -> FirstUpload {
    let a_only = w.a.ltm("s1: only device a knows this");
    let a_shared = w.a.ltm(SHARED);
    let a_third = w.a.ltm("s1: a third long-term memory on a");
    let a_short = w.a.stm("s1: a short-term note on a");
    let b_shared = w.b.ltm(SHARED);
    let b_only = w.b.ltm("s1: only device b knows this");

    let report = w.a.push();
    assert_eq!(report.result, "ok");
    assert_eq!(counts(&report), (3, 0, 0, 0, 0, 0, 0));
    let report = w.b.push();
    assert_eq!(report.result, "ok");
    assert_eq!(counts(&report), (2, 0, 0, 0, 0, 0, 0));

    // The devices.
    for id in [&a_only, &a_shared, &a_third] {
        assert!(w.a.holds(id));
    }
    assert_eq!(w.a.sent(&a_short), None, "a short-term memory stays home");
    assert!(w.b.holds(&b_shared) && w.b.holds(&b_only));
    assert!(w.a.pending().is_empty() && w.b.pending().is_empty());

    // The hub.
    let held_a = w.hub.held(&w.a_id);
    for id in [&a_only, &a_shared, &a_third] {
        assert!(held_a.contains_key(id.as_str()));
    }
    assert!(!held_a.contains_key(&a_short));
    assert_eq!(held_a[&a_shared], SHARED);
    assert!(w.hub.held(&w.b_id).contains_key(&b_only));
    let (memory, content) = w.hub.memory_of(&w.a_id, &a_shared).unwrap();
    assert_eq!(w.hub.memory_of(&w.b_id, &b_shared).unwrap().0, memory);
    assert_eq!(content, SHARED);
    assert_eq!(
        w.hub.origins(&memory),
        BTreeSet::from([w.a_id.clone(), w.b_id.clone()])
    );
    assert_eq!(w.hub.agents(&memory), ["agent-a", "agent-b"]);
    let (own, _) = w.hub.memory_of(&w.a_id, &a_only).unwrap();
    assert_eq!(w.hub.origins(&own), BTreeSet::from([w.a_id.clone()]));
    assert_eq!(w.hub.agents(&own), ["agent-a"]);
    w.hub.assert_verified();
    assert_hub_matches(w, &w.a, &w.a_id);
    assert_hub_matches(w, &w.b, &w.b_id);
    FirstUpload { a_shared, b_shared }
}

/// 2. One device edits the text both had: its upload moves to a new
/// memory, and the other device's copy keeps the old memory alive.
fn edit_on_one_device(w: &World, first: &FirstUpload) {
    let (old_memory, _) = w.hub.memory_of(&w.b_id, &first.b_shared).unwrap();
    let hash_before = w.a.sent(&first.a_shared);
    w.a.edit(&first.a_shared, EDITED);
    let report = w.a.push();
    assert_eq!(report.result, "ok");
    assert_eq!(counts(&report), (1, 0, 0, 0, 0, 0, 0));

    assert!(w.a.holds(&first.a_shared));
    assert_ne!(w.a.sent(&first.a_shared), hash_before);
    assert!(w.a.pending().is_empty());

    let (new_memory, content) = w.hub.memory_of(&w.a_id, &first.a_shared).unwrap();
    assert_ne!(new_memory, old_memory);
    assert_eq!(content, EDITED);
    assert_eq!(w.hub.origins(&new_memory), BTreeSet::from([w.a_id.clone()]));
    assert_eq!(
        w.hub.memory_of(&w.b_id, &first.b_shared).unwrap(),
        (old_memory.clone(), SHARED.to_string()),
        "b's copy keeps the old memory, under its id"
    );
    assert_eq!(w.hub.origins(&old_memory), BTreeSet::from([w.b_id.clone()]));
    assert_eq!(w.hub.agents(&old_memory), ["agent-b"]);
    w.hub.assert_verified();
    assert_hub_matches(w, &w.a, &w.a_id);
    assert_hub_matches(w, &w.b, &w.b_id);
}

/// 3. A chain of replacements on one device, one push per step and then a
/// whole chain in one push: the hub ends with the live end only, also when
/// that is a short-term memory.
fn supersede_chain(w: &World) {
    // Step by step.
    let x1 = w.a.ltm("s3: the first of a chain");
    assert_eq!(counts(&w.a.push()), (1, 0, 0, 0, 0, 0, 0));
    let x2 = w.a.stm("s3: the second, short-term");
    w.a.supersede(&x1, &x2);
    let report = w.a.push();
    assert_eq!(report.result, "ok");
    assert_eq!(counts(&report), (1, 0, 0, 0, 0, 0, 0), "{report:?}");
    assert_eq!(w.hub.state(&w.a_id, &x1).as_deref(), Some("withdrawn"));
    assert_eq!(w.hub.state(&w.a_id, &x2).as_deref(), Some("held"));
    assert_eq!(
        w.a.sent(&x1).as_deref(),
        Some(""),
        "the record of a removal"
    );
    assert!(w.a.holds(&x2));
    let x3 = w.a.stm("s3: the third, short-term too");
    w.a.supersede(&x2, &x3);
    let report = w.a.push();
    assert_eq!(report.result, "ok");
    assert_eq!(counts(&report), (1, 0, 0, 0, 0, 0, 0), "{report:?}");
    assert_eq!(w.hub.state(&w.a_id, &x1).as_deref(), Some("withdrawn"));
    assert_eq!(w.hub.state(&w.a_id, &x2).as_deref(), Some("withdrawn"));
    assert_eq!(w.hub.state(&w.a_id, &x3).as_deref(), Some("held"));
    assert!(w.a.holds_not(&x1) && w.a.holds_not(&x2) && w.a.holds(&x3));

    // The whole chain between two pushes.
    let y1 = w.a.ltm("s3: the first of a chain pushed at once");
    assert_eq!(counts(&w.a.push()), (1, 0, 0, 0, 0, 0, 0));
    let y2 = w.a.stm("s3: its short-term successor, never uploaded");
    w.a.supersede(&y1, &y2);
    let y3 = w.a.ltm("s3: the long-term end of that chain");
    w.a.supersede(&y2, &y3);
    let report = w.a.push();
    assert_eq!(report.result, "ok");
    assert_eq!(report.remaining, 0, "{report:?}");
    assert_eq!(w.hub.state(&w.a_id, &y1).as_deref(), Some("withdrawn"));
    assert_ne!(w.hub.state(&w.a_id, &y2).as_deref(), Some("held"));
    assert_eq!(w.hub.state(&w.a_id, &y3).as_deref(), Some("held"));
    assert!(w.a.holds_not(&y1) && w.a.holds_not(&y2) && w.a.holds(&y3));
    assert!(w.a.pending().is_empty());

    // Only what the device's rules say.
    let chain = [&x1, &x2, &x3, &y1, &y2, &y3];
    let held = w.hub.held(&w.a_id);
    let eligible = w.a.eligible();
    for id in chain {
        let expected = id == &x3 || id == &y3;
        assert_eq!(held.contains_key(id.as_str()), expected);
        assert_eq!(eligible.contains_key(id.as_str()), expected);
    }
    assert!(w.hub.memory_of(&w.a_id, &x3).is_some());
    w.hub.assert_verified();
    assert_hub_matches(w, &w.a, &w.a_id);
}

/// 4. A memory that stops being live and one that is deleted are
/// withdrawn; a forgotten one is forgotten, and only that is audited.
fn withdraw_and_forget(w: &World) {
    let deprecated = w.a.ltm("s4: a memory that is deprecated");
    let deleted = w.a.ltm("s4: a memory that is deleted");
    let forgotten = w.a.ltm("s4: a memory that is forgotten");
    assert_eq!(counts(&w.a.push()), (3, 0, 0, 0, 0, 0, 0));
    for id in [&deprecated, &deleted, &forgotten] {
        assert!(w.hub.memory_of(&w.a_id, id).is_some());
    }
    let audit_before = w.hub.audit(&w.a_id);

    w.a.deprecate(&deprecated);
    w.a.delete(&deleted);
    w.a.forget(&forgotten);
    let report = w.a.push();
    assert_eq!(report.result, "ok");
    assert_eq!(counts(&report), (0, 0, 2, 1, 0, 0, 0), "{report:?}");

    for id in [&deprecated, &deleted, &forgotten] {
        assert!(w.a.holds_not(id));
        assert!(w.hub.memory_of(&w.a_id, id).is_none());
    }
    assert!(w.a.pending().is_empty());
    // `upload` checks that a removed row keeps no text and no contributor.
    assert_eq!(
        w.hub.state(&w.a_id, &deprecated).as_deref(),
        Some("withdrawn")
    );
    assert_eq!(w.hub.state(&w.a_id, &deleted).as_deref(), Some("withdrawn"));
    assert_eq!(
        w.hub.state(&w.a_id, &forgotten).as_deref(),
        Some("forgotten")
    );
    let texts = w.hub.rows(
        "SELECT COUNT(*) FROM memories WHERE content LIKE 's4:%'",
        &[],
    );
    assert_eq!(texts[0][0], "0");
    let mut audit = w.hub.audit(&w.a_id);
    assert_eq!(audit.len(), audit_before.len() + 1, "one audit row more");
    assert_eq!(audit.pop().unwrap(), (forgotten.clone(), "forget".into()));
    w.hub.assert_verified();
    assert_hub_matches(w, &w.a, &w.a_id);

    // A withdrawn memory that is live again goes back, under its id.
    let mut memory = w.a.store.get(&deprecated).unwrap();
    memory.status = MemoryStatus::Active;
    w.a.store.update(&memory).unwrap();
    let report = w.a.push();
    assert_eq!(report.result, "ok");
    assert_eq!(counts(&report), (1, 0, 0, 0, 0, 0, 0), "{report:?}");
    assert!(w.a.holds(&deprecated));
    assert_eq!(w.hub.state(&w.a_id, &deprecated).as_deref(), Some("held"));
    assert!(w.hub.memory_of(&w.a_id, &deprecated).is_some());

    // Forgetting a memory the hub holds only the removal record of still
    // tells the hub: the record becomes `forgotten`, and is audited.
    w.a.deprecate(&deprecated);
    assert_eq!(counts(&w.a.push()), (0, 0, 1, 0, 0, 0, 0));
    assert_eq!(
        w.hub.state(&w.a_id, &deprecated).as_deref(),
        Some("withdrawn")
    );
    w.a.forget(&deprecated);
    let report = w.a.push();
    assert_eq!(report.result, "ok");
    assert_eq!(counts(&report), (0, 0, 0, 1, 0, 0, 0), "{report:?}");
    assert_eq!(
        w.hub.state(&w.a_id, &deprecated).as_deref(),
        Some("forgotten")
    );
    assert_eq!(
        w.hub.audit(&w.a_id).pop().unwrap(),
        (deprecated.clone(), "forget".into())
    );

    // Forgetting what the hub never heard of sends nothing.
    let never_sent = w.a.stm("s4: a short-term note the hub never saw");
    w.a.forget(&never_sent);
    let requests = w.hub.recorded().len();
    let report = w.a.push();
    assert_eq!(report.result, "ok");
    assert_eq!(counts(&report), (0, 0, 0, 0, 0, 0, 0), "{report:?}");
    assert_eq!(w.hub.recorded().len(), requests, "no request left");
    assert_eq!(w.hub.upload(&w.a_id, &never_sent), None);
    w.hub.assert_verified();
    assert_hub_matches(w, &w.a, &w.a_id);
}

/// 5. The hub applies a request and its answer is lost. The device sends
/// the items again with a higher `rev` and they settle; the hub has
/// nothing twice.
fn lost_answer(w: &World) {
    let edited = w.a.ltm("s5: a memory that is edited");
    let deleted = w.a.ltm("s5: a memory that is deleted");
    let forgotten = w.a.ltm("s5: a memory that is forgotten");
    assert_eq!(counts(&w.a.push()), (3, 0, 0, 0, 0, 0, 0));

    let new = w.a.ltm("s5: a memory stored while the answer is lost");
    w.a.edit(&edited, "s5: the edited text of that memory");
    w.a.delete(&deleted);
    w.a.forget(&forgotten);
    let forgets_before = w.hub.audit(&w.a_id).len();
    w.hub.drop_next_answers(1);
    let report = w.a.push();
    assert_eq!(report.result, "unreachable", "{report:?}");
    assert_eq!(counts(&report), (0, 0, 0, 0, 0, 0, 4), "nothing settled");
    assert_eq!(*w.hub.drop_answers.lock().unwrap(), 0);

    // The device knows only that the hub may hold them.
    assert!(w.a.may_hold(&new));
    assert_eq!(
        w.a.pending(),
        BTreeSet::from([
            new.clone(),
            edited.clone(),
            deleted.clone(),
            forgotten.clone()
        ])
    );
    // The hub applied all four.
    assert_eq!(
        w.hub.state(&w.a_id, &forgotten).as_deref(),
        Some("forgotten")
    );
    assert_eq!(w.hub.audit(&w.a_id).len(), forgets_before + 1);
    let (new_memory, _) = w.hub.memory_of(&w.a_id, &new).unwrap();
    let (edited_memory, content) = w.hub.memory_of(&w.a_id, &edited).unwrap();
    assert_eq!(content, "s5: the edited text of that memory");
    assert_eq!(w.hub.state(&w.a_id, &deleted).as_deref(), Some("withdrawn"));
    let revs = |ids: [&String; 3]| ids.map(|id| w.hub.upload(&w.a_id, id).unwrap().1);
    let revs_before = revs([&new, &edited, &deleted]);
    let memories_before = w
        .hub
        .rows("SELECT id, content FROM memories ORDER BY id", &[]);

    let report = w.a.push();
    assert_eq!(report.result, "ok", "{report:?}");
    // Both uploads are what the hub already holds; the withdrawal is
    // applied again, at its new `rev`.
    assert_eq!(counts(&report), (0, 2, 1, 1, 0, 0, 0), "{report:?}");
    assert!(w.a.holds(&new) && w.a.holds(&edited) && w.a.holds_not(&deleted));
    assert!(w.a.holds_not(&forgotten));
    assert_eq!(
        w.hub.state(&w.a_id, &forgotten).as_deref(),
        Some("forgotten")
    );
    // The forget that was sent again is a second item the hub applied, at
    // a higher `rev`: the audit has a row for each.
    let audit = w.hub.audit(&w.a_id);
    assert_eq!(audit.len(), forgets_before + 2);
    assert!(audit[forgets_before..]
        .iter()
        .all(|row| row == &(forgotten.clone(), "forget".to_string())));
    assert!(w.a.pending().is_empty());

    let revs_after = revs([&new, &edited, &deleted]);
    for (before, after) in revs_before.iter().zip(revs_after) {
        assert!(after > *before, "sent again with a higher rev");
    }
    assert_eq!(
        w.hub
            .rows("SELECT id, content FROM memories ORDER BY id", &[]),
        memories_before,
        "no memory was added, removed or replaced"
    );
    assert_eq!(w.hub.memory_of(&w.a_id, &new).unwrap().0, new_memory);
    assert_eq!(w.hub.memory_of(&w.a_id, &edited).unwrap().0, edited_memory);
    w.hub.assert_verified();
    assert_hub_matches(w, &w.a, &w.a_id);
}

/// 6. Every request the hub received so far, sent again byte for byte:
/// each item is `stale` and the hub does not change.
fn replayed_requests(w: &World) {
    let recorded = w.hub.recorded();
    assert!(recorded.len() >= 2);
    let before = w.hub.dump();
    let mut items = 0;
    for request in &recorded {
        let sent: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
        let sent = sent["items"].as_array().unwrap();
        let answer = w.hub.replay(request).expect("an answer of the protocol");
        assert_eq!(answer.results.len(), sent.len());
        for (result, item) in answer.results.iter().zip(sent) {
            assert_eq!(result.origin_id, item["origin_id"].as_str().unwrap());
            assert_eq!(result.status, PushStatus::Stale, "{item}");
            assert!(result.rev >= item["rev"].as_u64(), "the rev the hub has");
            assert!(result.not_removed.is_empty());
        }
        items += sent.len();
    }
    assert!(items >= 2);
    assert_eq!(w.hub.dump(), before, "a replay changes nothing");
    w.hub.assert_verified();
}

/// 7. The hub has a higher `rev` for a replaced id than the device's
/// counter: a copy of the device's database (a restored backup whose
/// counter was ahead) edited and pushed the memory. The successor's upload
/// is stored and the id is named in `not_removed`; the device sends the
/// id's own withdraw in the same push, hears `stale`, raises its counter,
/// and the next push removes it.
fn not_removed_by_a_rev_lead(w: &World) {
    let old = w.a.ltm("s7: the memory that will be replaced");
    assert_eq!(counts(&w.a.push()), (1, 0, 0, 0, 0, 0, 0));

    // The copy: same device (same token), a counter an hour ahead.
    let (copy, copy_config) = w.a.copy("restored.db");
    admin::enable_with(
        &copy,
        &copy_config,
        &EnableOptions {
            hub_url: w.a.url.clone(),
            allow_http: false,
            push_after_gc: false,
            moved: false,
            reset: false,
        },
        &w.a.token_source(),
    )
    .unwrap();
    let ahead = state::now_ms() + 3_600_000;
    state::raise_rev(copy.conn(), ahead).unwrap();
    let mut edited = copy.get(&old).unwrap();
    edited.content = "s7: the text the restored copy gave it".into();
    copy.update(&edited).unwrap();
    let report = push_from(&copy, &copy_config, w.a.token_source());
    assert_eq!(report.result, "ok", "{report:?}");
    assert_eq!(report.upserted, 1);
    drop(copy);
    let (_, hub_rev) = w.hub.upload(&w.a_id, &old).unwrap();
    let hub_rev = u64::try_from(hub_rev).unwrap();
    assert!(hub_rev > w.a.rev_counter(), "the hub's rev leads");

    // The device replaces the memory.
    let new = w.a.ltm("s7: its successor");
    w.a.supersede(&old, &new);
    let report = w.a.push();
    // Stored, the old id not removed; its own withdraw is stale.
    assert_eq!(counts(&report), (1, 0, 0, 0, 1, 0, 1), "{report:?}");
    assert_eq!(report.result, "ok");
    assert!(w.a.holds(&new));
    assert!(w.a.may_hold(&old), "the hub may still hold it");
    assert_eq!(w.a.pending(), BTreeSet::from([old.clone()]));
    assert!(w.a.rev_counter() >= hub_rev, "the stale answer raised it");
    assert_eq!(w.hub.state(&w.a_id, &new).as_deref(), Some("held"));
    assert_eq!(
        w.hub.upload(&w.a_id, &old),
        Some(("held".to_string(), i64::try_from(hub_rev).unwrap())),
        "the hub kept it, at its rev"
    );

    let report = w.a.push();
    assert_eq!(report.result, "ok", "{report:?}");
    assert_eq!(counts(&report), (0, 0, 1, 0, 0, 0, 0), "{report:?}");
    assert_eq!(w.a.sent(&old).as_deref(), Some(""));
    assert!(w.a.holds(&new) && w.a.pending().is_empty());
    assert_eq!(w.hub.state(&w.a_id, &old).as_deref(), Some("withdrawn"));
    assert!(w.hub.upload(&w.a_id, &old).unwrap().1 > i64::try_from(hub_rev).unwrap());
    w.hub.assert_verified();
    assert_hub_matches(w, &w.a, &w.a_id);
}

/// 8. A revoked device is refused and nothing of its push is applied. It
/// is added again under a new name, which makes it a new device with a new
/// token: with `--reset` it uploads everything under the new identity.
/// What the old identity uploaded stays at the hub.
///
/// Returns the old device id and what the hub holds for it.
fn revoked_and_added_again(w: &mut World) -> (String, BTreeMap<String, String>) {
    devices::revoke(&w.hub.store(), "device-a").unwrap();
    let written = w.a.ltm("s8: written while the device was revoked");
    let before = w.hub.dump();
    let report = w.a.push();
    assert_eq!(report.result, "unauthorized", "{report:?}");
    assert_eq!(report.upserted + report.unchanged, 0);
    assert_eq!(w.hub.dump(), before, "nothing of it was applied");
    assert!(w.a.pending().contains(&written));
    assert!(!w.a.holds(&written));

    let old_id = w.a_id.clone();
    let old_held = w.hub.held(&old_id);
    let added = w.hub.add_device("device-a-again");
    assert_ne!(added.device_id, old_id);
    w.a.token = added.token.clone();
    w.a_id = added.device_id.clone();

    // The new token alone: the device believes the hub holds what the old
    // identity uploaded, and sends only what is pending.
    w.a.enable(false, false);
    let reports = w.a.settle();
    assert_eq!(reports.last().unwrap().result, "ok");
    assert_eq!(
        w.hub.held(&w.a_id).keys().collect::<Vec<_>>(),
        [&written],
        "without --reset the new identity holds only what was pending"
    );

    // `--reset`: everything again, under the new identity.
    let outcome = w.a.enable(false, true);
    assert!(outcome.reset.is_some());
    let reports = w.a.settle();
    assert_eq!(reports.last().unwrap().result, "ok", "{reports:#?}");
    assert!(w.a.pending().is_empty());
    assert_hub_matches(w, &w.a, &w.a_id);
    // The old identity's uploads are still there, and still stand behind
    // their memories: removing them is `rein hub device purge`.
    assert_eq!(w.hub.held(&old_id), old_held);
    assert!(!old_held.is_empty());
    for (origin_id, content) in &old_held {
        let (memory, text) = w.hub.memory_of(&old_id, origin_id).unwrap();
        assert_eq!(&text, content);
        assert!(w.hub.origins(&memory).contains(&old_id));
    }
    w.hub.assert_verified();
    (old_id, old_held)
}

/// 9. A daily reconciliation on each device, then pushes until nothing is
/// pending: the hub holds for each device exactly its eligible set.
fn reconciled(w: &World) {
    for (device, device_id) in [(&w.a, &w.a_id), (&w.b, &w.b_id)] {
        device.reconcile_is_due();
        let due = state::get(device.store.conn(), state::KEY_LAST_RECONCILE_AT).unwrap();
        let reports = device.settle();
        assert_ne!(
            state::get(device.store.conn(), state::KEY_LAST_RECONCILE_AT).unwrap(),
            due,
            "the reconciliation ran"
        );
        assert_eq!(reports.last().unwrap().result, "ok", "{reports:#?}");
        assert!(device.pending().is_empty());
        assert!(!device.eligible().is_empty());
        assert_hub_matches(w, device, device_id);
        // And the device's record says the same.
        for id in device.eligible().keys() {
            assert!(device.holds(id));
        }
    }
    w.hub.assert_verified();
}

/// Beyond the ten: memories too large for one request, and one the hub
/// cannot take at all. A push splits what does not fit into several
/// requests; an item over the hub's limit is `rejected`, stays pending and
/// holds nothing else up.
fn large_memories(w: &World) {
    let big = |seed: char| seed.to_string().repeat(200 * 1024);
    let ids = [
        w.a.ltm(&big('p')),
        w.a.ltm(&big('q')),
        w.a.ltm(&big('r')),
        w.a.ltm(&big('s')),
    ];
    let requests = w.hub.recorded().len();
    let report = w.a.push();
    assert_eq!(report.result, "ok", "{report:?}");
    assert_eq!(counts(&report), (4, 0, 0, 0, 0, 0, 0), "{report:?}");
    let sent = &w.hub.recorded()[requests..];
    assert!(sent.len() >= 2, "more than one request: {}", sent.len());
    for request in sent {
        assert!(request.body.len() <= crate::hub::push::MAX_REQUEST_BYTES);
    }
    for id in &ids {
        assert!(w.a.holds(id));
        assert_eq!(w.hub.held(&w.a_id)[id].len(), 200 * 1024);
    }

    // Over the hub's content limit, and over its body limit.
    let too_large = w.a.ltm(&"t".repeat(ingest::MAX_CONTENT_BYTES + 1));
    let over_the_body_cap = w.a.ltm(&"u".repeat(1024 * 1024 + 4096));
    let small = w.a.ltm("s11: a small memory behind the large ones");
    let report = w.a.push();
    assert_eq!(report.result, "ok", "{report:?}");
    assert_eq!(
        (report.upserted, report.rejected, report.remaining),
        (1, 2, 2),
        "{report:?}"
    );
    assert!(w.a.holds(&small));
    assert_eq!(w.hub.upload(&w.a_id, &too_large), None);
    assert_eq!(w.hub.upload(&w.a_id, &over_the_body_cap), None);
    assert_eq!(
        w.a.pending(),
        BTreeSet::from([too_large.clone(), over_the_body_cap.clone()])
    );
    // They are sent again by every push, and refused again.
    let report = w.a.push();
    assert_eq!(report.result, "not_accepted", "{report:?}");
    assert_eq!((report.rejected, report.remaining), (2, 2));
    w.hub.assert_verified();
    // Once they fit they go up.
    w.a.edit(&too_large, "s11: cut down to size");
    w.a.delete(&over_the_body_cap);
    let report = w.a.push();
    assert_eq!(report.result, "ok", "{report:?}");
    assert_eq!(report.remaining, 0, "{report:?}");
    assert_hub_matches(w, &w.a, &w.a_id);
}

// ── the scenarios, each on a world of its own ──────────────────────────

#[test]
fn s01_first_upload_and_one_memory_for_a_text_two_devices_have() {
    first_upload(&world(AuthPolicy::BearerRequired));
}

/// The same under the other auth policy a hub is served under (the HTTP
/// server does not start on a hub under `loopback_only` or `public`,
/// `hub::server::start_refusal`): a device's token opens the push whatever
/// the policy is.
#[test]
fn s01_first_upload_under_oauth() {
    first_upload(&world(AuthPolicy::OAuth));
}

#[test]
fn s02_an_edit_regroups_and_the_other_copy_keeps_the_old_memory() {
    let w = world(AuthPolicy::BearerRequired);
    let first = first_upload(&w);
    edit_on_one_device(&w, &first);
}

#[test]
fn s03_a_supersede_chain_leaves_its_live_end_at_the_hub() {
    supersede_chain(&world(AuthPolicy::BearerRequired));
}

#[test]
fn s04_withdraw_and_forget_remove_the_rows_and_only_forget_is_audited() {
    withdraw_and_forget(&world(AuthPolicy::BearerRequired));
}

#[test]
fn s05_a_lost_answer_is_settled_by_the_next_push_without_duplicates() {
    lost_answer(&world(AuthPolicy::BearerRequired));
}

#[test]
fn s06_replayed_requests_are_stale_and_change_nothing() {
    let w = world(AuthPolicy::BearerRequired);
    let first = first_upload(&w);
    edit_on_one_device(&w, &first);
    withdraw_and_forget(&w);
    replayed_requests(&w);
}

#[test]
fn s07_a_rev_lead_at_the_hub_is_caught_up_through_not_removed_and_stale() {
    not_removed_by_a_rev_lead(&world(AuthPolicy::BearerRequired));
}

#[test]
fn s08_a_revoked_device_is_refused_and_converges_under_a_new_identity() {
    let mut w = world(AuthPolicy::BearerRequired);
    first_upload(&w);
    revoked_and_added_again(&mut w);
}

#[test]
fn s11_large_memories_are_split_over_requests_and_an_oversized_one_is_rejected() {
    large_memories(&world(AuthPolicy::BearerRequired));
}

/// All of it on one hub, in order, and then scenario 9: after everything
/// the devices did, a reconciliation and pushes until nothing is pending
/// leave the hub with exactly each device's eligible set.
#[test]
fn s09_after_every_scenario_a_reconciliation_leaves_the_hub_equal_to_the_devices() {
    let mut w = world(AuthPolicy::BearerRequired);
    let first = first_upload(&w);
    edit_on_one_device(&w, &first);
    supersede_chain(&w);
    withdraw_and_forget(&w);
    lost_answer(&w);
    replayed_requests(&w);
    not_removed_by_a_rev_lead(&w);
    let (old_id, old_held) = revoked_and_added_again(&mut w);
    reconciled(&w);
    // What the revoked identity uploaded is untouched by all of that.
    assert_eq!(w.hub.held(&old_id), old_held);
    println!(
        "the revoked identity still holds {} uploads at the hub",
        old_held.len()
    );
}

/// 10. Two devices push at the same moment, round after round, with texts
/// both have, edits both make, deletes and forgets.
#[test]
fn s10_two_devices_pushing_at_once_leave_a_hub_that_verifies() {
    const ROUNDS: usize = 5;
    let hub = HubServer::start(AuthPolicy::BearerRequired);
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let mut threads = Vec::new();
    for (name, agent) in [("device-a", "agent-a"), ("device-b", "agent-b")] {
        let added = hub.add_device(name);
        let (url, barrier) = (hub.url.clone(), barrier.clone());
        threads.push(std::thread::spawn(move || {
            let device = Device::new(&url, &added.token, agent);
            let mut shared: Vec<String> = Vec::new();
            let mut own: Vec<String> = Vec::new();
            let mut results: Vec<&'static str> = Vec::new();
            for round in 0..ROUNDS {
                // Each text carries a word of its own, to look for later.
                shared.push(device.ltm(&format!(
                    "s10: a text both devices store, round {round} zqfirst{round}"
                )));
                own.push(device.ltm(&format!("s10: {name} alone, round {round}")));
                if round >= 1 {
                    // Both make the same edit.
                    device.edit(
                        &shared[round - 1],
                        &format!(
                            "s10: both devices edited the text of round {} zqedited{}",
                            round - 1,
                            round - 1
                        ),
                    );
                }
                if round >= 2 {
                    device.delete(&own[round - 2]);
                }
                if round >= 3 {
                    device.forget(&shared[round - 3]);
                }
                barrier.wait();
                results.push(device.push().result);
            }
            let settled = device.settle();
            results.push(settled.last().unwrap().result);
            assert!(device.pending().is_empty());
            (added.device_id, device.eligible(), results)
        }));
    }
    let outcomes: Vec<_> = threads
        .into_iter()
        .map(|thread| thread.join().unwrap())
        .collect();

    hub.assert_verified();
    for (device_id, eligible, results) in &outcomes {
        assert_eq!(&hub.held(device_id), eligible);
        assert!(results.iter().all(|result| *result == "ok"), "{results:?}");
    }
    // The texts both still hold are one memory each, with two origins.
    let both: BTreeSet<String> = outcomes.iter().map(|(id, _, _)| id.clone()).collect();
    let shared_memories = hub.rows(
        "SELECT id FROM memories WHERE content LIKE 's10: a text both%'
             OR content LIKE 's10: both devices edited%'",
        &[],
    );
    // Rounds 0 and 1 were forgotten; 2 and 3 were edited, 4 was not.
    assert_eq!(shared_memories.len(), ROUNDS - 2);
    for row in shared_memories {
        assert_eq!(hub.origins(&row[0]), both);
        assert_eq!(hub.agents(&row[0]), ["agent-a", "agent-b"]);
    }
    // The side index followed, although the two devices' requests kept
    // meeting at its writer: every search finds exactly the memories that
    // exist, nothing marked the index for a rebuild, and what both devices
    // forgot (rounds 0 and 1, the first text and the edited one) has left
    // no term in any segment.
    // The scrub of the last forgets runs after their answers, on a thread
    // of its own: it is done when its record is gone.
    hub.wait_for_the_scrub();
    let db_path = hub.config.resolve_db_path();
    let index =
        crate::store::tantivy_fts::TantivyFts::open_existing(&db_path.with_extension("tantivy"))
            .unwrap();
    // (An edit on the device changes the content and leaves the summary,
    // which is the start of the first text.)
    for round in 0..ROUNDS {
        for word in [format!("zqfirst{round}"), format!("zqedited{round}")] {
            let memories = hub.rows(
                "SELECT COUNT(*) FROM memories
                  WHERE instr(content, ?1) > 0 OR instr(summary, ?1) > 0",
                &[&word],
            )[0][0]
                .parse::<usize>()
                .unwrap();
            assert_eq!(
                index.search(&word, None, 10).unwrap().len(),
                memories,
                "{word}"
            );
            if round < ROUNDS - 3 {
                assert_eq!(memories, 0, "{word} was forgotten");
                assert_eq!(index.term_doc_freq(&word).unwrap(), 0, "{word}");
            }
        }
    }
    assert!(
        !crate::search::warmup::tantivy_dirty_path(&db_path).exists(),
        "no index write was skipped"
    );
    // One forget per device and forgotten id.
    let forgets = hub.rows(
        "SELECT COUNT(*) FROM hub_audit WHERE action = 'forget'",
        &[],
    );
    assert_eq!(forgets[0][0], (2 * (ROUNDS - 3)).to_string());
}

// ── a request the hub does not go through to its end ───────────────────

/// Runs `body` with `hook` called before each item the hub applies.
fn with_before_item<T>(
    hub: &HubServer,
    hook: impl FnMut(usize) + Send + 'static,
    body: impl FnOnce() -> T,
) -> T {
    let path = hub.store().db_path().to_path_buf();
    let hooks = || {
        ingest::BEFORE_ITEM
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    };
    hooks().insert(path.clone(), Box::new(hook));
    let out = body();
    hooks().remove(&path);
    out
}

/// The operator revokes and purges a device while one of its requests
/// is being applied. The hub answers 401, the device reports
/// `unauthorized` and keeps everything pending, and the hub holds nothing
/// of the device afterwards.
#[test]
fn s12_a_device_revoked_and_purged_during_its_push_leaves_nothing_behind() {
    let w = world(AuthPolicy::BearerRequired);
    let ids: Vec<String> = (0..4)
        .map(|n| w.a.ltm(&format!("s12: memory number {n} of device a")))
        .collect();
    let config = w.hub.config.clone();
    let report = with_before_item(
        &w.hub,
        move |index| {
            if index == 2 {
                let store = config.open_store().unwrap();
                devices::revoke(&store, "device-a").unwrap();
                super::operate::purge_device(&store, &config, "device-a").unwrap();
            }
        },
        || w.a.push(),
    );
    assert_eq!(report.result, "unauthorized", "{report:?}");
    assert_eq!(report.upserted + report.unchanged, 0);
    assert_eq!(w.hub.recorded().len(), 1, "all four went in one request");
    assert_eq!(
        w.hub.rows(
            "SELECT COUNT(*) FROM hub_uploads WHERE device_id = ?1",
            &[&w.a_id]
        )[0][0],
        "0",
        "no upload of the purged device came back"
    );
    assert_eq!(w.hub.rows("SELECT COUNT(*) FROM memories", &[])[0][0], "0");
    w.hub.assert_verified();
    let pending = w.a.pending();
    for id in &ids {
        assert!(pending.contains(id), "the device keeps it pending");
    }
}

/// Another connection holds the hub's database when the second item
/// of a request is applied. The hub answers with the first item's result
/// after one wait for the lock; the device keeps the rest pending and the
/// next push delivers it.
#[test]
fn s13_a_busy_hub_answers_what_it_applied_and_the_device_keeps_the_rest() {
    let w = world(AuthPolicy::BearerRequired);
    let ids: Vec<String> = (0..4)
        .map(|n| w.a.ltm(&format!("s13: memory number {n} of device a")))
        .collect();
    let path = w.hub.store().db_path().to_path_buf();
    // Keeps the other connection, and its lock, for as long as the hook
    // is installed.
    let mut holders: Vec<rusqlite::Connection> = Vec::new();
    let started = std::time::Instant::now();
    let report = with_before_item(
        &w.hub,
        move |index| {
            if index == 1 {
                let conn = rusqlite::Connection::open(&path).unwrap();
                conn.execute_batch("BEGIN IMMEDIATE").unwrap();
                holders.push(conn);
            }
        },
        || w.a.push(),
    );
    let took = started.elapsed();
    assert_eq!(report.upserted, 1, "{report:?}");
    assert_eq!(report.unanswered, 3, "{report:?}");
    assert_eq!(w.hub.held(&w.a_id).len(), 1);
    assert_eq!(w.a.pending().len(), 3);
    // One wait of the connection's five seconds, not one per item.
    assert!(took < std::time::Duration::from_secs(9), "{took:?}");
    // The hook is gone and with it the other connection's lock.
    let reports = w.a.settle();
    assert_eq!(reports.last().unwrap().result, "ok", "{reports:#?}");
    assert!(w.a.pending().is_empty());
    assert_eq!(w.hub.held(&w.a_id).len(), ids.len());
    assert_hub_matches(&w, &w.a, &w.a_id);
    w.hub.assert_verified();
}

/// The answer to a forget does not wait for the scrub. While the scrub
/// is held back the device has its answer, the scrub is still recorded,
/// and the forgotten document's terms are still in the index's files;
/// once it runs, the record and the terms are gone.
#[test]
fn s14_a_forget_is_answered_before_its_scrub_which_then_runs_on_its_own() {
    let w = world(AuthPolicy::BearerRequired);
    let id =
        w.a.ltm("s14: a memory device a will forget, the zebrafinch one");
    // In the same request, so in the same index segment: a segment whose
    // every document is deleted is dropped without any scrub.
    w.a.ltm("s14: a memory that stays");
    assert_eq!(w.a.push().upserted, 2);
    let db_path = w.hub.store().db_path().to_path_buf();
    let index =
        crate::store::tantivy_fts::TantivyFts::open_existing(&db_path.with_extension("tantivy"))
            .unwrap();
    // In every field that holds the word (the content and the summary
    // made from it).
    let indexed = index.term_doc_freq("zebrafinch").unwrap();
    assert!(indexed > 0);
    let (release, released) = std::sync::mpsc::channel::<()>();
    ingest::BEFORE_SCRUB.lock().unwrap().insert(
        db_path,
        Box::new(move || {
            let _ = released.recv_timeout(std::time::Duration::from_secs(20));
        }),
    );

    // A connection that stays open, as a server's pool keeps some: when
    // the last connection to a database closes, SQLite empties the
    // write-ahead log by itself, and this test's own looks at the
    // database would do the scrub's work for it.
    let stays_open = w.hub.store();
    let hub_dir = stays_open.db_path().parent().unwrap().to_path_buf();

    w.a.forget(&id);
    let report = w.a.push();
    assert_eq!(report.forgotten, 1, "{report:?}");
    assert_eq!(
        w.hub.rows(
            "SELECT COUNT(*) FROM hub_state WHERE key = 'scrub_pending'",
            &[]
        )[0][0],
        "1",
        "the answer came while the scrub was still to run"
    );
    assert!(index.search("zebrafinch", None, 10).unwrap().is_empty());
    assert_eq!(
        index.term_doc_freq("zebrafinch").unwrap(),
        indexed,
        "deleted, and not yet out of the segment's files"
    );

    let files_with_the_word = || -> Vec<String> {
        let mut found = Vec::new();
        let mut walk = vec![hub_dir.clone()];
        while let Some(dir) = walk.pop() {
            for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    walk.push(path);
                } else if std::fs::read(&path)
                    .is_ok_and(|bytes| bytes.windows(10).any(|window| window == b"zebrafinch"))
                {
                    found.push(path.file_name().unwrap().to_string_lossy().into_owned());
                }
            }
        }
        found
    };
    assert!(
        !files_with_the_word().is_empty(),
        "before the scrub the word is still in a file of the hub"
    );

    release.send(()).unwrap();
    w.hub.wait_for_the_scrub();
    assert_eq!(
        files_with_the_word(),
        Vec::<String>::new(),
        "after the scrub no file of the hub holds the word"
    );
    assert_eq!(index.term_doc_freq("zebrafinch").unwrap(), 0);
    assert_eq!(
        w.hub.rows(
            "SELECT COUNT(*) FROM hub_state WHERE key LIKE 'reindex:%'",
            &[]
        )[0][0],
        "0"
    );
    drop(stays_open);
    w.hub.assert_verified();
}

/// A request that ends 401 because its device was revoked while it was
/// applied leaves the scrub of the forget it applied before that recorded,
/// and the server runs it after the answer like any other.
#[test]
fn s14b_what_a_request_that_ended_401_left_recorded_is_settled_after_the_answer() {
    let w = world(AuthPolicy::BearerRequired);
    let id = w.a.ltm("s14b: a memory device a will forget");
    assert_eq!(w.a.push().upserted, 1);
    w.a.forget(&id);
    w.a.ltm("s14b: a memory that is never delivered");
    let config = w.hub.config.clone();
    let report = with_before_item(
        &w.hub,
        move |index| {
            if index == 1 {
                devices::revoke(&config.open_store().unwrap(), "device-a").unwrap();
            }
        },
        || w.a.push(),
    );
    assert_eq!(report.result, "unauthorized", "{report:?}");
    assert_eq!(
        w.hub.rows(
            "SELECT COUNT(*) FROM hub_audit WHERE action = 'forget'",
            &[]
        )[0][0],
        "1",
        "the forget was applied before the device was revoked"
    );
    w.hub.wait_for_the_scrub();
    assert_eq!(
        w.hub.rows(
            "SELECT COUNT(*) FROM hub_state WHERE key LIKE 'reindex:%'",
            &[]
        )[0][0],
        "0"
    );
}

// ── a push without a device ────────────────────────────────────────────

/// One HTTP/1.1 request over a connection of its own: status and body.
fn raw_post(hub: &HubServer, path: &str, headers: &[(&str, &str)], body: &str) -> (u16, String) {
    use std::io::{Read, Write};
    let address = hub.url.trim_start_matches("http://");
    let mut stream = std::net::TcpStream::connect(address).unwrap();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(20)))
        .unwrap();
    let mut request = format!(
        "POST {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (name, value) in headers {
        request.push_str(&format!("{name}: {value}\r\n"));
    }
    request.push_str("\r\n");
    request.push_str(body);
    stream.write_all(request.as_bytes()).unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    let status = answer
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .unwrap_or_else(|| panic!("no status line: {answer:?}"));
    let body = answer.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
    (status, body)
}

/// While one push of a device is being applied, a second push of the same
/// device is answered 503 and applied not at all; another device's push
/// goes through; and once the first has ended the device pushes again.
#[test]
fn s14c_a_device_has_one_push_in_flight_and_a_second_is_told_to_try_later() {
    let hub = HubServer::start(AuthPolicy::BearerRequired);
    let a = hub.add_device("device-a");
    let b = hub.add_device("device-b");
    let headers = |token: &str| {
        vec![
            ("x-rein-action".to_string(), "1".to_string()),
            ("authorization".to_string(), format!("Bearer {token}")),
        ]
    };
    let post = |token: &str, origin_id: &str| {
        let headers = headers(token);
        let headers: Vec<(&str, &str)> = headers
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect();
        raw_post(
            &hub,
            "/api/sync/push",
            &headers,
            &format!(
                r#"{{"protocol":1,"items":[{{"op":"withdraw","origin_id":"{origin_id}","rev":1}}]}}"#
            ),
        )
    };
    let (entered, has_entered) = std::sync::mpsc::channel::<()>();
    let (release, released) = std::sync::mpsc::channel::<()>();
    let mut first = true;
    with_before_item(
        &hub,
        move |_| {
            if std::mem::replace(&mut first, false) {
                let _ = entered.send(());
                let _ = released.recv_timeout(std::time::Duration::from_secs(20));
            }
        },
        || {
            std::thread::scope(|scope| {
                let pushing = scope.spawn(|| post(&a.token, "first"));
                has_entered
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .expect("the first push is being applied");
                let (status, body) = post(&a.token, "second");
                assert_eq!(status, 503, "{body}");
                if crate::mcp::rest::most_pushes_in_flight() > 1 {
                    assert_eq!(post(&b.token, "other").0, 200);
                }
                release.send(()).unwrap();
                assert_eq!(pushing.join().unwrap().0, 200);
            })
        },
    );
    assert_eq!(
        hub.rows(
            "SELECT origin_id FROM hub_uploads WHERE device_id = ?1 ORDER BY origin_id",
            &[&a.device_id]
        ),
        [["first"]],
        "the refused push was not applied"
    );
    assert_eq!(post(&a.token, "second").0, 200, "and is taken afterwards");
}

/// While as many pushes are being applied on the hub's database as it
/// takes at a time, the push of a further device is answered 503 and
/// applied not at all; once one of them has ended it is taken.
#[test]
fn s14d_a_push_beyond_what_the_database_takes_at_a_time_is_told_to_try_later() {
    let hub = HubServer::start(AuthPolicy::BearerRequired);
    let a = hub.add_device("device-a");
    let post = || {
        let authorization = format!("Bearer {}", a.token);
        raw_post(
            &hub,
            "/api/sync/push",
            &[
                ("x-rein-action", "1"),
                ("authorization", authorization.as_str()),
            ],
            r#"{"protocol":1,"items":[{"op":"withdraw","origin_id":"one","rev":1}]}"#,
        )
    };
    let most = crate::mcp::rest::most_pushes_in_flight();
    let path = hub.config.resolve_db_path();
    // The pushes of other devices that are in flight: every slot the
    // database has.
    let mut others: Vec<_> = (0..most)
        .map(|n| {
            crate::mcp::rest::take_push_slot(&path, &format!("another-device-{n}"), most)
                .expect("a free slot")
        })
        .collect();
    let (status, body) = post();
    assert_eq!(status, 503, "{body}");
    assert!(
        body.contains("cannot receive a push now"),
        "the one 503 of the push: {body}"
    );
    assert!(
        hub.rows("SELECT origin_id FROM hub_uploads", &[])
            .is_empty(),
        "the refused push was not applied"
    );
    others.pop();
    assert_eq!(post().0, 200, "one ended: the push is taken");
}

/// A push without a device's token gets the one JSON 401 of the push
/// from the server itself, whatever the policy and the peer: not the plain
/// text 401 of a policy, and not the 403 `public` has for a remote
/// mutation.
#[test]
fn s15_a_push_without_a_device_token_is_answered_with_one_401() {
    let push = r#"{"protocol":1,"items":[]}"#;
    let marker = ("x-rein-action", "1");
    let remote = ("x-forwarded-for", "203.0.113.9");
    for (policy, hub) in [
        (AuthPolicy::BearerRequired, true),
        (AuthPolicy::OAuth, true),
        (AuthPolicy::Public, false),
        (AuthPolicy::LoopbackOnly, false),
    ] {
        let server = HubServer::start_on(policy, hub);
        let owner = format!("Bearer {OWNER}");
        for headers in [
            vec![marker],
            vec![marker, remote],
            vec![marker, remote, ("authorization", owner.as_str())],
            vec![marker, ("authorization", "Bearer rhd_not-a-token")],
            vec![remote],
        ] {
            let (status, body) = raw_post(&server, "/api/sync/push", &headers, push);
            assert_eq!(status, 401, "{policy:?} {headers:?}: {body}");
            assert!(
                body.contains(r#"{"error":"unauthorized"}"#),
                "{policy:?} {headers:?}: {body}"
            );
        }
    }
}
