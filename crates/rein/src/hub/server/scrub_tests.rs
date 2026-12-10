//! What a forget leaves behind on a hub, looked for in two ways: through
//! the database and the side indexes (does anything still hold or match the
//! text?) and in the bytes of every file next to the database.
//!
//! The text of one upload carries a distinct marker in each place a device
//! can put text: topic, summary, content (near the start, far inside a long
//! text, and one in CJK), a keyword, and a contributor's agent and project.
//! [`run`] plays one history that ends with the device's forget and returns
//! where each marker was still found. The tests below state what must be
//! clean and pin what is not.

use super::{devices, ingest};
use crate::config::ReinConfig;
use crate::hub::protocol::{
    PushItem, PushRequest, PushResult, PushStatus, WireContributor, HUB_PROTOCOL_VERSION,
};
use crate::store::SqliteStore;
use crate::types::traits::MemoryStore;
use rusqlite::types::ValueRef;
use rusqlite::OptionalExtension;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const DIMS: usize = 8;
/// Uploads that share the marked upload's request and are not forgotten.
const BYSTANDERS: usize = 3;
const T1: &str = "2026-03-02T10:00:00+00:00";

const TOPIC: &str = "ZqTopicMarker7F3A91C2D4E8B6K5";
const SUMMARY: &str = "ZqSummaryMarker5B8E2A7C1D9F4H3";
const CONTENT: &str = "ZqContentMarker9C4D7E1A2B6F8J2";
/// Far inside the content: on an overflow page of the row that holds it.
const DEEP: &str = "ZqDeepMarker3E6A9D2C8B1F7A4M6N";
const CJK: &str = "鹈鹕蘑菇琥珀齿轮灯塔罗盘";
const KEYWORD: &str = "ZqKeywordMarker2A7F4C9E1B8D6P1";
const AGENT: &str = "ZqAgentMarker8D1B6F3A7C2E9Q4R7";
const PROJECT: &str = "ZqProjectMarker6F2C8A4E9D1B7S8";
/// Device B's contributor, for the shared-text case.
const OTHER_AGENT: &str = "ZqOtherAgentMarker1C5E9A3D7B2F6";

const TEXT_MARKERS: [(&str, &str); 8] = [
    ("topic", TOPIC),
    ("summary", SUMMARY),
    ("content", CONTENT),
    ("content-deep", DEEP),
    ("content-cjk", CJK),
    ("keyword", KEYWORD),
    ("agent", AGENT),
    ("project", PROJECT),
];

/// The vector the derived memory is given in the passes with vectors.
const VECTOR: [f32; DIMS] = [
    0.137_911, -0.261_733, 0.419_377, -0.071_513, 0.553_919, -0.339_171, 0.228_611, 0.607_337,
];
/// Another one, put in `embed_cache` only.
const CACHED_VECTOR: [f32; DIMS] = [
    0.311_771, 0.091_939, -0.457_113, 0.203_317, -0.129_553, 0.517_733, -0.283_337, 0.401_159,
];

/// Something to look for in bytes.
struct Needle {
    marker: &'static str,
    bytes: Vec<u8>,
    /// Compared without regard to ASCII case (the bytes are lower case).
    folded: bool,
}

fn vector_bytes(vector: &[f32]) -> Vec<u8> {
    vector
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The tokens Tantivy's tokenizer makes of `text`, as the index stores them.
fn tantivy_tokens(text: &str) -> Vec<String> {
    use tantivy::tokenizer::{TokenStream, Tokenizer};
    let mut tokenizer = crate::store::jieba_tokenizer::JiebaTokenizer;
    let mut stream = tokenizer.token_stream(text);
    let mut tokens = Vec::new();
    while stream.advance() {
        tokens.push(stream.token().text.clone());
    }
    tokens
}

/// Every form a text marker can have in a file: as the device sent it, in
/// lower case (FTS5's and Tantivy's term dictionaries, the normalized
/// topic), and each token Tantivy cuts it into that is long enough not to
/// occur by chance (two CJK characters).
fn needles(with_vectors: bool) -> Vec<Needle> {
    let mut all = Vec::new();
    for (marker, text) in TEXT_MARKERS {
        let mut forms: BTreeSet<String> = BTreeSet::new();
        forms.insert(text.to_lowercase());
        forms.insert(crate::ops::normalize_topic_name(text));
        forms.extend(tantivy_tokens(text).into_iter().filter(|t| t.len() >= 6));
        for form in forms {
            all.push(Needle {
                marker,
                bytes: form.into_bytes(),
                folded: true,
            });
        }
    }
    if with_vectors {
        all.push(Needle {
            marker: "vector",
            bytes: vector_bytes(&VECTOR),
            folded: false,
        });
    }
    all
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && hay.windows(needle.len()).any(|window| window == needle)
}

/// The markers `bytes` holds.
fn markers_in(bytes: &[u8], needles: &[Needle]) -> BTreeSet<&'static str> {
    let lower = bytes.to_ascii_lowercase();
    needles
        .iter()
        .filter(|needle| contains(if needle.folded { &lower } else { bytes }, &needle.bytes))
        .map(|needle| needle.marker)
        .collect()
}

/// Words that do not repeat, so that a long text is long on disk too.
fn filler(seed: u64, bytes: usize) -> String {
    let mut state = seed;
    let mut out = String::with_capacity(bytes + 16);
    while out.len() < bytes {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push_str(&format!("w{:x} ", state >> 24));
    }
    out
}

fn marked_content() -> String {
    format!(
        "{CONTENT} {CJK} {} {DEEP} {}",
        filler(1, 20_000),
        filler(2, 20_000)
    )
}

fn upsert(origin_id: &str, rev: u64, content: String, marked: bool) -> PushItem {
    let (topic, summary, keyword, agent, project) = if marked {
        (TOPIC, SUMMARY, KEYWORD, AGENT, PROJECT)
    } else {
        ("plain notes", "a plain summary", "plain", "codex", "app")
    };
    PushItem::Upsert {
        origin_id: origin_id.into(),
        rev,
        content_hash: "not looked at".into(),
        supersedes: vec![],
        topic: topic.into(),
        summary: summary.into(),
        content,
        keywords: vec!["vpn".into(), keyword.into()],
        importance: "medium".into(),
        layer: "LTM".into(),
        source: "manual".into(),
        created_at: T1.into(),
        updated_at: T1.into(),
        contributors: vec![WireContributor {
            agent: agent.into(),
            project: project.into(),
            origin: "hook".into(),
            first_seen: T1.into(),
            last_seen: T1.into(),
        }],
    }
}

/// A hub database on a file, enabled the way `rein hub server enable`
/// does it, with two devices.
struct Hub {
    dir: tempfile::TempDir,
    config: ReinConfig,
    a: String,
    b: String,
    /// A second connection that stays open, as a server's would: without
    /// one, closing the last connection checkpoints and removes the WAL,
    /// and nothing could be said about what a request leaves in it.
    idle: rusqlite::Connection,
}

fn hub() -> Hub {
    let dir = tempfile::TempDir::new().unwrap();
    let mut config = ReinConfig::default();
    config.database.path = dir.path().join("hub.db").to_string_lossy().into_owned();
    config.hooks.buffer_dir = dir.path().join("buffer").to_string_lossy().into_owned();
    config.embedding.provider = "none".to_string();
    config.embedding.dimensions = DIMS;
    config.query_expansion.provider = "none".to_string();
    config.sync.supermemory_enabled = false;
    config.sync.auto_memory_enabled = false;
    let store = config.open_store().unwrap();
    super::enable(&store, &config).unwrap();
    let a = devices::add(&store, "device-a").unwrap().device_id;
    let b = devices::add(&store, "device-b").unwrap().device_id;
    let idle = rusqlite::Connection::open(dir.path().join("hub.db")).unwrap();
    // A connection opens the file at its first statement.
    let _: i64 = idle
        .query_row("SELECT COUNT(*) FROM hub_devices", [], |row| row.get(0))
        .unwrap();
    Hub {
        dir,
        config,
        a,
        b,
        idle,
    }
}

impl Hub {
    fn store(&self) -> SqliteStore {
        self.config.open_store().unwrap()
    }

    /// One request, on a store of its own, as the handler makes it.
    fn receive(&self, device: &str, items: Vec<PushItem>) -> Vec<PushResult> {
        let store = self.store();
        let request = PushRequest {
            protocol: HUB_PROTOCOL_VERSION,
            items,
        };
        ingest::receive(&store, &self.config, device, &request)
            .unwrap()
            .results
    }

    fn memory_ids(&self) -> Vec<String> {
        let store = self.store();
        let mut stmt = store
            .conn()
            .prepare("SELECT id FROM memories ORDER BY id")
            .unwrap();
        let ids = stmt
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<Result<Vec<String>, _>>()
            .unwrap();
        ids
    }

    /// Gives the memory a vector row and an HNSW entry, as the backfill
    /// with a provider would.
    fn give_vector(&self, memory_id: &str, vector: &[f32]) {
        let store = self.store();
        crate::store::vec::insert_embedding_checked(
            store.conn(),
            memory_id,
            vector,
            &store.vector_provenance(),
        )
        .unwrap();
        store.update_hnsw_for_vec_dedup(memory_id, vector);
        let index =
            crate::store::hnsw::HnswIndex::open(&self.dir.path().join("hub"), DIMS).unwrap();
        assert!(index.contains(memory_id));
    }

    fn tantivy(&self) -> crate::store::tantivy_fts::TantivyFts {
        crate::store::tantivy_fts::TantivyFts::open_existing(&self.dir.path().join("hub.tantivy"))
            .unwrap()
    }
}

fn statuses(results: &[PushResult]) -> Vec<PushStatus> {
    results.iter().map(|result| result.status).collect()
}

/// Where markers were found, by place.
type Found = BTreeMap<String, BTreeSet<&'static str>>;

fn note(found: &mut Found, place: impl Into<String>, markers: BTreeSet<&'static str>) {
    if !markers.is_empty() {
        found.entry(place.into()).or_default().extend(markers);
    }
}

/// Every value of every table (virtual tables and their shadow tables
/// included) that holds a marker.
fn sweep_tables(conn: &rusqlite::Connection, needles: &[Needle], found: &mut Found) {
    let tables: Vec<String> = conn
        .prepare("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(tables.iter().any(|name| name == "memories_fts_data"));
    assert!(tables.iter().any(|name| name == "hub_uploads"));
    for table in tables {
        let mut stmt = conn
            .prepare(&format!("SELECT * FROM \"{table}\""))
            .unwrap_or_else(|error| panic!("{table}: {error}"));
        let columns = stmt.column_count();
        let mut rows = stmt.query([]).unwrap();
        let mut markers = BTreeSet::new();
        while let Some(row) = rows.next().unwrap() {
            for column in 0..columns {
                match row.get_ref(column).unwrap() {
                    ValueRef::Text(bytes) | ValueRef::Blob(bytes) => {
                        markers.extend(markers_in(bytes, needles))
                    }
                    _ => {}
                }
            }
        }
        note(found, format!("table {table}"), markers);
    }
}

/// What the two full-text indexes still answer or hold for the markers.
fn sweep_indexes(hub: &Hub, conn: &rusqlite::Connection, memory_ids: &[String], found: &mut Found) {
    // FTS5: a query, and the vocabulary of the index itself.
    conn.execute_batch(
        "CREATE VIRTUAL TABLE IF NOT EXISTS temp.scrub_vocab
             USING fts5vocab('main', 'memories_fts', 'row')",
    )
    .unwrap();
    let tantivy = hub.tantivy();
    for (marker, text) in TEXT_MARKERS {
        let matched: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH ?1",
                rusqlite::params![format!("\"{text}\"")],
                |row| row.get(0),
            )
            .unwrap();
        if matched > 0 {
            note(found, "fts5 match", BTreeSet::from([marker]));
        }
        let in_vocab: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM temp.scrub_vocab WHERE instr(term, ?1) > 0",
                rusqlite::params![text.to_lowercase()],
                |row| row.get(0),
            )
            .unwrap();
        if in_vocab > 0 {
            note(found, "fts5 vocabulary", BTreeSet::from([marker]));
        }
        if !tantivy.search(text, None, 10).unwrap().is_empty() {
            note(found, "tantivy search", BTreeSet::from([marker]));
        }
        let held: u64 = tantivy_tokens(text)
            .iter()
            .map(|token| tantivy.term_doc_freq(token).unwrap())
            .sum();
        if held > 0 {
            note(found, "tantivy terms", BTreeSet::from([marker]));
        }
    }
    let (_, _, deleted) = tantivy.segment_stats().unwrap();
    if deleted > 0 {
        note(found, "tantivy deleted docs", BTreeSet::from(["(any)"]));
    }
    let hnsw = crate::store::hnsw::HnswIndex::open(&hub.dir.path().join("hub"), DIMS).unwrap();
    for id in memory_ids {
        if tantivy.has_live_doc(id).unwrap() {
            note(found, "tantivy live doc", BTreeSet::from(["(id)"]));
        }
        if hnsw.contains(id) {
            note(found, "hnsw entry", BTreeSet::from(["(id)"]));
        }
    }
}

/// A file's name with what differs from run to run taken out: a Tantivy
/// segment file is named by a random id.
fn label(dir: &Path, path: &Path) -> String {
    let relative = path.strip_prefix(dir).unwrap();
    let name = relative.to_string_lossy().into_owned();
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let segment = stem.split('.').next().unwrap_or("");
    if segment.len() == 32 && segment.bytes().all(|b| b.is_ascii_hexdigit()) {
        return name.replace(segment, "<segment>");
    }
    name
}

/// The markers in the bytes of every file under `dir`.
fn sweep_files(dir: &Path, prefix: &str, needles: &[Needle], found: &mut Found) {
    fn walk(dir: &Path, files: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(&path, files);
            } else {
                files.push(path);
            }
        }
    }
    let mut files = Vec::new();
    walk(dir, &mut files);
    assert!(files.iter().any(|path| path.ends_with("hub.db")));
    for path in files {
        // A file can go between the listing and the read (a lock file).
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        note(
            found,
            format!("{prefix} {}", label(dir, &path)),
            markers_in(&bytes, needles),
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum History {
    /// Upload, then forget.
    Forget,
    /// Upload, upload a new text without the markers, then forget.
    EditThenForget,
    /// Upload, withdraw, then forget.
    WithdrawThenForget,
    /// Upload; another connection, one that receives nothing, rewrites the
    /// memory's row (what `rein gc`, a recall's access count and the vector
    /// backfill do on a hub); then forget.
    TouchedThenForget,
}

/// Who removes the marked upload at the end of a history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Removal {
    /// Device A pushes a forget.
    DeviceForget,
    /// The operator forgets the upload (`rein hub upload forget`).
    OperatorForget,
    /// Device A is revoked and purged (`rein hub device purge`). The
    /// uploads that stay are device B's.
    DevicePurge,
    /// Both devices are revoked and the hub is disabled with `--purge`
    /// (`rein hub server disable --purge`). Nothing stays.
    HubPurge,
}

/// [`run_removal`] with the device's own forget at the end.
fn run(history: History, with_vectors: bool, measures: bool) -> Found {
    run_removal(history, with_vectors, measures, Removal::DeviceForget)
}

/// Plays `history` for device A's one upload, removes the upload as
/// `removal` says, and returns where the markers were found afterwards.
///
/// `file` places are the files as the forget request left them, with a
/// second connection still open; `checkpointed file` places are the files
/// after `PRAGMA wal_checkpoint(TRUNCATE)` on top of that.
fn run_removal(history: History, with_vectors: bool, measures: bool, removal: Removal) -> Found {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            ingest::SCRUB_OFF.with(|off| off.set(false));
        }
    }
    let _restore = Restore;
    ingest::SCRUB_OFF.with(|off| off.set(!measures));
    let hub = hub();
    let needles = needles(with_vectors);
    let origin = "origin-1";

    // Other uploads arrive in the same request and stay: a memory rarely
    // has a page of the database or a segment of an index to itself.
    let mut first = vec![upsert(origin, 1, marked_content(), true)];
    let mut others = Vec::new();
    for n in 0..BYSTANDERS {
        let text = format!("bystander {n} {}", filler(10 + n as u64, 3_000));
        others.push(upsert(&format!("bystander-{n}"), 1, text, false));
    }
    if removal == Removal::DevicePurge {
        // What stays after a purge of A is what B uploaded.
        assert_eq!(statuses(&hub.receive(&hub.a, first)), [PushStatus::Stored]);
        assert_eq!(
            statuses(&hub.receive(&hub.b, others)),
            [PushStatus::Stored; BYSTANDERS]
        );
    } else {
        first.extend(others);
        assert_eq!(
            statuses(&hub.receive(&hub.a, first)),
            [PushStatus::Stored; BYSTANDERS + 1]
        );
    }
    let bystanders = |hub: &Hub| -> Vec<String> {
        let store = hub.store();
        let mut stmt = store
            .conn()
            .prepare(
                "SELECT g.memory_id FROM hub_groups g JOIN hub_uploads u USING (group_key)
                  WHERE u.origin_id LIKE 'bystander-%' ORDER BY 1",
            )
            .unwrap();
        let ids = stmt
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<Result<Vec<String>, _>>()
            .unwrap();
        ids
    };
    let kept = bystanders(&hub);
    assert_eq!(kept.len(), BYSTANDERS);
    let memory_ids: Vec<String> = hub
        .memory_ids()
        .into_iter()
        .filter(|id| !kept.contains(id))
        .collect();
    assert_eq!(memory_ids.len(), 1);
    let vector_rows = |hub: &Hub| -> i64 {
        hub.store()
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM vec_memories WHERE id = ?1",
                rusqlite::params![memory_ids[0]],
                |row| row.get(0),
            )
            .unwrap()
    };
    if with_vectors {
        hub.give_vector(&memory_ids[0], &VECTOR);
        assert_eq!(vector_rows(&hub), 1);
    }
    // The markers are there to be found: the sweeps are not blind.
    {
        let mut before = Found::new();
        let store = hub.store();
        sweep_tables(store.conn(), &needles, &mut before);
        sweep_indexes(&hub, store.conn(), &[], &mut before);
        sweep_files(hub.dir.path(), "file", &needles, &mut before);
        for place in [
            "table hub_uploads",
            "table memories",
            "fts5 match",
            "tantivy search",
        ] {
            assert!(before.contains_key(place), "{place}: {before:?}");
        }
        let everywhere: BTreeSet<&str> = before.values().flatten().copied().collect();
        for needle in &needles {
            assert!(everywhere.contains(needle.marker), "{}", needle.marker);
        }
    }

    let mut all_memory_ids = memory_ids.clone();
    let mut rev = 1;
    match history {
        History::Forget => {}
        History::EditThenForget => {
            rev += 1;
            let plain = format!("a plain text {}", filler(3, 2_000));
            assert_eq!(
                statuses(&hub.receive(&hub.a, vec![upsert(origin, rev, plain, false)])),
                [PushStatus::Stored]
            );
            all_memory_ids = hub
                .memory_ids()
                .into_iter()
                .filter(|id| !kept.contains(id))
                .collect();
            all_memory_ids.extend(memory_ids.clone());
        }
        History::TouchedThenForget => {
            // A row that grows is written anew, and its old cell and
            // overflow pages are freed by this connection.
            let store = hub.store();
            let touched = store
                .conn()
                .execute(
                    "UPDATE memories SET access_count = 70000, strength = 0.25,
                            last_accessed = '2020-01-01T00:00:00+00:00'",
                    [],
                )
                .unwrap();
            assert_eq!(touched, BYSTANDERS + 1);
            let (decayed, pruned, _) = crate::ops::run_gc(&store, 0.0, false).unwrap();
            assert_eq!((decayed as usize, pruned), (BYSTANDERS + 1, 0));
        }
        History::WithdrawThenForget => {
            rev += 1;
            let withdraw = PushItem::Withdraw {
                origin_id: origin.into(),
                rev,
            };
            assert_eq!(
                statuses(&hub.receive(&hub.a, vec![withdraw])),
                [PushStatus::Removed]
            );
        }
    }
    match removal {
        Removal::DeviceForget => {
            rev += 1;
            let forget = PushItem::Forget {
                origin_id: origin.into(),
                rev,
            };
            assert_eq!(
                statuses(&hub.receive(&hub.a, vec![forget])),
                [PushStatus::Removed]
            );
        }
        // Each command on a store of its own, as the command line opens one.
        Removal::OperatorForget => {
            let outcome =
                super::operate::forget_upload(&hub.store(), &hub.config, "device-a", origin)
                    .unwrap();
            assert!(!outcome.already);
        }
        Removal::DevicePurge => {
            devices::revoke(&hub.store(), "device-a").unwrap();
            let outcome =
                super::operate::purge_device(&hub.store(), &hub.config, "device-a").unwrap();
            assert_eq!(outcome.uploads_held + outcome.removal_records, 1);
        }
        Removal::HubPurge => {
            devices::revoke(&hub.store(), "device-a").unwrap();
            devices::revoke(&hub.store(), "device-b").unwrap();
            let purged = super::disable(&hub.store(), true).unwrap().purged.unwrap();
            assert_eq!(purged.devices, 2);
            assert_eq!(purged.memories_left, 0);
            all_memory_ids.extend(kept.clone());
        }
    }
    let kept = if removal == Removal::HubPurge {
        Vec::new()
    } else {
        kept
    };

    let mut found = Found::new();
    sweep_files(hub.dir.path(), "file", &needles, &mut found);
    assert_eq!(vector_rows(&hub), 0, "the vector row is gone");
    let store = hub.store();
    let conn = store.conn();
    assert_eq!(hub.memory_ids(), kept, "the other uploads' memories stay");
    let (_, documents, deleted) = hub.tantivy().segment_stats().unwrap();
    assert_eq!(
        usize::try_from(documents - deleted).unwrap(),
        kept.len(),
        "and so do their documents"
    );
    sweep_tables(conn, &needles, &mut found);
    sweep_indexes(&hub, conn, &all_memory_ids, &mut found);
    // The audit row of the forget, and nothing of the upload in it.
    let audit: Vec<(String, Option<String>, String, Option<i64>)> = conn
        .prepare("SELECT device_id, origin_id, action, rev FROM hub_audit WHERE action = 'forget'")
        .unwrap()
        .query_map([], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
        })
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let upload: Option<(String, Option<String>, Option<String>)> = conn
        .query_row(
            "SELECT state, content, group_key FROM hub_uploads WHERE origin_id = ?1",
            rusqlite::params![origin],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .unwrap();
    if matches!(removal, Removal::DevicePurge | Removal::HubPurge) {
        assert_eq!(audit, [], "a purge is audited as a purge");
        let purges: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM hub_audit
                  WHERE action = 'purge' AND device_id = ?1 AND origin_id IS NULL",
                rusqlite::params![hub.a],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(purges, 1);
        assert_eq!(upload, None, "a purge keeps no record");
    } else {
        // A device's forget carries a new rev; the operator's keeps the
        // one the record had.
        assert_eq!(
            audit,
            [(
                hub.a.clone(),
                Some(origin.to_string()),
                "forget".to_string(),
                Some(i64::try_from(rev).unwrap())
            )]
        );
        assert_eq!(upload, Some(("forgotten".to_string(), None, None)));
    }

    let (busy, _log, _checkpointed): (i64, i64, i64) = conn
        .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })
        .unwrap();
    assert_eq!(busy, 0, "the checkpoint was not blocked");
    sweep_files(hub.dir.path(), "checkpointed file", &needles, &mut found);
    drop(store);
    drop(hub.idle);
    found
}

fn render(found: &Found) -> String {
    let mut out = String::new();
    for (place, markers) in found {
        let list: Vec<&str> = markers.iter().copied().collect();
        out.push_str(&format!("    {place}: {}\n", list.join(", ")));
    }
    if out.is_empty() {
        out.push_str("    (nothing)\n");
    }
    out
}

const HISTORIES: [(History, bool); 5] = [
    (History::Forget, false),
    (History::Forget, true),
    (History::EditThenForget, true),
    (History::WithdrawThenForget, true),
    (History::TouchedThenForget, true),
];

fn places(found: &Found) -> Vec<(&str, Vec<&'static str>)> {
    found
        .iter()
        .map(|(place, markers)| (place.as_str(), markers.iter().copied().collect()))
        .collect()
}

/// After a forget nothing of the upload's text is left: no table holds it,
/// no index matches it or keeps a term or a deleted document of it, and no
/// file next to the database has its bytes, neither as the request left
/// the files nor after a checkpoint. The same when the text had been
/// replaced by an edit, or withdrawn, before the forget.
///
/// One thing stays, pinned here so that a change is noticed.
/// STATED LIMIT: the HNSW file keeps the bytes of the removed vector (the
/// entry is gone and nothing finds it) until the index is rebuilt.
#[test]
fn a_forgotten_upload_is_scrubbed_from_the_database_the_indexes_and_the_files() {
    for (history, with_vectors) in HISTORIES {
        let found = run(history, with_vectors, true);
        let expected: Vec<(&str, Vec<&str>)> = if with_vectors {
            vec![
                ("checkpointed file hub.usearch", vec!["vector"]),
                ("file hub.usearch", vec!["vector"]),
            ]
        } else {
            Vec::new()
        };
        assert_eq!(
            places(&found),
            expected,
            "{history:?}, vectors {with_vectors}:\n{}",
            render(&found)
        );
    }
}

/// The operator's removals scrub like a device's forget: after `rein hub
/// upload forget`, after `rein hub device purge` and after `rein hub server
/// disable --purge` nothing of the text is left in a table, an index or a
/// file, with the same one stated limit (the vector's bytes in the HNSW
/// file).
#[test]
fn the_operators_removals_scrub_like_a_forget() {
    // Not every history for both: each run writes and sweeps a database.
    let cases = [
        (Removal::OperatorForget, History::Forget, true),
        (Removal::OperatorForget, History::WithdrawThenForget, false),
        (Removal::DevicePurge, History::EditThenForget, true),
        (Removal::DevicePurge, History::WithdrawThenForget, false),
        (Removal::HubPurge, History::Forget, true),
    ];
    {
        for (removal, history, with_vectors) in cases {
            let found = run_removal(history, with_vectors, true, removal);
            let expected: Vec<(&str, Vec<&str>)> = if with_vectors {
                vec![
                    ("checkpointed file hub.usearch", vec!["vector"]),
                    ("file hub.usearch", vec!["vector"]),
                ]
            } else {
                Vec::new()
            };
            assert_eq!(
                places(&found),
                expected,
                "{removal:?}, {history:?}, vectors {with_vectors}:\n{}",
                render(&found)
            );
        }
    }
}

/// What the measures are for: without them a forget removes the rows, and
/// queries find nothing, but the text is still in the write-ahead log, in
/// the database file once that log is checkpointed, in the FTS5 index's
/// segments and in the Tantivy segment of the deleted document. Run with
/// `--nocapture` for the whole table.
#[test]
fn without_the_measures_a_forget_leaves_the_text_in_the_files() {
    for (history, with_vectors) in HISTORIES {
        let found = run(history, with_vectors, false);
        println!(
            "{history:?}, vectors {with_vectors}, without the measures:\n{}",
            render(&found)
        );
        let all: BTreeSet<&str> = TEXT_MARKERS.iter().map(|(marker, _)| *marker).collect();
        let in_place = |place: &str| found.get(place).cloned().unwrap_or_default();
        // The log holds every page the upload was written to.
        let mut in_log = in_place("file hub.db-wal");
        in_log.remove("vector");
        assert_eq!(in_log, all, "{history:?}");
        // The checkpoint copies freed pages as they are.
        for marker in ["topic", "summary", "content", "content-deep", "content-cjk"] {
            assert!(
                in_place("checkpointed file hub.db").contains(marker),
                "{history:?} {marker}"
            );
        }
        // Tantivy indexes topic, summary, content and keywords.
        assert_eq!(
            in_place("tantivy terms"),
            BTreeSet::from([
                "topic",
                "summary",
                "content",
                "content-deep",
                "content-cjk",
                "keyword"
            ]),
            "{history:?}"
        );
        assert!(found.contains_key("tantivy deleted docs"), "{history:?}");
        assert!(found.contains_key("table memories_fts_data"), "{history:?}");
        // No query finds anything, with or without the measures.
        for place in [
            "fts5 match",
            "fts5 vocabulary",
            "tantivy search",
            "tantivy live doc",
            "hnsw entry",
            "table memories",
            "table hub_uploads",
            "table hub_upload_contributors",
            "table memory_evidence",
            "table memory_provenance",
            "table hub_audit",
        ] {
            assert!(!found.contains_key(place), "{history:?} {place}");
        }
    }
}

/// The two settings that make deletes overwrite are on for a hub and for
/// nothing else: `secure_delete` on every connection opened on a hub
/// database, whoever opens it, and FTS5 `secure-delete` from the hub's
/// first request on.
#[test]
fn every_connection_on_a_hub_overwrites_what_it_deletes_and_no_other_database_does() {
    let secure = |conn: &rusqlite::Connection| -> i64 {
        conn.query_row("PRAGMA secure_delete", [], |row| row.get(0))
            .unwrap()
    };
    let fts_secure = |conn: &rusqlite::Connection| -> Option<i64> {
        use rusqlite::OptionalExtension;
        conn.query_row(
            "SELECT v FROM memories_fts_config WHERE k = 'secure-delete'",
            [],
            |row| row.get(0),
        )
        .optional()
        .unwrap()
    };
    let hub = hub();
    let path = hub.dir.path().join("hub.db");
    assert_eq!(secure(hub.store().conn()), 1, "a store");
    let pooled = crate::store::pool::open_conn(&path).unwrap();
    assert_eq!(secure(&pooled), 1, "a pool connection");
    assert_eq!(fts_secure(&pooled), None, "nothing was received yet");
    hub.receive(&hub.a, vec![upsert("a-1", 1, "a fact".into(), false)]);
    assert_eq!(fts_secure(&pooled), Some(1));

    // A database that is no hub: a device's, or any other.
    let dir = tempfile::TempDir::new().unwrap();
    let plain_path = dir.path().join("memories.db");
    let plain = SqliteStore::new(&plain_path, "test-model", DIMS).unwrap();
    plain
        .store(crate::hub::tests::memory(
            "notes",
            "a fact",
            crate::types::MemoryLayer::LTM,
        ))
        .unwrap();
    assert_eq!(secure(plain.conn()), 0);
    assert_eq!(
        secure(&crate::store::pool::open_conn(&plain_path).unwrap()),
        0
    );
    assert_eq!(fts_secure(plain.conn()), None);
    // It becomes a hub: connections opened from then on have it.
    drop(plain);
    let dir = tempfile::TempDir::new().unwrap();
    let becoming = dir.path().join("hub.db");
    let store = SqliteStore::new(&becoming, "test-model", DIMS).unwrap();
    assert_eq!(secure(store.conn()), 0);
    crate::hub::state::set(
        store.conn(),
        crate::hub::state::KEY_ROLE,
        super::ROLE_SERVER,
    )
    .unwrap();
    assert_eq!(
        secure(
            SqliteStore::new(&becoming, "test-model", DIMS)
                .unwrap()
                .conn()
        ),
        1
    );
}

fn same_text_from_b(origin_id: &str, rev: u64) -> PushItem {
    let mut item = upsert(origin_id, rev, marked_content(), true);
    if let PushItem::Upsert { contributors, .. } = &mut item {
        contributors[0].agent = OTHER_AGENT.into();
        contributors[0].project = "other-project".into();
    }
    item
}

/// STATED NON-GOAL: a forget is one device's. When another device holds an
/// upload with the same text, the memory and its text stay, attributed to
/// that device alone. What goes is what only the forgetting device said:
/// its contributors.
#[test]
fn a_forget_leaves_the_text_another_device_also_uploaded_and_removes_its_own_contributors() {
    let hub = hub();
    let needles = needles(false);
    assert_eq!(
        statuses(&hub.receive(&hub.a, vec![upsert("a-1", 1, marked_content(), true)])),
        [PushStatus::Stored]
    );
    assert_eq!(
        statuses(&hub.receive(&hub.b, vec![same_text_from_b("b-1", 1)])),
        [PushStatus::Stored]
    );
    let ids = hub.memory_ids();
    assert_eq!(ids.len(), 1, "one memory for the two uploads");
    let agents = |hub: &Hub| -> Vec<String> {
        let store = hub.store();
        let mut stmt = store
            .conn()
            .prepare("SELECT agent FROM memory_provenance ORDER BY agent")
            .unwrap();
        let rows = stmt
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<Result<Vec<String>, _>>()
            .unwrap();
        rows
    };
    assert_eq!(agents(&hub), [AGENT, OTHER_AGENT]);

    let forget = PushItem::Forget {
        origin_id: "a-1".into(),
        rev: 2,
    };
    assert_eq!(
        statuses(&hub.receive(&hub.a, vec![forget])),
        [PushStatus::Removed]
    );

    assert_eq!(hub.memory_ids(), ids, "the memory stays, under its id");
    assert_eq!(agents(&hub), [OTHER_AGENT]);
    let store = hub.store();
    let conn = store.conn();
    let content: String = conn
        .query_row("SELECT content FROM memories", [], |row| row.get(0))
        .unwrap();
    assert_eq!(content, marked_content().trim());
    let held: Vec<(String, String)> = conn
        .prepare("SELECT device_id, state FROM hub_uploads ORDER BY origin_id")
        .unwrap()
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(
        held,
        [
            (hub.a.clone(), "forgotten".to_string()),
            (hub.b.clone(), "held".to_string())
        ]
    );
    assert!(ingest::verify(&store).unwrap().is_clean());
    assert!(!hub.tantivy().search(CONTENT, None, 10).unwrap().is_empty());

    let mut found = Found::new();
    sweep_tables(conn, &needles, &mut found);
    sweep_files(hub.dir.path(), "file", &needles, &mut found);
    let everywhere: BTreeSet<&str> = found.values().flatten().copied().collect();
    // The text is still there, in B's upload and in the memory.
    for marker in [
        "topic",
        "summary",
        "content",
        "content-deep",
        "content-cjk",
        "keyword",
    ] {
        assert!(found["table hub_uploads"].contains(marker), "{marker}");
        assert!(found["table memories"].contains(marker), "{marker}");
    }
    // A's contributor is nowhere: no table, no file.
    assert!(
        !everywhere.contains("agent") && !everywhere.contains("project"),
        "{}",
        render(&found)
    );
}

/// STATED LIMIT: `embed_cache` keeps the vector that was computed for the
/// text, under a hash of the text. A forget does not find it (the row is
/// not tied to a memory) and it ages out with the cache. The cache holds
/// no text.
#[test]
fn the_embed_cache_keeps_a_vector_under_a_text_hash_and_holds_no_text() {
    let hub = hub();
    let needles = needles(false);
    assert_eq!(
        statuses(&hub.receive(&hub.a, vec![upsert("a-1", 1, marked_content(), true)])),
        [PushStatus::Stored]
    );
    let model = hub.config.embedding_model();
    let embedded = {
        let store = hub.store();
        let (topic, summary, content): (String, String, String) = store
            .conn()
            .query_row("SELECT topic, summary, content FROM memories", [], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })
            .unwrap();
        let embedded = crate::embed::prepend_metadata(&topic, &summary, &content);
        crate::embed::EmbedCache::put(store.conn(), &embedded, &model, &CACHED_VECTOR).unwrap();
        embedded
    };
    let forget = PushItem::Forget {
        origin_id: "a-1".into(),
        rev: 2,
    };
    assert_eq!(
        statuses(&hub.receive(&hub.a, vec![forget])),
        [PushStatus::Removed]
    );
    assert!(hub.memory_ids().is_empty());

    let store = hub.store();
    let conn = store.conn();
    assert_eq!(
        crate::embed::EmbedCache::get(conn, &embedded, &model).unwrap(),
        Some(CACHED_VECTOR.to_vec()),
        "the cached vector outlives the forget"
    );
    let mut found = Found::new();
    sweep_tables(conn, &needles, &mut found);
    sweep_files(hub.dir.path(), "file", &needles, &mut found);
    assert!(found.is_empty(), "no text anywhere:\n{}", render(&found));
    let columns: Vec<String> = conn
        .prepare("SELECT name FROM pragma_table_info('embed_cache') ORDER BY name")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(columns, ["created_at", "embedding", "query_hash"]);
    let key: String = conn
        .query_row("SELECT query_hash FROM embed_cache", [], |row| row.get(0))
        .unwrap();
    assert!(
        key.len() == 64 && key.bytes().all(|b| b.is_ascii_hexdigit()),
        "the key is a hash"
    );
}

/// What the measures cost: a forget on a hub that holds 5 000 memories,
/// with and without them, and the two ways of cleaning the FTS5 index next
/// to each other. Also the scrub itself at that size, where the upload
/// shares pages and segments with thousands of others. Prints the times
/// (`--nocapture`); the bound it asserts is above them and below the 30
/// seconds a device waits.
///
/// Measured on 2026-12-10, unoptimized build: a forget without the
/// measures 30-40 ms, with them 3.1 s, of which the checkpoint is 2-6 ms
/// and the rest the rewrite of one Tantivy segment of about 3 500
/// documents. FTS5 `optimize` after each forget would be 88 ms here and
/// grows with the index; it is not used. What is used instead costs on
/// every write, not on a forget: `secure_delete` and FTS5 `secure-delete`
/// together add nothing that shows to a first upload of 500 items (1.53 s
/// either way) and about 12 % to an edit of all 500 (1.75 s without,
/// 1.95 s with; `a_request_of_500_items…` run alone, the measures forced
/// off and on).
///
/// Ignored in the ordinary run: it keeps the disk and every core busy for
/// most of a minute, which the timing tests that run next to it feel. Run
/// it with `cargo test -p rein --lib scrub_tests -- --ignored --nocapture`.
/// The same history at a tenth of the size runs always.
#[test]
#[ignore = "a measurement: about a minute of disk and CPU"]
fn a_forget_among_five_thousand_memories_is_scrubbed_and_stays_cheap() {
    forget_among(5_000);
}

/// A forgotten upload that shares its pages and its index segments with
/// hundreds of others is scrubbed like one that is alone.
#[test]
fn a_forget_among_five_hundred_memories_is_scrubbed() {
    forget_among(500);
}

fn forget_among(memories: usize) {
    let per_request = memories / 10;
    let hub = hub();
    let needles = needles(false);
    let built = std::time::Instant::now();
    for request in 0..memories / per_request {
        let items: Vec<PushItem> = (0..per_request)
            .map(|n| {
                let index = request * per_request + n;
                if index == memories / 2 {
                    return upsert("marked", 1, marked_content(), true);
                }
                let text = format!("fact {index} {}", filler(100 + index as u64, 600));
                upsert(&format!("plain-{index}"), 1, text, false)
            })
            .collect();
        assert_eq!(hub.receive(&hub.a, items).len(), per_request);
    }
    println!("built {memories} memories in {:?}", built.elapsed());
    assert_eq!(hub.memory_ids().len(), memories);

    let timed_forget = |origin: &str, measures: bool| {
        ingest::SCRUB_OFF.with(|off| off.set(!measures));
        let forget = PushItem::Forget {
            origin_id: origin.into(),
            rev: 2,
        };
        let started = std::time::Instant::now();
        let results = hub.receive(&hub.a, vec![forget]);
        let elapsed = started.elapsed();
        ingest::SCRUB_OFF.with(|off| off.set(false));
        assert_eq!(statuses(&results), [PushStatus::Removed]);
        elapsed
    };
    // Twice each: the first of a kind pays for what the build left (the
    // log of the uploads, their segments).
    let without = [
        timed_forget("plain-10", false),
        timed_forget("plain-11", false),
    ];
    let with = [
        timed_forget("plain-20", true),
        timed_forget("plain-21", true),
    ];
    println!("forget without the measures: {without:?}");
    println!("forget with the measures:    {with:?}");

    // The alternative to FTS5 `secure-delete`: merging the whole full-text
    // index after a forget.
    {
        let store = hub.store();
        let started = std::time::Instant::now();
        store
            .conn()
            .execute(
                "INSERT INTO memories_fts(memories_fts) VALUES('optimize')",
                [],
            )
            .unwrap();
        println!("FTS5 optimize, for comparison: {:?}", started.elapsed());
    }
    // An edit of a request's worth of uploads, which frees as many old
    // texts under the measures.
    let edits: Vec<PushItem> = (0..per_request)
        .map(|n| {
            let index = memories / 5 + n;
            let text = format!("edited {index} {}", filler(900_000 + index as u64, 600));
            upsert(&format!("plain-{index}"), 3, text, false)
        })
        .collect();
    let started = std::time::Instant::now();
    assert_eq!(hub.receive(&hub.a, edits).len(), per_request);
    println!("edit of {per_request} uploads: {:?}", started.elapsed());

    let marked = timed_forget("marked", true);
    println!("forget of the marked upload: {marked:?}");
    for elapsed in with.iter().chain([&marked]) {
        assert!(*elapsed < std::time::Duration::from_secs(20), "{elapsed:?}");
    }

    let mut found = Found::new();
    sweep_files(hub.dir.path(), "file", &needles, &mut found);
    let store = hub.store();
    sweep_tables(store.conn(), &needles, &mut found);
    sweep_indexes(&hub, store.conn(), &[], &mut found);
    assert!(found.is_empty(), "{}", render(&found));
    assert_eq!(hub.memory_ids().len(), memories - 5);
    assert!(ingest::verify(&store).unwrap().is_clean());
}
