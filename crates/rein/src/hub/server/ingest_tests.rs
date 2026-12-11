use super::*;
use crate::hub::server::ROLE_SERVER;
use crate::hub::state;
use crate::types::traits::MemoryStore;
use crate::types::MemoryStatus;

const A: &str = "device-a";
const B: &str = "device-b";
const T1: &str = "2026-03-02T10:00:00+00:00";
const T2: &str = "2026-03-03T10:00:00+00:00";

fn add_devices(store: &SqliteStore) {
    for (n, device) in [A, B].iter().enumerate() {
        store
            .conn()
            .execute(
                "INSERT INTO hub_devices (device_id, name, token_hash, created_at)
                 VALUES (?1, ?2, ?3, 't')",
                rusqlite::params![device, format!("name-{n}"), format!("hash-{n}")],
            )
            .unwrap();
    }
}

/// An in-memory hub with two devices.
fn hub() -> SqliteStore {
    let store = SqliteStore::in_memory().unwrap();
    state::set(store.conn(), state::KEY_ROLE, ROLE_SERVER).unwrap();
    add_devices(&store);
    store
}

/// A hub on a file, for what `:memory:` cannot show: side indexes and a
/// second connection.
fn file_hub(dir: &tempfile::TempDir) -> SqliteStore {
    let store = open(dir);
    state::set(store.conn(), state::KEY_ROLE, ROLE_SERVER).unwrap();
    add_devices(&store);
    store
}

fn open(dir: &tempfile::TempDir) -> SqliteStore {
    SqliteStore::new(&dir.path().join("hub.db"), "test-model", 8).unwrap()
}

fn config() -> ReinConfig {
    ReinConfig::default()
}

fn contributor(agent: &str, project: &str) -> WireContributor {
    WireContributor {
        agent: agent.into(),
        project: project.into(),
        origin: "hook".into(),
        first_seen: T1.into(),
        last_seen: T1.into(),
    }
}

fn upsert(origin_id: &str, rev: u64, content: &str) -> PushItem {
    PushItem::Upsert {
        origin_id: origin_id.into(),
        rev,
        content_hash: "not looked at".into(),
        supersedes: vec![],
        topic: "Deploy Notes".into(),
        summary: "VPN first".into(),
        content: content.into(),
        keywords: vec!["vpn".into()],
        importance: "medium".into(),
        layer: "STM".into(),
        source: "hook".into(),
        created_at: T1.into(),
        updated_at: T1.into(),
        contributors: vec![contributor("codex", "app")],
    }
}

/// `item` with one of its upsert fields changed.
fn with(mut item: PushItem, change: impl FnOnce(&mut UpsertFields<'_>)) -> PushItem {
    if let PushItem::Upsert {
        supersedes,
        topic,
        summary,
        keywords,
        importance,
        layer,
        source,
        created_at,
        updated_at,
        contributors,
        ..
    } = &mut item
    {
        change(&mut UpsertFields {
            supersedes,
            topic,
            summary,
            keywords,
            importance,
            layer,
            source,
            created_at,
            updated_at,
            contributors,
        });
    }
    item
}

struct UpsertFields<'a> {
    supersedes: &'a mut Vec<String>,
    topic: &'a mut String,
    summary: &'a mut String,
    keywords: &'a mut Vec<String>,
    importance: &'a mut String,
    layer: &'a mut String,
    source: &'a mut String,
    created_at: &'a mut String,
    updated_at: &'a mut String,
    contributors: &'a mut Vec<WireContributor>,
}

fn superseding(origin_id: &str, rev: u64, content: &str, replaced: &[&str]) -> PushItem {
    with(upsert(origin_id, rev, content), |f| {
        *f.supersedes = replaced.iter().map(|id| id.to_string()).collect()
    })
}

fn withdraw(origin_id: &str, rev: u64) -> PushItem {
    PushItem::Withdraw {
        origin_id: origin_id.into(),
        rev,
    }
}

fn forget(origin_id: &str, rev: u64) -> PushItem {
    PushItem::Forget {
        origin_id: origin_id.into(),
        rev,
    }
}

fn apply(store: &SqliteStore, device: &str, item: &PushItem) -> PushResult {
    apply_item(store, &config(), device, item)
        .expect("the item is applied")
        .result
}

/// Applies and checks the status and the echoed `rev`.
fn expect(store: &SqliteStore, device: &str, item: &PushItem, status: PushStatus) -> PushResult {
    let result = apply(store, device, item);
    let sent = match item {
        PushItem::Upsert { rev, .. }
        | PushItem::Withdraw { rev, .. }
        | PushItem::Forget { rev, .. } => *rev,
    };
    assert_eq!(result.status, status, "{result:?}");
    if status != PushStatus::Stale {
        assert_eq!(
            result.rev,
            Some(sent),
            "an answer echoes the rev it answers"
        );
    }
    assert_eq!(result.reason.is_some(), status == PushStatus::Rejected);
    result
}

fn stale(store: &SqliteStore, device: &str, item: &PushItem, recorded: u64) {
    let result = expect(store, device, item, PushStatus::Stale);
    assert_eq!(result.rev, Some(recorded), "stale carries the recorded rev");
    assert!(result.not_removed.is_empty());
}

fn rows(store: &SqliteStore, sql: &str) -> Vec<String> {
    store
        .conn()
        .prepare(sql)
        .unwrap()
        .query_map([], |row| row.get::<_, String>(0))
        .unwrap()
        .map(|row| row.unwrap())
        .collect()
}

/// Every row the ingest can write, as text (times of writing left out).
fn snapshot(store: &SqliteStore) -> Vec<String> {
    let mut out = Vec::new();
    for sql in [
        "SELECT 'u|' || device_id || '|' || origin_id || '|' || rev || '|' || state || '|'
                || quote(group_key) || '|' || quote(topic) || '|' || quote(summary) || '|'
                || quote(content) || '|' || quote(keywords) || '|' || quote(importance) || '|'
                || quote(source) || '|' || quote(created_at) || '|' || quote(updated_at)
           FROM hub_uploads ORDER BY device_id, origin_id",
        "SELECT 'c|' || device_id || '|' || origin_id || '|' || agent || '|' || project || '|'
                || origin || '|' || first_seen || '|' || last_seen
           FROM hub_upload_contributors ORDER BY 1",
        "SELECT 'g|' || group_key || '|' || memory_id FROM hub_groups ORDER BY 1",
        "SELECT 'a|' || device_id || '|' || quote(origin_id) || '|' || action || '|' || rev
           FROM hub_audit ORDER BY seq",
        "SELECT 'm|' || id || '|' || layer || '|' || topic || '|' || summary || '|' || content
                || '|' || keywords || '|' || importance || '|' || source || '|' || status || '|'
                || created_at || '|' || updated_at || '|' || access_count
           FROM memories ORDER BY id",
        "SELECT 'e|' || canonical_id || '|' || content FROM memory_evidence ORDER BY 1",
        "SELECT 'p|' || memory_id || '|' || agent || '|' || project || '|' || origin || '|'
                || first_seen || '|' || last_seen
           FROM memory_provenance ORDER BY 1",
    ] {
        out.extend(rows(store, sql));
    }
    out
}

struct UploadState {
    rev: i64,
    state: String,
    has_text: bool,
}

fn upload(store: &SqliteStore, device: &str, origin_id: &str) -> Option<UploadState> {
    store
        .conn()
        .query_row(
            "SELECT rev, state,
                    group_key IS NOT NULL OR topic IS NOT NULL OR summary IS NOT NULL
                    OR content IS NOT NULL OR keywords IS NOT NULL OR importance IS NOT NULL
                    OR source IS NOT NULL OR created_at IS NOT NULL OR updated_at IS NOT NULL
               FROM hub_uploads WHERE device_id = ?1 AND origin_id = ?2",
            [device, origin_id],
            |row| {
                Ok(UploadState {
                    rev: row.get(0)?,
                    state: row.get(1)?,
                    has_text: row.get(2)?,
                })
            },
        )
        .optional()
        .unwrap()
}

/// `(rev, state)` of an upload row; a removed row is checked to hold no
/// text and no contributors.
fn upload_is(store: &SqliteStore, device: &str, origin_id: &str) -> (i64, String) {
    let row = upload(store, device, origin_id).expect("an upload row");
    let contributors: i64 = store
        .conn()
        .query_row(
            "SELECT COUNT(*) FROM hub_upload_contributors WHERE device_id = ?1 AND origin_id = ?2",
            [device, origin_id],
            |row| row.get(0),
        )
        .unwrap();
    if row.state != "held" {
        assert!(!row.has_text, "a removed upload keeps no text column");
        assert_eq!(contributors, 0, "a removed upload keeps no contributor");
    } else {
        assert!(row.has_text);
    }
    (row.rev, row.state)
}

fn memory_ids(store: &SqliteStore) -> Vec<String> {
    rows(store, "SELECT id FROM memories ORDER BY id")
}

/// The one memory of the hub.
fn only_memory(store: &SqliteStore) -> crate::types::Memory {
    let ids = memory_ids(store);
    assert_eq!(ids.len(), 1, "{ids:?}");
    store.get(&ids[0]).unwrap()
}

fn provenance(store: &SqliteStore, id: &str) -> Vec<(String, String)> {
    store
        .provenance_for(id)
        .unwrap()
        .into_iter()
        .map(|row| (row.agent, row.project))
        .collect()
}

fn audit_rows(store: &SqliteStore) -> Vec<String> {
    rows(
        store,
        "SELECT device_id || '|' || origin_id || '|' || action || '|' || rev
           FROM hub_audit ORDER BY seq",
    )
}

fn clean(store: &SqliteStore) {
    let report = verify(store).unwrap();
    assert!(report.is_clean(), "{report:?}");
}

// ── upsert ─────────────────────────────────────────────────────────────

#[test]
fn a_first_upsert_is_stored_and_derives_one_memory() {
    let store = hub();
    let item = with(upsert("o1", 3, "  The deploy needs the VPN.\n"), |f| {
        *f.created_at = "2026-03-02T12:00:00+02:00".into();
    });
    let result = expect(&store, A, &item, PushStatus::Stored);
    assert!(result.not_removed.is_empty());
    assert_eq!(upload_is(&store, A, "o1"), (3, "held".into()));

    let memory = only_memory(&store);
    assert_eq!(memory.content, "The deploy needs the VPN.", "trimmed");
    assert_eq!(
        memory.topic,
        crate::ops::normalize_topic_name("Deploy Notes")
    );
    assert_eq!(memory.summary, "VPN first");
    assert_eq!(memory.keywords, ["vpn"]);
    assert_eq!(
        memory.layer,
        crate::types::MemoryLayer::LTM,
        "whatever the item said"
    );
    assert_eq!(memory.source, Source::Hook);
    assert_eq!(memory.status, MemoryStatus::Active);
    assert_eq!(memory.created_at.to_rfc3339(), T1, "the upload's instant");
    assert_eq!(
        provenance(&store, &memory.id),
        [("codex".into(), "app".into())]
    );
    assert_eq!(
        rows(
            &store,
            "SELECT group_key || '|' || memory_id FROM hub_groups"
        ),
        [format!(
            "{}|{}",
            derive::group_key("The deploy needs the VPN."),
            memory.id
        )]
    );
    assert_eq!(
        rows(&store, "SELECT content FROM memory_evidence"),
        ["The deploy needs the VPN."]
    );
    // Times are stored in one spelling.
    assert_eq!(
        rows(&store, "SELECT created_at FROM hub_uploads"),
        [T1.to_string()]
    );
    clean(&store);
}

#[test]
fn an_upsert_at_or_below_the_recorded_rev_is_stale_and_changes_nothing() {
    let store = hub();
    expect(
        &store,
        A,
        &upsert("o1", 5, "first text"),
        PushStatus::Stored,
    );
    let before = snapshot(&store);
    stale(&store, A, &upsert("o1", 5, "other text"), 5);
    stale(&store, A, &upsert("o1", 4, "other text"), 5);
    stale(&store, A, &withdraw("o1", 5), 5);
    stale(&store, A, &forget("o1", 1), 5);
    assert_eq!(snapshot(&store), before);
    // The rev is per device: another device's first item is not stale.
    expect(
        &store,
        B,
        &upsert("o1", 1, "first text"),
        PushStatus::Stored,
    );
}

#[test]
fn an_identical_item_replayed_is_stale_and_nothing_changes() {
    let store = hub();
    let items = [
        superseding("o2", 4, "second text", &["o1"]),
        withdraw("o3", 5),
        forget("o4", 6),
    ];
    expect(
        &store,
        A,
        &upsert("o1", 1, "first text"),
        PushStatus::Stored,
    );
    for item in &items {
        apply(&store, A, item);
    }
    let before = snapshot(&store);
    for (item, recorded) in items.iter().zip([4, 5, 6]) {
        stale(&store, A, item, recorded);
    }
    assert_eq!(snapshot(&store), before);
}

#[test]
fn the_same_fields_at_a_higher_rev_are_unchanged_and_the_rev_advances() {
    let store = hub();
    expect(
        &store,
        A,
        &upsert("o1", 1, "first text"),
        PushStatus::Stored,
    );
    let memory_before = rows(&store, "SELECT id || updated_at FROM memories");
    // The same instants in another spelling are the same fields.
    let again = with(upsert("o1", 2, "first text"), |f| {
        *f.created_at = "2026-03-02T10:00:00Z".into();
        *f.updated_at = "2026-03-02T11:00:00+01:00".into();
        *f.layer = "LTM".into();
    });
    let outcome = apply_item(&store, &config(), A, &again).unwrap();
    assert_eq!(outcome.result.status, PushStatus::Unchanged);
    assert_eq!(outcome.result.rev, Some(2));
    assert!(outcome.changed.is_empty());
    assert_eq!(upload_is(&store, A, "o1"), (2, "held".into()));
    assert_eq!(
        rows(&store, "SELECT id || updated_at FROM memories"),
        memory_before,
        "the derived row was left alone"
    );

    // Any stored field that differs makes it `stored`.
    let changes: [fn(&mut UpsertFields<'_>); 7] = [
        |f| *f.topic = "Other".into(),
        |f| *f.summary = "other".into(),
        |f| f.keywords.push("k".into()),
        |f| *f.importance = "high".into(),
        |f| *f.source = "manual".into(),
        |f| *f.updated_at = T2.into(),
        |f| f.contributors.push(contributor("claude-code", "app")),
    ];
    for (n, change) in changes.into_iter().enumerate() {
        let store = hub();
        expect(
            &store,
            A,
            &upsert("o1", 1, "first text"),
            PushStatus::Stored,
        );
        let item = with(upsert("o1", 2, "first text"), change);
        expect(&store, A, &item, PushStatus::Stored);
        assert_eq!(upload_is(&store, A, "o1").0, 2, "change {n}");
        clean(&store);
    }
}

#[test]
fn an_unchanged_upsert_still_applies_its_supersedes() {
    let store = hub();
    expect(&store, A, &upsert("old", 1, "old text"), PushStatus::Stored);
    expect(
        &store,
        A,
        &upsert("kept", 9, "kept text"),
        PushStatus::Stored,
    );
    expect(&store, A, &upsert("new", 2, "new text"), PushStatus::Stored);
    let result = expect(
        &store,
        A,
        &superseding("new", 3, "new text", &["old", "kept"]),
        PushStatus::Unchanged,
    );
    assert_eq!(result.not_removed, ["kept"]);
    assert_eq!(upload_is(&store, A, "old"), (3, "withdrawn".into()));
    assert_eq!(upload_is(&store, A, "kept"), (9, "held".into()));
    assert_eq!(memory_ids(&store).len(), 2);
    clean(&store);
}

// ── withdraw and forget ────────────────────────────────────────────────

#[test]
fn a_withdraw_removes_the_text_the_contributors_and_the_memory() {
    let store = hub();
    expect(
        &store,
        A,
        &upsert("o1", 1, "first text"),
        PushStatus::Stored,
    );
    let result = expect(&store, A, &withdraw("o1", 2), PushStatus::Removed);
    assert!(result.not_removed.is_empty());
    assert_eq!(upload_is(&store, A, "o1"), (2, "withdrawn".into()));
    assert!(memory_ids(&store).is_empty());
    assert!(rows(&store, "SELECT group_key FROM hub_groups").is_empty());
    assert!(rows(&store, "SELECT content FROM memory_evidence").is_empty());
    assert!(rows(&store, "SELECT agent FROM memory_provenance").is_empty());
    assert!(audit_rows(&store).is_empty(), "a withdraw is not audited");
    assert_eq!(
        rows(
            &store,
            "SELECT removed_at FROM hub_uploads WHERE removed_at IS NOT NULL"
        )
        .len(),
        1
    );
    // A second withdraw at a higher rev only moves the rev.
    expect(&store, A, &withdraw("o1", 3), PushStatus::Removed);
    assert_eq!(upload_is(&store, A, "o1"), (3, "withdrawn".into()));
    clean(&store);
}

#[test]
fn a_withdraw_of_an_unknown_id_leaves_a_tombstone_that_makes_a_late_upsert_stale() {
    let store = hub();
    expect(&store, A, &withdraw("o1", 5), PushStatus::Removed);
    assert_eq!(upload_is(&store, A, "o1"), (5, "withdrawn".into()));
    assert!(memory_ids(&store).is_empty());
    // Reordered delivery: the upsert the withdraw was meant for arrives late.
    stale(&store, A, &upsert("o1", 3, "late text"), 5);
    assert!(memory_ids(&store).is_empty());
    // The device holds it live again at a later rev.
    expect(
        &store,
        A,
        &upsert("o1", 6, "live again"),
        PushStatus::Stored,
    );
    assert_eq!(upload_is(&store, A, "o1"), (6, "held".into()));
    assert_eq!(only_memory(&store).content, "live again");
    assert!(audit_rows(&store).is_empty());
    clean(&store);
}

#[test]
fn a_forget_removes_like_a_withdraw_and_is_audited() {
    let store = hub();
    expect(
        &store,
        A,
        &upsert("o1", 1, "first text"),
        PushStatus::Stored,
    );
    expect(&store, A, &forget("o1", 2), PushStatus::Removed);
    assert_eq!(upload_is(&store, A, "o1"), (2, "forgotten".into()));
    assert!(memory_ids(&store).is_empty());
    assert_eq!(audit_rows(&store), ["device-a|o1|forget|2"]);

    // Of an id the hub never saw: a tombstone, audited.
    expect(&store, A, &forget("o2", 3), PushStatus::Removed);
    assert_eq!(upload_is(&store, A, "o2"), (3, "forgotten".into()));
    assert_eq!(audit_rows(&store).len(), 2);

    // A forget upgrades a withdrawn upload.
    expect(&store, A, &withdraw("o3", 4), PushStatus::Removed);
    expect(&store, A, &forget("o3", 5), PushStatus::Removed);
    assert_eq!(upload_is(&store, A, "o3"), (5, "forgotten".into()));
    assert_eq!(audit_rows(&store).last().unwrap(), "device-a|o3|forget|5");

    // A withdraw never changes `forgotten`; its rev still counts.
    expect(&store, A, &withdraw("o3", 6), PushStatus::Removed);
    assert_eq!(upload_is(&store, A, "o3"), (6, "forgotten".into()));
    assert_eq!(
        audit_rows(&store).len(),
        3,
        "the withdraw wrote no audit row"
    );
    // No audit row holds text.
    assert!(rows(
        &store,
        "SELECT sql FROM sqlite_master WHERE name = 'hub_audit' AND sql LIKE '%content%'"
    )
    .is_empty());
    clean(&store);
}

#[test]
fn an_upsert_over_a_removed_upload_is_applied_by_the_rev_rule() {
    let store = hub();
    // Over `withdrawn`: applied, not audited.
    expect(
        &store,
        A,
        &upsert("o1", 1, "first text"),
        PushStatus::Stored,
    );
    expect(&store, A, &withdraw("o1", 2), PushStatus::Removed);
    stale(&store, A, &upsert("o1", 2, "first text"), 2);
    expect(
        &store,
        A,
        &upsert("o1", 3, "first text"),
        PushStatus::Stored,
    );
    assert_eq!(upload_is(&store, A, "o1"), (3, "held".into()));
    assert!(audit_rows(&store).is_empty());

    // Over `forgotten`: applied, with an audit row of its own.
    expect(&store, A, &forget("o1", 4), PushStatus::Removed);
    stale(&store, A, &upsert("o1", 4, "first text"), 4);
    expect(
        &store,
        A,
        &upsert("o1", 5, "first text"),
        PushStatus::Stored,
    );
    assert_eq!(upload_is(&store, A, "o1"), (5, "held".into()));
    assert_eq!(
        audit_rows(&store),
        [
            "device-a|o1|forget|4",
            "device-a|o1|reupload_after_forget|5"
        ]
    );
    assert_eq!(only_memory(&store).content, "first text");
    clean(&store);
}

// ── supersedes ─────────────────────────────────────────────────────────

#[test]
fn supersedes_removes_what_is_held_below_the_rev_and_names_what_it_keeps() {
    let store = hub();
    expect(
        &store,
        A,
        &upsert("lower", 2, "lower text"),
        PushStatus::Stored,
    );
    expect(
        &store,
        A,
        &upsert("equal", 7, "equal text"),
        PushStatus::Stored,
    );
    expect(
        &store,
        A,
        &upsert("higher", 9, "higher text"),
        PushStatus::Stored,
    );
    expect(
        &store,
        A,
        &withdraw("withdrawn-low", 3),
        PushStatus::Removed,
    );
    expect(
        &store,
        A,
        &withdraw("withdrawn-high", 20),
        PushStatus::Removed,
    );
    expect(&store, A, &forget("forgotten", 4), PushStatus::Removed);
    // Another device's upload under one of the listed ids is not this
    // device's to remove.
    expect(
        &store,
        B,
        &upsert("lower", 1, "b's text"),
        PushStatus::Stored,
    );
    let audits = audit_rows(&store).len();

    let item = superseding(
        "new",
        7,
        "new text",
        &[
            "lower",
            "equal",
            "higher",
            "withdrawn-low",
            "withdrawn-high",
            "forgotten",
            "unknown",
            "new",
            "lower",
            "",
            &"x".repeat(129),
        ],
    );
    let result = expect(&store, A, &item, PushStatus::Stored);
    assert_eq!(result.not_removed, ["equal", "higher"]);

    // Held and below the rev: withdrawn at the carrying rev, text gone.
    assert_eq!(upload_is(&store, A, "lower"), (7, "withdrawn".into()));
    // Held at or above it: kept as it was.
    assert_eq!(upload_is(&store, A, "equal"), (7, "held".into()));
    assert_eq!(upload_is(&store, A, "higher"), (9, "held".into()));
    // Not held: only the rev is raised, and only upwards.
    assert_eq!(
        upload_is(&store, A, "withdrawn-low"),
        (7, "withdrawn".into())
    );
    assert_eq!(
        upload_is(&store, A, "withdrawn-high"),
        (20, "withdrawn".into())
    );
    assert_eq!(upload_is(&store, A, "forgotten"), (7, "forgotten".into()));
    // Unknown: a tombstone at the carrying rev, and it is not named.
    assert_eq!(upload_is(&store, A, "unknown"), (7, "withdrawn".into()));
    assert!(upload(&store, B, "unknown").is_none());
    // An id no item could carry gets no row.
    assert_eq!(
        rows(
            &store,
            "SELECT origin_id FROM hub_uploads
              WHERE origin_id = '' OR length(origin_id) > 128"
        ),
        Vec::<String>::new()
    );
    // Its own id in the list is ignored.
    assert_eq!(upload_is(&store, A, "new"), (7, "held".into()));
    assert_eq!(upload_is(&store, B, "lower"), (1, "held".into()));
    assert_eq!(
        audit_rows(&store).len(),
        audits,
        "a supersede is not audited"
    );

    let contents = rows(&store, "SELECT content FROM memories ORDER BY content");
    assert_eq!(
        contents,
        ["b's text", "equal text", "higher text", "new text"]
    );
    // The raised rev holds: a late upsert of a removed id is stale.
    stale(&store, A, &upsert("withdrawn-low", 6, "late"), 7);
    stale(&store, A, &upsert("lower", 7, "late"), 7);
    stale(&store, A, &upsert("unknown", 7, "late"), 7);
    clean(&store);
}

/// Reordered delivery of a replacement: the successor arrives first and
/// names an id the hub has not seen, then the replaced id's own upsert
/// arrives late (or is replayed). The successor left a tombstone for the
/// id at its own rev, so the late upsert is stale and nothing is held for
/// the replaced id.
#[test]
fn a_successor_before_the_late_upsert_of_the_id_it_replaces() {
    let store = hub();
    let result = expect(
        &store,
        A,
        &superseding("new", 7, "new text", &["old"]),
        PushStatus::Stored,
    );
    assert!(result.not_removed.is_empty());
    assert!(!upload(&store, A, "old").expect("a tombstone").has_text);
    assert_eq!(upload_is(&store, A, "old"), (7, "withdrawn".into()));
    assert!(audit_rows(&store).is_empty(), "a supersede is not audited");
    let before = snapshot(&store);
    stale(&store, A, &upsert("old", 4, "old text"), 7);
    stale(&store, A, &upsert("old", 7, "old text"), 7);
    assert_eq!(snapshot(&store), before);
    assert_eq!(only_memory(&store).content, "new text");
    // The device holds the id live again: a rev above the tombstone's.
    expect(&store, A, &upsert("old", 8, "old text"), PushStatus::Stored);
    assert_eq!(memory_ids(&store).len(), 2);
    clean(&store);

    // When the hub did hold the replaced id, the late upsert is stale.
    let store = hub();
    expect(&store, A, &upsert("old", 2, "old text"), PushStatus::Stored);
    expect(
        &store,
        A,
        &superseding("new", 7, "new text", &["old"]),
        PushStatus::Stored,
    );
    stale(&store, A, &upsert("old", 4, "old text again"), 7);
    assert_eq!(only_memory(&store).content, "new text");
    clean(&store);
}

// ── groups ─────────────────────────────────────────────────────────────

#[test]
fn two_devices_with_the_same_text_share_one_memory_until_both_withdraw() {
    let store = hub();
    let from_a = with(upsert("a1", 1, "The deploy needs the VPN."), |f| {
        *f.keywords = vec!["vpn".into(), "deploy".into()];
    });
    let from_b = with(upsert("b1", 1, " The deploy needs the VPN.  "), |f| {
        *f.contributors = vec![contributor("claude-code", "site")];
        *f.created_at = T2.into();
        *f.keywords = vec!["access".into()];
        *f.importance = "high".into();
    });
    expect(&store, A, &from_a, PushStatus::Stored);
    let id = only_memory(&store).id;
    expect(&store, B, &from_b, PushStatus::Stored);

    let memory = only_memory(&store);
    assert_eq!(memory.id, id, "the group's memory id is drawn once");
    assert_eq!(rows(&store, "SELECT group_key FROM hub_groups").len(), 1);
    assert_eq!(memory.keywords, ["access", "deploy", "vpn"]);
    assert_eq!(memory.importance, Importance::High);
    let mut who = provenance(&store, &id);
    who.sort();
    assert_eq!(
        who,
        [
            ("claude-code".to_string(), "site".to_string()),
            ("codex".to_string(), "app".to_string())
        ]
    );
    assert_eq!(rows(&store, "SELECT content FROM memory_evidence").len(), 1);
    clean(&store);

    // (No other row can refer to the shared memory through
    // `related_ids` or `superseded_by`: every writer of the two refuses on
    // a hub. `a_removed_derived_memory_leaves_no_reference_behind` covers
    // the references the concept graph and the episodes can hold.)
    expect(
        &store,
        A,
        &upsert("a2", 2, "An unrelated fact."),
        PushStatus::Stored,
    );

    // One device withdraws: the memory stays, attributed to the other.
    expect(&store, A, &withdraw("a1", 3), PushStatus::Removed);
    let memory = store.get(&id).expect("the memory stays");
    assert_eq!(memory.keywords, ["access"]);
    assert_eq!(memory.created_at.to_rfc3339(), T2);
    assert_eq!(
        provenance(&store, &id),
        [("claude-code".to_string(), "site".to_string())]
    );
    clean(&store);

    // Both withdrew: memory and group are gone.
    expect(&store, B, &forget("b1", 2), PushStatus::Removed);
    assert!(store.get(&id).is_err());
    assert_eq!(rows(&store, "SELECT group_key FROM hub_groups").len(), 1);
    assert!(rows(
        &store,
        &format!("SELECT memory_id FROM memory_provenance WHERE memory_id = '{id}'")
    )
    .is_empty());
    clean(&store);
}

#[test]
fn an_edit_moves_the_upload_to_another_group() {
    // Alone in its group: the old group is emptied and its memory removed.
    let store = hub();
    expect(
        &store,
        A,
        &upsert("o1", 1, "first text"),
        PushStatus::Stored,
    );
    let first = only_memory(&store).id;
    let outcome = apply_item(&store, &config(), A, &upsert("o1", 2, "second text")).unwrap();
    assert_eq!(outcome.result.status, PushStatus::Stored);
    let memory = only_memory(&store);
    assert_ne!(memory.id, first, "another text is another group");
    assert_eq!(memory.content, "second text");
    assert_eq!(rows(&store, "SELECT group_key FROM hub_groups").len(), 1);
    assert!(outcome.changed.contains(&ChangedMemory {
        memory_id: first,
        vector_dropped: true
    }));
    assert!(rows(&store, "SELECT content FROM memory_evidence")
        .iter()
        .all(|content| content == "second text"));
    clean(&store);

    // Shared group: it shrinks and stays.
    let store = hub();
    expect(
        &store,
        A,
        &upsert("a1", 1, "shared text"),
        PushStatus::Stored,
    );
    expect(
        &store,
        B,
        &with(upsert("b1", 1, "shared text"), |f| {
            *f.contributors = vec![contributor("claude-code", "site")]
        }),
        PushStatus::Stored,
    );
    let shared = only_memory(&store).id;
    expect(
        &store,
        A,
        &upsert("a1", 2, "a's own text"),
        PushStatus::Stored,
    );
    assert_eq!(memory_ids(&store).len(), 2);
    assert_eq!(
        provenance(&store, &shared),
        [("claude-code".to_string(), "site".to_string())]
    );
    assert_eq!(store.get(&shared).unwrap().content, "shared text");
    clean(&store);

    // An edit of everything but the text stays in the group, same id.
    expect(
        &store,
        B,
        &with(upsert("b1", 2, "shared text"), |f| {
            *f.topic = "Other".into()
        }),
        PushStatus::Stored,
    );
    assert_eq!(store.get(&shared).unwrap().topic, "other");
    clean(&store);
}

// ── validation ─────────────────────────────────────────────────────────

#[test]
fn an_item_that_fails_validation_is_rejected_and_changes_nothing() {
    use RejectReason::{Invalid, TooLarge};
    let big = |n: usize| "x".repeat(n);
    // Upserts for `o` go out at rev 2, above the rev recorded for it below.
    let upsert = |origin_id: &str, rev: u64, content: &str| {
        super::tests::upsert(origin_id, if rev == 1 { 2 } else { rev }, content)
    };
    let cases: Vec<(&str, PushItem, RejectReason)> = vec![
        ("empty origin id", upsert("", 1, "text"), Invalid),
        ("long origin id", upsert(&big(129), 1, "text"), Invalid),
        ("rev 0", upsert("o", 0, "text"), Invalid),
        (
            "rev over the ceiling",
            upsert("o", REV_CEILING + 1, "text"),
            Invalid,
        ),
        ("withdraw: empty origin id", withdraw("", 1), Invalid),
        ("withdraw: rev 0", withdraw("o", 0), Invalid),
        ("forget: long origin id", forget(&big(129), 1), Invalid),
        (
            "forget: rev over the ceiling",
            forget("o", u64::MAX),
            Invalid,
        ),
        (
            "unknown importance",
            with(upsert("o", 1, "text"), |f| *f.importance = "urgent".into()),
            Invalid,
        ),
        (
            "importance in another spelling",
            with(upsert("o", 1, "text"), |f| *f.importance = "High".into()),
            Invalid,
        ),
        (
            "source the memories table does not allow",
            with(upsert("o", 1, "text"), |f| *f.source = "hub".into()),
            Invalid,
        ),
        ("empty content", upsert("o", 1, ""), Invalid),
        ("content of whitespace", upsert("o", 1, " \n\t "), Invalid),
        (
            "created_at",
            with(upsert("o", 1, "text"), |f| {
                *f.created_at = "yesterday".into()
            }),
            Invalid,
        ),
        (
            "updated_at",
            with(upsert("o", 1, "text"), |f| {
                *f.updated_at = "2026-13-01".into()
            }),
            Invalid,
        ),
        (
            "contributor first_seen",
            with(upsert("o", 1, "text"), |f| {
                f.contributors[0].first_seen = "".into()
            }),
            Invalid,
        ),
        (
            "contributor last_seen",
            with(upsert("o", 1, "text"), |f| {
                f.contributors[0].last_seen = "1".into()
            }),
            Invalid,
        ),
        (
            "contributor agent",
            with(upsert("o", 1, "text"), |f| {
                f.contributors[0].agent = "x".repeat(257)
            }),
            Invalid,
        ),
        (
            "contributor project",
            with(upsert("o", 1, "text"), |f| {
                f.contributors[0].project = "x".repeat(257)
            }),
            Invalid,
        ),
        (
            "contributor origin",
            with(upsert("o", 1, "text"), |f| {
                f.contributors[0].origin = "x".repeat(257)
            }),
            Invalid,
        ),
        ("content", upsert("o", 1, &big(256 * 1024 + 1)), TooLarge),
        (
            "topic",
            with(upsert("o", 1, "text"), |f| {
                *f.topic = "x".repeat(64 * 1024 + 1)
            }),
            TooLarge,
        ),
        (
            "summary",
            with(upsert("o", 1, "text"), |f| {
                *f.summary = "x".repeat(64 * 1024 + 1)
            }),
            TooLarge,
        ),
        (
            "keyword",
            with(upsert("o", 1, "text"), |f| f.keywords.push("x".repeat(257))),
            TooLarge,
        ),
    ];
    let store = hub();
    expect(
        &store,
        A,
        &super::tests::upsert("o", 1, "held text"),
        PushStatus::Stored,
    );
    let before = snapshot(&store);
    for (name, item, reason) in cases {
        let outcome = apply_item(&store, &config(), A, &item).unwrap();
        assert_eq!(outcome.result.status, PushStatus::Rejected, "{name}");
        assert_eq!(outcome.result.reason, Some(reason), "{name}");
        assert!(outcome.result.not_removed.is_empty(), "{name}");
        assert!(outcome.changed.is_empty(), "{name}");
        assert_eq!(snapshot(&store), before, "{name}");
    }

    // The limits themselves are accepted.
    let at_the_limits = with(upsert(&big(128), REV_CEILING, &big(256 * 1024)), |f| {
        *f.topic = "x".repeat(64 * 1024);
        *f.summary = "x".repeat(64 * 1024);
        *f.keywords = vec!["x".repeat(256)];
        f.contributors[0].agent = "x".repeat(256);
        f.contributors[0].project = "x".repeat(256);
        f.contributors[0].origin = "x".repeat(256);
    });
    expect(&store, A, &at_the_limits, PushStatus::Stored);
    for source in ["manual", "hook", "migration", "supermemory", "proxy"] {
        let item = with(upsert(source, 5, source), |f| *f.source = source.into());
        expect(&store, A, &item, PushStatus::Stored);
    }
    clean(&store);
}

/// What a device can send at most in one item goes through: the largest
/// content it holds, and far more contributors, `supersedes` and keywords
/// than the old count caps allowed.
#[test]
fn a_device_maximal_item_is_accepted() {
    let store = hub();
    let item = with(upsert("o1", 9, &"x".repeat(100_000)), |f| {
        *f.contributors = (0..300)
            .map(|n| contributor(&format!("agent-{n}"), &format!("project-{n}")))
            .collect();
        *f.supersedes = (0..2000)
            .map(|n| format!("01HZZZZZZZZZZZZZZZZZZZ{n:04}"))
            .collect();
        *f.keywords = (0..200).map(|n| format!("keyword-{n}")).collect();
    });
    assert!(serde_json::to_vec(&item).unwrap().len() < crate::hub::push::MAX_REQUEST_BYTES);
    let result = expect(&store, A, &item, PushStatus::Stored);
    assert!(result.not_removed.is_empty());
    let memory = only_memory(&store);
    assert_eq!(memory.content.len(), 100_000);
    assert_eq!(memory.keywords.len(), 200);
    assert_eq!(store.provenance_for(&memory.id).unwrap().len(), 300);
    // The item's own row, and a tombstone for each id it replaces.
    assert_eq!(
        rows(&store, "SELECT state FROM hub_uploads WHERE state = 'held'").len(),
        1
    );
    assert_eq!(
        rows(
            &store,
            "SELECT state FROM hub_uploads WHERE state = 'withdrawn'"
        )
        .len(),
        2000
    );
    clean(&store);
}

#[test]
fn contributors_are_stored_as_sent_and_duplicates_within_an_item_are_one() {
    let store = hub();
    let item = with(upsert("o1", 1, "first text"), |f| {
        *f.contributors = vec![
            WireContributor {
                first_seen: T2.into(),
                last_seen: T2.into(),
                ..contributor("Codex-CLI:run-7", "app")
            },
            WireContributor {
                first_seen: "2026-03-01T10:00:00Z".into(),
                last_seen: T1.into(),
                ..contributor("Codex-CLI:run-7", "app")
            },
            WireContributor {
                origin: "something-new".into(),
                ..contributor("", "")
            },
        ];
    });
    expect(&store, A, &item, PushStatus::Stored);
    let memory = only_memory(&store);
    assert_eq!(
        rows(
            &store,
            "SELECT agent || '|' || project || '|' || origin || '|' || first_seen || '|'
                    || last_seen FROM memory_provenance ORDER BY 1"
        ),
        [
            format!("Codex-CLI:run-7|app|hook|2026-03-01T10:00:00+00:00|{T2}"),
            format!("||something-new|{T1}|{T1}"),
        ],
        "labels are not collapsed, the times of one key are merged"
    );
    // The same set in another order and spelling is unchanged.
    let again = with(upsert("o1", 2, "first text"), |f| {
        *f.contributors = vec![
            WireContributor {
                origin: "something-new".into(),
                ..contributor("", "")
            },
            WireContributor {
                first_seen: "2026-03-01T10:00:00+00:00".into(),
                last_seen: T2.into(),
                ..contributor("Codex-CLI:run-7", "app")
            },
        ];
    });
    expect(&store, A, &again, PushStatus::Unchanged);
    assert_eq!(only_memory(&store).id, memory.id);
    clean(&store);
}

// ── the derived row ────────────────────────────────────────────────────

#[test]
fn a_replaced_row_leaves_no_old_text_in_its_evidence_and_is_never_an_update() {
    for foreign_keys in ["ON", "OFF"] {
        replaced_row_leaves_no_old_text(foreign_keys);
    }
}

/// With `foreign_keys` off nothing cascades from the deleted row: the
/// replace path removes the old evidence itself.
fn replaced_row_leaves_no_old_text(foreign_keys: &str) {
    let store = hub();
    store
        .conn()
        .execute_batch(&format!("PRAGMA foreign_keys = {foreign_keys}"))
        .unwrap();
    expect(
        &store,
        A,
        &upsert("a1", 1, "shared text"),
        PushStatus::Stored,
    );
    let id = only_memory(&store).id;
    // B's upload was created earlier, so it leads: summary and topic change.
    let from_b = with(upsert("b1", 1, "shared text"), |f| {
        *f.created_at = "2026-01-01T00:00:00Z".into();
        *f.summary = "B's summary".into();
        *f.topic = "B topic".into();
    });
    expect(&store, B, &from_b, PushStatus::Stored);
    let memory = store.get(&id).unwrap();
    assert_eq!(memory.summary, "B's summary");
    assert_eq!(memory.status, MemoryStatus::Active, "replaced, not updated");
    assert_eq!(
        rows(
            &store,
            "SELECT canonical_id || '|' || memory_id || '|' || source_topic || '|' || summary
                    || '|' || content FROM memory_evidence"
        ),
        [format!("{id}|{id}|b-topic|B's summary|shared text")]
    );
    assert_eq!(memory.support_count, 1);
    assert_eq!(memory.merge_count, 0);
    // A's summary and topic survive in A's own upload record and nowhere
    // in what is derived.
    for sql in [
        "SELECT CAST(COUNT(*) AS TEXT) FROM memory_evidence
          WHERE summary LIKE '%VPN first%' OR source_topic LIKE '%deploy-notes%'",
        "SELECT CAST(COUNT(*) AS TEXT) FROM memories
          WHERE summary LIKE '%VPN first%' OR topic LIKE '%deploy-notes%'",
        "SELECT CAST(COUNT(*) AS TEXT) FROM memories_fts WHERE memories_fts MATCH '\"VPN first\"'",
    ] {
        assert_eq!(rows(&store, sql), ["0"], "{sql}");
    }
    assert_eq!(
        rows(
            &store,
            "SELECT summary FROM hub_uploads WHERE device_id = 'device-a'"
        ),
        ["VPN first"]
    );
    clean(&store);
}

fn vector(n: f32) -> Vec<f32> {
    let mut v = vec![0.0; 8];
    v[0] = n;
    v[1] = 1.0;
    v
}

fn has_vector(store: &SqliteStore, id: &str) -> bool {
    crate::store::vec::get_embedding(store.conn(), id)
        .unwrap()
        .is_some()
}

fn in_hnsw(dir: &tempfile::TempDir, id: &str) -> bool {
    crate::store::hnsw::HnswIndex::open(&dir.path().join("hub"), 8)
        .unwrap()
        .contains(id)
}

fn tantivy_hits(dir: &tempfile::TempDir, query: &str) -> Vec<String> {
    let index =
        crate::store::tantivy_fts::TantivyFts::open_existing(&dir.path().join("hub.tantivy"))
            .unwrap();
    index
        .search(query, None, 10)
        .unwrap()
        .into_iter()
        .map(|(id, _)| id)
        .collect()
}

fn push(store: &SqliteStore, device: &str, items: Vec<PushItem>) -> PushResponse {
    receive(
        store,
        &config(),
        device,
        &PushRequest {
            protocol: HUB_PROTOCOL_VERSION,
            items,
        },
    )
    .unwrap()
}

/// A membership change that leaves topic, summary and content as they
/// were keeps the vector row, the HNSW entry and the access columns; a
/// change of the lead's topic drops the vector and starts them fresh.
#[test]
fn the_vector_survives_a_membership_change_and_goes_when_the_embedded_text_changes() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    push(&store, A, vec![upsert("a1", 1, "shared text")]);
    let id = only_memory(&store).id;
    crate::store::vec::insert_embedding(store.conn(), &id, &vector(0.5)).unwrap();
    store.update_hnsw_for_vec_dedup(&id, &vector(0.5));
    store.record_access(&id).unwrap();
    store
        .conn()
        .execute(
            "UPDATE memories SET strength = 0.25, last_accessed = '2026-04-01T00:00:00+00:00'
              WHERE id = ?1",
            [&id],
        )
        .unwrap();
    assert!(in_hnsw(&dir, &id));

    // B joins with a later upload: A still leads, the keywords and the
    // provenance change, the embedded text does not.
    let joins = with(upsert("b1", 1, "shared text"), |f| {
        *f.created_at = T2.into();
        *f.keywords = vec!["extra".into()];
        *f.contributors = vec![contributor("claude-code", "site")];
    });
    let outcome = apply_request(
        &store,
        &config(),
        B,
        &PushRequest {
            protocol: HUB_PROTOCOL_VERSION,
            items: vec![joins],
        },
    )
    .unwrap();
    assert_eq!(
        outcome.changed.get(&id),
        Some(&false),
        "the vector was kept"
    );
    refresh_indexes(&store, &outcome.changed);
    let memory = store.get(&id).unwrap();
    assert_eq!(memory.keywords, ["extra", "vpn"], "the row was replaced");
    assert!(has_vector(&store, &id));
    assert!(in_hnsw(&dir, &id));
    assert_eq!(memory.access_count, 1);
    assert!((memory.strength - 0.25).abs() < 1e-6);
    assert_eq!(
        memory.last_accessed.to_rfc3339(),
        "2026-04-01T00:00:00+00:00"
    );

    // B leaves again: still the same embedded text.
    push(&store, B, vec![withdraw("b1", 2)]);
    assert!(has_vector(&store, &id));
    assert!(in_hnsw(&dir, &id));
    assert_eq!(store.get(&id).unwrap().access_count, 1);

    // B returns with an earlier upload and another topic: it leads now.
    let leads = with(upsert("b1", 3, "shared text"), |f| {
        *f.created_at = "2026-01-01T00:00:00Z".into();
        *f.topic = "Other Topic".into();
    });
    push(&store, B, vec![leads]);
    let memory = store.get(&id).unwrap();
    assert_eq!(memory.topic, "other-topic");
    assert!(!has_vector(&store, &id), "the vector row was dropped");
    assert!(!in_hnsw(&dir, &id), "and the HNSW entry with it");
    assert_eq!(memory.access_count, 0);
    assert!((memory.strength - 1.0).abs() < 1e-6);
    assert_eq!(
        rows(
            &store,
            "SELECT needs_vec_dedup FROM memories WHERE needs_vec_dedup != 0"
        )
        .len(),
        0,
        "hub code never flags a row for the vec_dedup stage"
    );
    clean(&store);
}

/// Tantivy follows what the request left in the database: the new text is
/// found, the text of a replaced or removed row is not.
#[test]
fn tantivy_is_refreshed_once_after_the_request() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    let response = push(
        &store,
        A,
        vec![
            upsert("o1", 1, "zebra crossing rules"),
            upsert("o2", 2, "walrus feeding times"),
        ],
    );
    assert_eq!(response.results.len(), 2);
    let ids = memory_ids(&store);
    assert_eq!(tantivy_hits(&dir, "zebra").len(), 1);
    assert_eq!(tantivy_hits(&dir, "walrus").len(), 1);

    // Same group key is impossible after an edit: o1 moves, o2 is removed.
    push(
        &store,
        A,
        vec![upsert("o1", 3, "giraffe crossing rules"), forget("o2", 4)],
    );
    assert!(tantivy_hits(&dir, "zebra").is_empty());
    assert!(tantivy_hits(&dir, "walrus").is_empty());
    let hits = tantivy_hits(&dir, "giraffe");
    assert_eq!(hits, memory_ids(&store));
    assert!(!ids.contains(&hits[0]));

    // A replacement in place (the summary changes) is indexed again.
    push(
        &store,
        A,
        vec![with(upsert("o1", 5, "giraffe crossing rules"), |f| {
            *f.summary = "okapi".into()
        })],
    );
    assert_eq!(tantivy_hits(&dir, "okapi"), hits);
}

/// A first upload of 500 items and an edit of all of them, on a file
/// database with its side indexes: every item is answered and the indexes
/// hold the edit. (What a request costs as the hub grows is pinned by
/// `an_edit_costs_no_more_on_a_hub_that_holds_5000_memories`, in work done
/// and not in seconds.)
#[test]
fn a_request_of_500_items_is_applied_and_indexed() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    for (rev, tail) in [(1, "walrus"), (1000, "giraffe")] {
        let response = push(&store, A, numbered_facts(rev, tail));
        assert_eq!(response.results.len(), 500);
        assert!(response
            .results
            .iter()
            .all(|result| result.status == PushStatus::Stored));
    }
    assert_eq!(memory_ids(&store).len(), 500);
    assert_eq!(tantivy_hits(&dir, "giraffe").len(), 10);
    assert!(tantivy_hits(&dir, "walrus").is_empty());
    clean(&store);
}

/// 500 upserts `o0`..`o499` with revs from `rev`, each with its own text.
fn numbered_facts(rev: u64, tail: &str) -> Vec<PushItem> {
    (0..500u64)
        .map(|n| {
            upsert(
                &format!("o{n}"),
                rev + n,
                &format!("fact number {n} {tail}"),
            )
        })
        .collect()
}

/// Counts the work SQLite does on a connection: one tick per 100 virtual
/// machine instructions, from `sqlite3_progress_handler`. A full scan of a
/// table, or of the full-text table from a trigger, runs instructions for
/// every row it passes, so this grows with the table where wall time only
/// suggests it.
struct WorkCounter<'a> {
    conn: &'a rusqlite::Connection,
    ticks: Box<std::sync::atomic::AtomicU64>,
}

impl<'a> WorkCounter<'a> {
    fn start(conn: &'a rusqlite::Connection) -> Self {
        unsafe extern "C" fn tick(counter: *mut std::ffi::c_void) -> std::ffi::c_int {
            // SAFETY: `counter` is the boxed counter of the `WorkCounter`
            // that installed this handler and removes it when dropped.
            let counter = unsafe { &*(counter as *const std::sync::atomic::AtomicU64) };
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            0
        }
        let ticks = Box::new(std::sync::atomic::AtomicU64::new(0));
        // SAFETY: the handle is this connection's, used on this thread; the
        // counter outlives the handler, which `drop` removes.
        unsafe {
            rusqlite::ffi::sqlite3_progress_handler(
                conn.handle(),
                100,
                Some(tick),
                &*ticks as *const std::sync::atomic::AtomicU64 as *mut std::ffi::c_void,
            );
        }
        Self { conn, ticks }
    }

    fn ticks(&self) -> u64 {
        self.ticks.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for WorkCounter<'_> {
    fn drop(&mut self) {
        // SAFETY: as in `start`; this takes the handler off again.
        unsafe {
            rusqlite::ffi::sqlite3_progress_handler(
                self.conn.handle(),
                0,
                None,
                std::ptr::null_mut(),
            );
        }
    }
}

/// The work of applying an edit of 500 uploads (each moves to a new group:
/// one memory removed, one created) on a hub that holds `preloaded` other
/// memories.
fn work_of_an_edit(preloaded: u64) -> u64 {
    let store = hub();
    let mut next = 0u64;
    while next < preloaded {
        let items: Vec<PushItem> = (next..next + 500)
            .map(|n| {
                upsert(
                    &format!("p{n}"),
                    n + 1,
                    &format!("preloaded fact {n} zebra"),
                )
            })
            .collect();
        assert_eq!(push(&store, B, items).results.len(), 500);
        next += 500;
    }
    assert_eq!(
        push(&store, A, numbered_facts(1, "walrus")).results.len(),
        500
    );
    let counter = WorkCounter::start(store.conn());
    let outcome = apply_request(
        &store,
        &config(),
        A,
        &request(numbered_facts(1000, "giraffe")),
    )
    .unwrap();
    let work = counter.ticks();
    drop(counter);
    assert_eq!(outcome.response.results.len(), 500);
    assert_eq!(outcome.changed.len(), 1000, "500 removed and 500 created");
    assert_eq!(memory_ids(&store).len() as u64, preloaded + 500);
    clean(&store);
    work
}

/// Replacing or removing a derived memory scans no table. An edit of
/// 500 uploads does about the same work on a hub that holds 5 000 other
/// memories as on one that holds none; with a scan of `memories` or of the
/// full-text table per removed row it does several times more.
#[test]
fn an_edit_costs_no_more_on_a_hub_that_holds_5000_memories() {
    let small = work_of_an_edit(0);
    let large = work_of_an_edit(5000);
    assert!(small > 0, "the counter counted");
    assert!(
        large * 10 <= small * 13,
        "an edit of 500 uploads: {small} ticks on an empty hub, {large} with 5000 memories"
    );
}

/// The SQLite work of one whole request as the HTTP handler runs it (its
/// items, the index work after them and the look at what is left
/// recorded), on a hub on a file that holds `preloaded` other memories.
fn work_of_a_whole_request(preloaded: u64) -> u64 {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    let mut next = 0u64;
    while next < preloaded {
        let items: Vec<PushItem> = (next..next + 500)
            .map(|n| {
                upsert(
                    &format!("p{n}"),
                    n + 1,
                    &format!("preloaded fact {n} zebra"),
                )
            })
            .collect();
        assert_eq!(push(&store, B, items).results.len(), 500);
        next += 500;
    }
    let first: Vec<PushItem> = (0..20u64)
        .map(|n| upsert(&format!("a{n}"), n + 1, &format!("walrus fact {n}")))
        .collect();
    assert_eq!(push(&store, A, first).results.len(), 20);
    // An edit of each, and a forget of the last.
    let mut edit: Vec<PushItem> = (0..19u64)
        .map(|n| upsert(&format!("a{n}"), n + 100, &format!("giraffe fact {n}")))
        .collect();
    edit.push(forget("a19", 200));
    let counter = WorkCounter::start(store.conn());
    let received = receive_answering_first(&store, &config(), A, &request(edit)).unwrap();
    let work = counter.ticks();
    drop(counter);
    assert_eq!(received.response.results.len(), 20);
    assert_eq!(received.left.reindex_pending, 0);
    assert!(received.left.scrub_pending, "left for after the answer");
    assert_eq!(memory_ids(&store).len() as u64, preloaded + 19);
    work
}

/// What a request costs in the database does not grow with the hub: the
/// same request does about the same SQLite work, from its first item to
/// its answer, on a hub that holds 5 000 other memories as on one that
/// holds none. Counted in steps of SQLite's virtual machine, not in time.
/// (The work in the Tantivy and HNSW files is not counted by this; the
/// index is written through one writer and one commit per request.)
#[test]
fn a_whole_request_costs_no_more_in_the_database_on_a_hub_that_holds_5000_memories() {
    let small = work_of_a_whole_request(0);
    let large = work_of_a_whole_request(5000);
    assert!(small > 0, "the counter counted");
    assert!(
        large * 10 <= small * 13,
        "a request of 20 items: {small} ticks on an empty hub, {large} with 5000 memories"
    );
}

/// A failure in the side indexes never fails the answer.
#[test]
fn an_unusable_index_directory_does_not_fail_the_answer() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    // A file where the Tantivy directory would be.
    std::fs::write(dir.path().join("hub.tantivy"), b"not a directory").unwrap();
    let response = push(&store, A, vec![upsert("o1", 1, "first text")]);
    assert_eq!(response.results[0].status, PushStatus::Stored);
    assert_eq!(only_memory(&store).content, "first text");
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
    // See `push::tests::info_and_warn_lines_carry_no_url_token_or_memory_text`
    // for why a second dispatcher exists while this one is used.
    let _second = tracing::Dispatch::new(tracing_subscriber::registry());
    let value = tracing::dispatcher::with_default(&capture, body);
    let log = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
    (value, log)
}

/// What the index refresh logs at INFO and above when the side indexes
/// cannot be used names no memory id, no path and no error text: a fixed
/// line per index, and the index is marked for a rebuild.
#[test]
fn a_failing_index_refresh_logs_no_id_path_or_error_text() {
    let faults: [(&str, fn(&std::path::Path)); 4] = [
        ("tantivy: a file where the directory would be", |dir| {
            std::fs::write(dir.join("hub.tantivy"), b"not a directory").unwrap();
        }),
        ("tantivy: damaged meta.json", |dir| {
            let index = dir.join("hub.tantivy");
            std::fs::create_dir_all(&index).unwrap();
            std::fs::write(index.join(".tokenizer_v2"), b"jieba").unwrap();
            std::fs::write(index.join("meta.json"), b"{ not json").unwrap();
        }),
        ("tantivy: an index without the tokenizer marker", |dir| {
            let index = dir.join("hub.tantivy");
            std::fs::create_dir_all(index.join("meta.json")).unwrap();
            std::fs::create_dir_all(index.join("stuck/inner")).unwrap();
        }),
        ("hnsw: a damaged index file", |dir| {
            std::fs::write(dir.join("hub.usearch"), b"not an index").unwrap();
        }),
    ];
    let mut leaks: Vec<String> = Vec::new();
    for (name, fault) in faults {
        let dir = tempfile::TempDir::new().unwrap();
        let store = file_hub(&dir);
        fault(dir.path());
        let (ids, log) = logged(|| {
            let response = push(&store, A, vec![upsert("o1", 1, "first text")]);
            assert_eq!(response.results[0].status, PushStatus::Stored, "{name}");
            let mut ids = memory_ids(&store);
            // The memory goes: its HNSW entry has to be taken out.
            let response = push(&store, A, vec![withdraw("o1", 2)]);
            assert_eq!(response.results[0].status, PushStatus::Removed, "{name}");
            ids.extend(memory_ids(&store));
            ids
        });
        assert_eq!(ids.len(), 1, "{name}");
        assert!(
            log.contains("WARN"),
            "{name}: the failure is reported: {log}"
        );
        let path = dir.path().to_string_lossy().into_owned();
        let dir_name = dir
            .path()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        for secret in [
            ids[0].as_str(),
            path.as_str(),
            dir_name.as_str(),
            "hub.tantivy",
            "hub.usearch",
            "meta.json",
            "first text",
            "os error",
            "error=",
            "failed:",
        ] {
            if log.contains(secret) {
                leaks.push(format!("{name}: {secret:?} in: {log}"));
            }
        }
    }
    assert!(leaks.is_empty(), "{leaks:#?}");
}

// ── requests ───────────────────────────────────────────────────────────

fn statuses(response: &PushResponse) -> Vec<(String, PushStatus)> {
    response
        .results
        .iter()
        .map(|result| (result.origin_id.clone(), result.status))
        .collect()
}

#[test]
fn a_poison_item_is_rejected_and_the_items_after_it_are_applied() {
    let store = hub();
    let response = push(
        &store,
        A,
        vec![
            upsert("before", 1, "before text"),
            with(upsert("bad-source", 2, "text"), |f| {
                *f.source = "nowhere".into()
            }),
            with(upsert("bad-time", 3, "text"), |f| {
                *f.created_at = "soon".into()
            }),
            withdraw("", 4),
            upsert("after", 5, "after text"),
            withdraw("before", 6),
        ],
    );
    assert_eq!(response.protocol, HUB_PROTOCOL_VERSION);
    assert_eq!(
        statuses(&response),
        [
            ("before".to_string(), PushStatus::Stored),
            ("bad-source".to_string(), PushStatus::Rejected),
            ("bad-time".to_string(), PushStatus::Rejected),
            (String::new(), PushStatus::Rejected),
            ("after".to_string(), PushStatus::Stored),
            ("before".to_string(), PushStatus::Removed),
        ]
    );
    assert_eq!(only_memory(&store).content, "after text");
    assert!(upload(&store, A, "bad-source").is_none());
    clean(&store);
}

/// An item whose transaction fails gets no result, leaves nothing behind
/// (the upload record is rolled back with the memory it could not derive)
/// and does not stop the items after it.
#[test]
fn a_failing_item_gets_no_result_and_rolls_back_as_a_whole() {
    let store = hub();
    store
        .conn()
        .execute_batch(
            "CREATE TRIGGER fail_one BEFORE INSERT ON memories
             WHEN new.content = 'cannot be stored'
             BEGIN SELECT RAISE(ABORT, 'injected failure'); END;",
        )
        .unwrap();
    expect(&store, A, &upsert("old", 1, "old text"), PushStatus::Stored);
    let outcome = apply_request(
        &store,
        &config(),
        A,
        &PushRequest {
            protocol: HUB_PROTOCOL_VERSION,
            items: vec![
                upsert("first", 2, "first text"),
                superseding("failing", 3, "cannot be stored", &["old"]),
                upsert("last", 4, "last text"),
            ],
        },
    )
    .unwrap();
    assert_eq!(
        statuses(&outcome.response),
        [
            ("first".to_string(), PushStatus::Stored),
            ("last".to_string(), PushStatus::Stored)
        ]
    );
    assert_eq!(outcome.failed, 1);
    assert!(
        upload(&store, A, "failing").is_none(),
        "the truth was rolled back"
    );
    assert_eq!(
        upload_is(&store, A, "old"),
        (1, "held".into()),
        "and so was the removal the item carried"
    );
    assert!(store.conn().is_autocommit());
    assert_eq!(memory_ids(&store).len(), 3);
    clean(&store);

    // The device sends it again later: nothing was recorded against it.
    store.conn().execute_batch("DROP TRIGGER fail_one").unwrap();
    expect(
        &store,
        A,
        &superseding("failing", 3, "cannot be stored", &["old"]),
        PushStatus::Stored,
    );
    clean(&store);
}

#[test]
fn a_request_in_another_protocol_or_on_a_database_that_is_no_hub_applies_nothing() {
    let store = hub();
    let request = PushRequest {
        protocol: HUB_PROTOCOL_VERSION + 1,
        items: vec![upsert("o1", 1, "first text")],
    };
    let error = apply_request(&store, &config(), A, &request).unwrap_err();
    assert_eq!(error.kind(), OpsErrorKind::BadRequest);
    assert!(error.to_string().contains(UNSUPPORTED_PROTOCOL));
    assert!(upload(&store, A, "o1").is_none());

    // An ordinary database must not become a hub by being pushed to.
    let ordinary = SqliteStore::in_memory().unwrap();
    let request = PushRequest {
        protocol: HUB_PROTOCOL_VERSION,
        items: vec![upsert("o1", 1, "first text"), withdraw("o2", 2)],
    };
    for error in [
        apply_request(&ordinary, &config(), A, &request).unwrap_err(),
        apply_item(&ordinary, &config(), A, &request.items[0]).unwrap_err(),
        apply_item(&ordinary, &config(), A, &request.items[1]).unwrap_err(),
    ] {
        assert!(error.to_string().contains(NOT_A_HUB), "{error}");
    }
    assert!(rows(&ordinary, "SELECT origin_id FROM hub_uploads").is_empty());
    assert!(!crate::hub::server::is_hub(ordinary.conn()).unwrap());
    ordinary
        .store(crate::hub::tests::memory(
            "t",
            "an ordinary write still works",
            crate::types::MemoryLayer::LTM,
        ))
        .unwrap();
}

/// The ordinary write paths stay closed on a hub that received uploads:
/// the replace path is the only one that reaches a derived row.
#[test]
fn a_derived_memory_cannot_be_written_through_the_ordinary_paths() {
    let store = hub();
    expect(
        &store,
        A,
        &upsert("o1", 1, "first text"),
        PushStatus::Stored,
    );
    let mut memory = only_memory(&store);
    memory.content = "rewritten".into();
    for error in [
        store.update(&memory).unwrap_err(),
        store.delete(&memory.id).unwrap_err(),
    ] {
        assert!(crate::hub::server::is_write_refusal(&error), "{error}");
    }
    // And the replace path refuses to run outside a transaction.
    let derived = derive_group(store.conn(), &derive::group_key("first text"))
        .unwrap()
        .unwrap();
    assert!(store
        .replace_derived_memory(&memory.id, &derived, 0.1, Utc::now())
        .is_err());
    assert!(store.remove_derived_memory(&memory.id).is_err());
    assert_eq!(only_memory(&store).content, "first text");
}

// ── verify ─────────────────────────────────────────────────────────────

#[test]
fn verify_reports_every_way_a_memory_can_differ_from_its_uploads() {
    let store = hub();
    for (n, text) in ["one", "two", "three", "four"].iter().enumerate() {
        expect(
            &store,
            A,
            &upsert(text, n as u64 + 1, text),
            PushStatus::Stored,
        );
    }
    clean(&store);
    assert_eq!(verify(&store).unwrap().groups, 4);
    let id_of = |text: &str| -> String {
        store
            .conn()
            .query_row(
                "SELECT id FROM memories WHERE content = ?1",
                [text],
                |row| row.get(0),
            )
            .unwrap()
    };
    let (one, two, three) = (id_of("one"), id_of("two"), id_of("three"));
    let conn = store.conn();
    conn.execute(
        "UPDATE memories SET keywords = '[\"x\"]' WHERE id = ?1",
        [&one],
    )
    .unwrap();
    conn.execute_batch("PRAGMA foreign_keys = OFF").unwrap();
    conn.execute("DELETE FROM memories WHERE id = ?1", [&two])
        .unwrap();
    conn.execute("DELETE FROM hub_groups WHERE memory_id = ?1", [&three])
        .unwrap();
    conn.execute(
        "INSERT INTO hub_groups (group_key, memory_id) VALUES ('no-upload', 'no-memory')",
        [],
    )
    .unwrap();
    conn.execute(
        "UPDATE hub_uploads SET created_at = 'damaged' WHERE origin_id = 'four'",
        [],
    )
    .unwrap();

    let report = verify(&store).unwrap();
    let mut kinds: Vec<(DifferenceKind, Option<String>)> = report
        .differences
        .iter()
        .map(|difference| (difference.kind, difference.memory_id.clone()))
        .collect();
    kinds.sort_by_key(|(kind, _)| format!("{kind:?}"));
    assert_eq!(
        kinds,
        [
            (DifferenceKind::Differs, Some(one)),
            (DifferenceKind::EmptyGroup, Some("no-memory".to_string())),
            (DifferenceKind::MissingRow, Some(two)),
            (DifferenceKind::NoGroupRow, None),
            (DifferenceKind::Underivable, Some(id_of("four"))),
        ]
    );
    assert_eq!(report.memories_without_group, [three]);
    assert!(!report.is_clean());
    assert!(store.conn().is_autocommit());

    // Each derived field and the provenance set are compared.
    for change in [
        "UPDATE memories SET topic = 'x'",
        "UPDATE memories SET summary = 'x'",
        "UPDATE memories SET content = 'x'",
        "UPDATE memories SET importance = 'critical'",
        "UPDATE memories SET source = 'manual'",
        "UPDATE memories SET layer = 'STM'",
        "UPDATE memories SET created_at = '2020-01-01T00:00:00+00:00'",
        "UPDATE memory_provenance SET last_seen = '2030-01-01T00:00:00+00:00'",
        "UPDATE memory_provenance SET agent = 'someone'",
        "DELETE FROM memory_provenance",
    ] {
        let store = hub();
        expect(
            &store,
            A,
            &upsert("o1", 1, "first text"),
            PushStatus::Stored,
        );
        store.conn().execute(change, []).unwrap();
        let report = verify(&store).unwrap();
        assert_eq!(report.differences.len(), 1, "{change}");
        assert_eq!(
            report.differences[0].kind,
            DifferenceKind::Differs,
            "{change}"
        );
        // The next item that touches the group puts the row right.
        expect(
            &store,
            B,
            &with(upsert("b1", 1, "first text"), |f| *f.created_at = T2.into()),
            PushStatus::Stored,
        );
        expect(&store, B, &withdraw("b1", 2), PushStatus::Removed);
        clean(&store);
    }
    // What a hub may change is not a difference.
    let store = hub();
    expect(
        &store,
        A,
        &upsert("o1", 1, "first text"),
        PushStatus::Stored,
    );
    store
        .conn()
        .execute(
            "UPDATE memories SET strength = 0.1, access_count = 9, tier = 'cold',
                    last_accessed = '2020-01-01T00:00:00+00:00', needs_vec_dedup = 1",
            [],
        )
        .unwrap();
    clean(&store);
}

// ── concurrency ────────────────────────────────────────────────────────

/// Two devices push the same fifty texts at the same time, each over its
/// own connection. Every item is answered, and afterwards every group's
/// memory is what its two uploads derive to.
#[test]
fn two_connections_pushing_the_same_texts_leave_every_group_derived() {
    let dir = tempfile::TempDir::new().unwrap();
    drop(file_hub(&dir));
    let path = dir.path().join("hub.db");
    let start = std::sync::Arc::new(std::sync::Barrier::new(2));
    let threads: Vec<_> = [A, B]
        .into_iter()
        .map(|device| {
            let path = path.clone();
            let start = start.clone();
            std::thread::spawn(move || {
                let store = SqliteStore::new(&path, "test-model", 8).unwrap();
                start.wait();
                let mut stored = 0;
                // Five requests of ten, so the two interleave.
                for batch in 0..5u64 {
                    let items = (0..10u64)
                        .map(|n| {
                            let n = batch * 10 + n;
                            with(
                                upsert(&format!("{device}-{n}"), n + 1, &format!("fact {n}")),
                                |f| {
                                    *f.contributors = vec![contributor(device, "app")];
                                    *f.keywords = vec![device.to_string()];
                                },
                            )
                        })
                        .collect();
                    let response = push(&store, device, items);
                    stored += response
                        .results
                        .iter()
                        .filter(|result| result.status == PushStatus::Stored)
                        .count();
                }
                stored
            })
        })
        .collect();
    for thread in threads {
        assert_eq!(thread.join().unwrap(), 50, "every item was answered");
    }

    let store = open(&dir);
    let report = verify(&store).unwrap();
    assert!(report.is_clean(), "{report:?}");
    assert_eq!(report.groups, 50);
    assert_eq!(memory_ids(&store).len(), 50);
    assert_eq!(
        rows(
            &store,
            "SELECT memory_id FROM memory_provenance GROUP BY memory_id HAVING COUNT(*) = 2"
        )
        .len(),
        50,
        "each memory is attributed to both devices"
    );
    assert_eq!(
        rows(&store, "SELECT content FROM memory_evidence").len(),
        50
    );
}

/// What a reader on another connection finds wrong between the upload
/// records and the memories derived from them, in ONE statement, so in one
/// snapshot: held uploads whose group has no memory, memories no held
/// upload stands behind, and contributors of held uploads that differ from
/// the memory's provenance, in either direction. All four are 0 in every
/// state the hub commits, and are not when the upload records and the
/// derived row are committed apart.
const OUT_OF_STEP_SQL: &str = "
    WITH held AS (
        SELECT g.memory_id, c.agent, c.project, c.origin
          FROM hub_uploads u
          JOIN hub_groups g ON g.group_key = u.group_key
          JOIN hub_upload_contributors c
            ON c.device_id = u.device_id AND c.origin_id = u.origin_id
         WHERE u.state = 'held'),
    derived AS (SELECT memory_id, agent, project, origin FROM memory_provenance)
    SELECT
      (SELECT COUNT(*) FROM hub_uploads u
        WHERE u.state = 'held'
          AND NOT EXISTS (SELECT 1 FROM hub_groups g JOIN memories m ON m.id = g.memory_id
                           WHERE g.group_key = u.group_key)),
      (SELECT COUNT(*) FROM memories m
        WHERE NOT EXISTS (SELECT 1 FROM hub_groups g
                            JOIN hub_uploads u
                              ON u.group_key = g.group_key AND u.state = 'held'
                           WHERE g.memory_id = m.id)),
      (SELECT COUNT(*) FROM (SELECT * FROM held EXCEPT SELECT * FROM derived)),
      (SELECT COUNT(*) FROM (SELECT * FROM derived EXCEPT SELECT * FROM held))";

/// Runs [`OUT_OF_STEP_SQL`] on a connection of its own after every commit
/// of the writing connection: SQLite's WAL hook is called once the commit
/// is in the log and the write lock is released, so the reader sees
/// exactly the state that was just committed. Every committed state is
/// looked at, not the ones a second thread happens to catch.
struct CommitWatch<'a> {
    writer: &'a rusqlite::Connection,
    seen: Box<CommitsSeen>,
}

struct CommitsSeen {
    reader: rusqlite::Connection,
    commits: std::cell::Cell<usize>,
    out_of_step: std::cell::RefCell<Vec<(usize, [i64; 4])>>,
}

impl<'a> CommitWatch<'a> {
    fn start(writer: &'a rusqlite::Connection, db: &std::path::Path) -> Self {
        unsafe extern "C" fn committed(
            seen: *mut std::ffi::c_void,
            _db: *mut rusqlite::ffi::sqlite3,
            _name: *const std::ffi::c_char,
            _pages: std::ffi::c_int,
        ) -> std::ffi::c_int {
            // SAFETY: `seen` is the boxed `CommitsSeen` of the watch that
            // installed this hook and removes it when dropped; the hook
            // runs on the thread that commits, which is the test's.
            let seen = unsafe { &*(seen as *const CommitsSeen) };
            let commit = seen.commits.get() + 1;
            seen.commits.set(commit);
            let counts = seen.reader.query_row(OUT_OF_STEP_SQL, [], |row| {
                Ok([row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?])
            });
            match counts {
                Ok([0, 0, 0, 0]) => {}
                Ok(counts) => seen.out_of_step.borrow_mut().push((commit, counts)),
                Err(_) => seen.out_of_step.borrow_mut().push((commit, [-1; 4])),
            }
            rusqlite::ffi::SQLITE_OK
        }
        let reader =
            rusqlite::Connection::open_with_flags(db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
                .unwrap();
        let seen = Box::new(CommitsSeen {
            reader,
            commits: std::cell::Cell::new(0),
            out_of_step: std::cell::RefCell::new(Vec::new()),
        });
        // SAFETY: the handle is the writer's, used on this thread; `seen`
        // outlives the hook, which `drop` removes.
        unsafe {
            rusqlite::ffi::sqlite3_wal_hook(
                writer.handle(),
                Some(committed),
                &*seen as *const CommitsSeen as *mut std::ffi::c_void,
            );
        }
        Self { writer, seen }
    }
}

impl Drop for CommitWatch<'_> {
    fn drop(&mut self) {
        // SAFETY: as in `start`; this takes the hook off again.
        unsafe {
            rusqlite::ffi::sqlite3_wal_hook(self.writer.handle(), None, std::ptr::null_mut());
        }
    }
}

/// In every state the hub commits, a reader on another connection finds
/// each group's memory attributed to exactly the contributors of the
/// uploads the group holds: for groups one device holds throughout while
/// another joins and leaves, and for groups one device alone creates and
/// removes. The upload records and the derived row are one commit.
#[test]
fn every_committed_state_has_each_memory_in_step_with_its_uploads() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    for n in 0..3u64 {
        expect(
            &store,
            A,
            &upsert(&format!("a{n}"), n + 1, &format!("fact {n}")),
            PushStatus::Stored,
        );
    }
    let watch = CommitWatch::start(store.conn(), &dir.path().join("hub.db"));
    for round in 0..4u64 {
        let rev = round * 10 + 1;
        let mut items = Vec::new();
        for n in 0..3u64 {
            // B joins a group A holds, and leaves it: two replacements.
            let joins = with(upsert(&format!("b{n}"), rev, &format!("fact {n}")), |f| {
                *f.contributors = vec![contributor("claude-code", "site")];
                *f.keywords = vec![format!("round-{round}")];
            });
            items.push(joins);
            // B alone creates a group, edits it into another, removes it.
            let own = format!("own{n}");
            let alone = |rev: u64, text: &str| {
                with(upsert(&own, rev, text), |f| {
                    *f.contributors = vec![contributor("claude-code", "site")];
                })
            };
            items.push(alone(rev, &format!("only b has {n}, round {round}")));
            items.push(alone(rev + 1, &format!("only b has {n}, edited {round}")));
            items.push(withdraw(&format!("b{n}"), rev + 1));
            items.push(if round % 2 == 0 {
                withdraw(&own, rev + 2)
            } else {
                forget(&own, rev + 2)
            });
        }
        let count = items.len();
        assert_eq!(push(&store, B, items).results.len(), count);
    }
    let commits = watch.seen.commits.get();
    let out_of_step = watch.seen.out_of_step.borrow().clone();
    drop(watch);
    assert!(
        commits >= 4 * 15,
        "every item's commit was looked at: {commits}"
    );
    assert_eq!(
        out_of_step,
        Vec::new(),
        "(commit, [held without memory, memory without held, contributors not in the \
         provenance, provenance without contributor])"
    );
    assert_eq!(memory_ids(&store).len(), 3);
    clean(&store);
}

// ── a request that is not gone through to its end ──────────────────────

/// Runs `body` with `hook` called before each item of a request applied
/// to the database at `path`.
pub(crate) fn with_before_item<T>(
    path: &std::path::Path,
    hook: impl FnMut(usize) + Send + 'static,
    body: impl FnOnce() -> T,
) -> T {
    let hooks = || BEFORE_ITEM.lock().unwrap_or_else(|p| p.into_inner());
    hooks().insert(path.to_path_buf(), Box::new(hook));
    let out = body();
    hooks().remove(path);
    out
}

fn request(items: Vec<PushItem>) -> PushRequest {
    PushRequest {
        protocol: HUB_PROTOCOL_VERSION,
        items,
    }
}

/// The device is revoked and purged while its request is being
/// applied. The items after that store nothing, the request ends as
/// unauthorized, and nothing of the device is left.
#[test]
fn a_device_revoked_and_purged_during_its_request_stores_nothing_more() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    let items = || -> Vec<PushItem> {
        (0..4u64)
            .map(|n| upsert(&format!("a{n}"), n + 1, &format!("fact {n}")))
            .collect()
    };
    let operator = open(&dir);
    let outcome = with_before_item(
        store.db_path(),
        move |index| {
            if index == 2 {
                crate::hub::server::devices::revoke(&operator, "name-0").unwrap();
                crate::hub::server::operate::purge_device(&operator, &config(), "name-0").unwrap();
            }
        },
        || apply_request(&store, &config(), A, &request(items())).unwrap(),
    );
    assert_eq!(outcome.stopped, Some(Stopped::DeviceNotActive));
    assert_eq!(outcome.response.results.len(), 2, "what was applied before");
    assert_eq!(outcome.failed, 0);
    assert_eq!(
        rows(
            &store,
            "SELECT origin_id FROM hub_uploads WHERE device_id = 'device-a'"
        ),
        Vec::<String>::new(),
        "the purge is not undone"
    );
    assert!(memory_ids(&store).is_empty());
    clean(&store);

    // The whole of the receive path says so, after refreshing the indexes
    // for what the request did change.
    let error = receive(&store, &config(), A, &request(items())).unwrap_err();
    assert!(is_device_not_active(&error), "{error}");
    assert_eq!(error.kind(), OpsErrorKind::Unauthorized);
    assert!(memory_ids(&store).is_empty());

    // A device that has no row at all is refused the same way.
    let error = apply_item(&store, &config(), "nobody", &upsert("x", 1, "a fact")).unwrap_err();
    assert!(is_device_not_active(&error), "{error}");
}

/// Another connection takes the write lock while a request is being
/// applied. The first item that finds the database busy ends the request:
/// no further item waits for the lock.
#[test]
fn the_first_busy_item_ends_the_request() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    store
        .conn()
        .busy_timeout(std::time::Duration::from_millis(50))
        .unwrap();
    let other = open(&dir);
    let items: Vec<PushItem> = (0..5u64)
        .map(|n| upsert(&format!("a{n}"), n + 1, &format!("fact {n}")))
        .collect();
    let begins = crate::hub::outbox::IMMEDIATE_BEGINS.with(std::cell::Cell::get);
    let outcome = with_before_item(
        store.db_path(),
        move |index| {
            if index == 1 {
                other.conn().execute_batch("BEGIN IMMEDIATE").unwrap();
            }
        },
        || apply_request(&store, &config(), A, &request(items)).unwrap(),
    );
    assert_eq!(outcome.stopped, Some(Stopped::Busy));
    assert_eq!(
        statuses(&outcome.response),
        [("a0".to_string(), PushStatus::Stored)],
        "what was applied is answered"
    );
    assert_eq!(outcome.failed, 1, "the item that found the database busy");
    assert_eq!(
        crate::hub::outbox::IMMEDIATE_BEGINS.with(std::cell::Cell::get) - begins,
        2,
        "the items after the busy one did not wait for the lock"
    );
    assert_eq!(outcome.changed.len(), 1);
}

/// A time that parses and whose one spelling does not parse again
/// (the year leaves four digits in UTC) is invalid. Stored, it would make
/// its group underivable.
#[test]
fn a_time_whose_normal_spelling_cannot_be_read_back_is_invalid() {
    let store = hub();
    let late = "9999-12-31T23:59:59-23:00";
    assert!(derive::parse_instant(late).is_some(), "it parses as sent");
    for field in 0..4 {
        let item = with(upsert("o1", 1, "a fact"), |f| match field {
            0 => *f.created_at = late.into(),
            1 => *f.updated_at = late.into(),
            2 => f.contributors[0].first_seen = late.into(),
            _ => f.contributors[0].last_seen = late.into(),
        });
        let result = expect(&store, A, &item, PushStatus::Rejected);
        assert_eq!(result.reason, Some(RejectReason::Invalid), "field {field}");
    }
    assert!(memory_ids(&store).is_empty());
}

/// The scrub measures run only for a request in which a forget was
/// applied to an upload that held text or had been withdrawn.
#[test]
fn only_a_forget_that_removed_text_runs_the_scrub() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    let scrubs = || SCRUBS.with(|count| count.get());
    push(
        &store,
        A,
        vec![upsert("a1", 1, "one fact"), upsert("a2", 2, "another fact")],
    );
    push(&store, A, vec![withdraw("a2", 3)]);
    let before = scrubs();
    // Stale, of an id the hub never saw, and rejected.
    push(&store, A, vec![forget("a1", 1)]);
    push(&store, A, vec![forget("never-seen", 4)]);
    push(&store, A, vec![forget("a1", 0)]);
    assert_eq!(scrubs(), before, "no text was removed on request");
    push(
        &store,
        A,
        vec![upsert("a3", 6, "third fact"), forget("a1", 7)],
    );
    assert_eq!(scrubs(), before + 1);
    push(&store, A, vec![forget("a1", 8)]);
    assert_eq!(scrubs(), before + 1, "it was forgotten already");
    // A withdrawn upload's text went without the scrub: its forget runs it.
    push(&store, A, vec![forget("a2", 9)]);
    assert_eq!(scrubs(), before + 2);
}

// ── what a request leaves to do, and who does it ───────────────────────

fn pending_keys(store: &SqliteStore) -> Vec<String> {
    rows(
        store,
        "SELECT key FROM hub_state WHERE key LIKE 'reindex:%' OR key = 'scrub_pending'
          ORDER BY key",
    )
}

fn dirty_markers(dir: &tempfile::TempDir) -> Vec<String> {
    let mut found: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".dirty"))
        .collect();
    found.sort();
    found
}

/// A hub with one memory that is in Tantivy and in HNSW, and whose removal
/// was committed by a request that was killed before it reached the side
/// indexes: `apply_request` without what `receive` does after it.
fn removal_without_index_refresh(
    dir: &tempfile::TempDir,
    removal: PushItem,
) -> (SqliteStore, String) {
    let store = file_hub(dir);
    push(&store, A, vec![upsert("a1", 1, "the okapi fact")]);
    let id = only_memory(&store).id;
    crate::store::vec::insert_embedding(store.conn(), &id, &vector(0.5)).unwrap();
    store.update_hnsw_for_vec_dedup(&id, &vector(0.5));
    apply_request(&store, &config(), A, &request(vec![removal])).unwrap();
    assert!(memory_ids(&store).is_empty(), "the removal is committed");
    assert_eq!(tantivy_hits(dir, "okapi"), [id.clone()], "and not indexed");
    assert!(in_hnsw(dir, &id));
    (store, id)
}

/// The next request, of any device and about anything, finishes what
/// a killed request left in the side indexes.
#[test]
fn the_next_request_finishes_an_index_refresh_that_never_ran() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, id) = removal_without_index_refresh(&dir, withdraw("a1", 2));
    drop(store);
    let store = open(&dir);
    push(&store, B, vec![upsert("b1", 1, "something else")]);
    assert!(tantivy_hits(&dir, "okapi").is_empty(), "the text is gone");
    assert!(!in_hnsw(&dir, &id));
    assert_eq!(pending_keys(&store), Vec::<String>::new());
    assert_eq!(dirty_markers(&dir), Vec::<String>::new());
}

/// So does a server start, and an operator command.
#[test]
fn a_start_or_an_operator_command_finishes_an_index_refresh_that_never_ran() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, id) = removal_without_index_refresh(&dir, withdraw("a1", 2));
    drop(store);
    let mut at_start = config();
    at_start.database.path = dir.path().join("hub.db").to_string_lossy().into_owned();
    at_start.embedding.dimensions = 8;
    at_start.embedding.provider = "none".into();
    settle_at_start(&at_start);
    let store = open(&dir);
    assert!(tantivy_hits(&dir, "okapi").is_empty());
    assert!(!in_hnsw(&dir, &id));
    assert_eq!(pending_keys(&store), Vec::<String>::new());
    assert_eq!(settle(&store), Settled::default());

    let dir = tempfile::TempDir::new().unwrap();
    let (store, id) = removal_without_index_refresh(&dir, withdraw("a1", 2));
    crate::hub::server::devices::revoke(&store, "name-1").unwrap();
    crate::hub::server::operate::purge_device(&store, &config(), "name-1").unwrap();
    assert!(tantivy_hits(&dir, "okapi").is_empty());
    assert!(!in_hnsw(&dir, &id));
}

/// A forget that was committed and never scrubbed is scrubbed by the
/// next request, which holds no forget itself.
#[test]
fn the_next_request_runs_a_scrub_that_never_ran() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, _) = removal_without_index_refresh(&dir, forget("a1", 2));
    assert!(pending_keys(&store).contains(&"scrub_pending".to_string()));
    let scrubs = SCRUBS.with(|count| count.get());
    push(&store, B, vec![upsert("b1", 1, "something else")]);
    assert_eq!(SCRUBS.with(|count| count.get()), scrubs + 1);
    assert_eq!(pending_keys(&store), Vec::<String>::new());
    push(&store, B, vec![upsert("b2", 2, "and another thing")]);
    assert_eq!(SCRUBS.with(|count| count.get()), scrubs + 1, "once");
}

fn wal_bytes(dir: &tempfile::TempDir) -> u64 {
    std::fs::metadata(dir.path().join("hub.db-wal"))
        .map(|meta| meta.len())
        .unwrap_or(0)
}

/// A reader on another connection keeps the checkpoint after a forget
/// from emptying the write-ahead log. That is recorded, and the next
/// request that ends without the reader empties it.
#[test]
fn a_checkpoint_that_was_blocked_is_done_at_the_end_of_a_later_request() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    store
        .conn()
        .busy_timeout(std::time::Duration::from_millis(50))
        .unwrap();
    push(&store, A, vec![upsert("a1", 1, "the okapi fact")]);
    let reader = rusqlite::Connection::open(dir.path().join("hub.db")).unwrap();
    reader.execute_batch("BEGIN").unwrap();
    let _: i64 = reader
        .query_row("SELECT COUNT(*) FROM memories", [], |row| row.get(0))
        .unwrap();

    push(&store, A, vec![forget("a1", 2)]);
    assert!(wal_bytes(&dir) > 0, "the reader kept the log");
    assert_eq!(pending_keys(&store), ["scrub_pending"]);

    // Still blocked: it stays recorded.
    push(&store, B, vec![upsert("b1", 1, "something else")]);
    assert_eq!(pending_keys(&store), ["scrub_pending"]);

    reader.execute_batch("COMMIT").unwrap();
    push(&store, B, vec![upsert("b2", 2, "and another thing")]);
    assert_eq!(wal_bytes(&dir), 0, "the log is emptied");
    assert_eq!(pending_keys(&store), Vec::<String>::new());
}

/// Another handle holds the Tantivy writer when a request ends, and lets
/// go of it a moment later. The request waits: its document is indexed and
/// the index is not marked dirty.
#[test]
fn a_request_waits_for_a_tantivy_writer_another_handle_holds() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    push(&store, A, vec![upsert("a1", 1, "the first fact")]);
    let other =
        crate::store::tantivy_fts::TantivyFts::open_existing(&dir.path().join("hub.tantivy"))
            .unwrap();
    let writer = other.hold_writer();
    let held = std::sync::Arc::new(std::sync::Barrier::new(2));
    let holder = {
        let held = held.clone();
        std::thread::spawn(move || {
            held.wait();
            std::thread::sleep(std::time::Duration::from_millis(400));
            drop(writer);
        })
    };
    held.wait();
    let started = std::time::Instant::now();
    push(&store, A, vec![upsert("a2", 2, "the okapi fact")]);
    let waited = started.elapsed();
    holder.join().unwrap();
    assert_eq!(dirty_markers(&dir), Vec::<String>::new());
    assert_eq!(tantivy_hits(&dir, "okapi").len(), 1, "the document is in");
    assert_eq!(pending_keys(&store), Vec::<String>::new());
    assert!(
        waited >= std::time::Duration::from_millis(300),
        "the writer was held while the request ended: {waited:?}"
    );
}

/// A request that changes what a memory's vector was made from, applied
/// and left without its index refresh: the vector row is gone, the HNSW
/// entry is still there, and the record says the vector may be gone.
fn vector_dropped_without_index_refresh(dir: &tempfile::TempDir) -> (SqliteStore, String) {
    let store = file_hub(dir);
    push(&store, A, vec![upsert("a1", 1, "the okapi fact")]);
    let id = only_memory(&store).id;
    crate::store::vec::insert_embedding(store.conn(), &id, &vector(0.5)).unwrap();
    store.update_hnsw_for_vec_dedup(&id, &vector(0.5));
    let retitled = with(upsert("a1", 2, "the okapi fact"), |f| {
        *f.topic = "Other Topic".into();
    });
    apply_request(&store, &config(), A, &request(vec![retitled])).unwrap();
    assert!(!has_vector(&store, &id) && in_hnsw(dir, &id));
    (store, id)
}

/// A vector that is written (its row, then its HNSW entry) after the
/// index work looked for vector rows and before it has the HNSW lock
/// keeps its entry: the row is asked for again under the lock.
#[test]
fn a_vector_written_while_the_hnsw_removal_starts_keeps_its_entry() {
    use crate::store::sqlite::BEFORE_HNSW_REMOVAL;
    let dir = tempfile::TempDir::new().unwrap();
    let (store, id) = vector_dropped_without_index_refresh(&dir);
    let path = dir.path().join("hub.db");
    let written = id.clone();
    BEFORE_HNSW_REMOVAL.with(|hook| {
        *hook.borrow_mut() = Some(Box::new(move || {
            // What a vector backfill does for the memory.
            let other = SqliteStore::new(&path, "test-model", 8).unwrap();
            crate::store::vec::insert_embedding(other.conn(), &written, &vector(0.9)).unwrap();
            other.update_hnsw_for_vec_dedup(&written, &vector(0.9));
        }));
    });
    assert_eq!(settle(&store), Settled::default());
    assert!(
        BEFORE_HNSW_REMOVAL.with(|hook| hook.borrow().is_none()),
        "the removal got as far as the lock"
    );
    assert!(has_vector(&store, &id));
    assert!(in_hnsw(&dir, &id), "the new entry was removed");
}

/// The end of a request does not wait for an HNSW lock another process
/// holds (a rebuild, a removal command): the answer leaves with the
/// record of what is still to do, and the index is not marked for a
/// rebuild. A settle that may wait does the work once the lock is free.
#[cfg(unix)]
#[test]
fn the_handlers_receive_does_not_wait_for_an_hnsw_lock_another_process_holds() {
    use std::os::unix::io::AsRawFd;
    let dir = tempfile::TempDir::new().unwrap();
    let (store, id) = vector_dropped_without_index_refresh(&dir);
    // A lock of another open file, as another process has it.
    let lock = std::fs::File::create(dir.path().join("hub.usearch.lock")).unwrap();
    assert_eq!(
        unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
        0
    );
    let path = dir.path().join("hub.db");
    let (done, answered) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let store = SqliteStore::new(&path, "test-model", 8).unwrap();
        let received = receive_answering_first(
            &store,
            &config(),
            B,
            &request(vec![upsert("b1", 1, "something else")]),
        );
        let _ = done.send(received.map(|received| received.left));
    });
    let left = answered.recv_timeout(std::time::Duration::from_secs(5));
    assert_eq!(unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_UN) }, 0);
    worker.join().unwrap();
    let left = left.expect("the answer waited for the HNSW lock").unwrap();
    assert_eq!(left.reindex_pending, 1, "left recorded: {left:?}");
    assert_eq!(dirty_markers(&dir), Vec::<String>::new());
    assert!(in_hnsw(&dir, &id), "not written yet");
    assert_eq!(settle(&store), Settled::default());
    assert!(!in_hnsw(&dir, &id));
}

/// Nor does it wait the index's own ten seconds for a Tantivy writer
/// another handle holds: it gives up after the short wait the end of a
/// request has, and leaves the record.
#[test]
fn the_handlers_receive_waits_only_briefly_for_a_tantivy_writer() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    push(&store, A, vec![upsert("a1", 1, "the first fact")]);
    let other =
        crate::store::tantivy_fts::TantivyFts::open_existing(&dir.path().join("hub.tantivy"))
            .unwrap();
    let writer = other.hold_writer();
    let path = dir.path().join("hub.db");
    let (done, answered) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let store = SqliteStore::new(&path, "test-model", 8).unwrap();
        let received = receive_answering_first(
            &store,
            &config(),
            A,
            &request(vec![upsert("a2", 2, "the okapi fact")]),
        );
        let _ = done.send(received.map(|received| received.left));
    });
    // Half of the ten seconds the index waits by itself.
    let left = answered.recv_timeout(std::time::Duration::from_secs(5));
    drop(writer);
    worker.join().unwrap();
    let left = left.expect("the answer waited for the writer").unwrap();
    assert_eq!(left.reindex_pending, 1, "left recorded: {left:?}");
    assert_eq!(dirty_markers(&dir), Vec::<String>::new());
    assert!(tantivy_hits(&dir, "okapi").is_empty(), "not written yet");
    assert_eq!(settle(&store), Settled::default());
    assert_eq!(tantivy_hits(&dir, "okapi").len(), 1);
}

/// The receive path of the HTTP handler brings the indexes up to
/// date and leaves the scrub recorded, for a run after the answer.
#[test]
fn the_handlers_receive_leaves_the_scrub_for_after_the_answer() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    push(&store, A, vec![upsert("a1", 1, "the okapi fact")]);
    let scrubs = SCRUBS.with(|count| count.get());
    let received =
        receive_answering_first(&store, &config(), A, &request(vec![forget("a1", 2)])).unwrap();
    assert_eq!(statuses(&received.response).len(), 1);
    assert!(received.left.scrub_pending);
    assert!(!received.busy);
    assert_eq!(
        SCRUBS.with(|count| count.get()),
        scrubs,
        "not before the answer"
    );
    assert!(
        tantivy_hits(&dir, "okapi").is_empty(),
        "the index is up to date"
    );
    assert_eq!(pending_keys(&store), ["scrub_pending"]);

    assert_eq!(settle(&store), Settled::default());
    assert_eq!(SCRUBS.with(|count| count.get()), scrubs + 1);
    assert_eq!(pending_keys(&store), Vec::<String>::new());

    // A request without a forget leaves nothing for later.
    let received =
        receive_answering_first(&store, &config(), A, &request(vec![upsert("a2", 3, "x y")]))
            .unwrap();
    assert!(!received.left.scrub_pending);
}

/// More recorded index refreshes than one pass over them takes: they are
/// done pass after pass. Every document that is gone leaves Tantivy, the
/// scrub of the forget among them follows, the records go, and neither
/// index is left to a rebuild.
#[test]
fn more_pending_index_refreshes_than_one_pass_takes_are_all_done() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, id) = removal_without_index_refresh(&dir, forget("a1", 2));
    // Before and after the memory's own record in key order.
    store
        .conn()
        .execute(
            "WITH RECURSIVE n(i) AS (SELECT 0 UNION ALL SELECT i + 1 FROM n WHERE i < ?1)
             INSERT INTO hub_state (key, value)
             SELECT 'reindex:' || CASE WHEN i % 2 = 0 THEN '0' ELSE 'z' END || i, 't:0' FROM n",
            [i64::try_from(REINDEX_PASS).unwrap() - 1],
        )
        .unwrap();
    assert_eq!(pending_keys(&store).len(), REINDEX_PASS + 2);
    let scrubs = SCRUBS.with(|count| count.get());

    assert_eq!(settle(&store), Settled::default());
    assert_eq!(pending_keys(&store), Vec::<String>::new());
    assert_eq!(dirty_markers(&dir), Vec::<String>::new());
    assert!(tantivy_hits(&dir, "okapi").is_empty());
    assert_eq!(tantivy_term_frequency(&dir, "okapi"), 0, "and scrubbed");
    assert!(!in_hnsw(&dir, &id));
    assert_eq!(SCRUBS.with(|count| count.get()), scrubs + 1);
}

/// The same with a pass of two records: seven records are three full
/// passes and one of a single record, each with its own batch in Tantivy,
/// and the scrub follows the last.
#[test]
fn pending_index_refreshes_are_done_a_pass_at_a_time() {
    use crate::store::sqlite::TANTIVY_BATCHES;
    let dir = tempfile::TempDir::new().unwrap();
    let (store, id) = removal_without_index_refresh(&dir, forget("a1", 2));
    for n in 0..6 {
        state::set(store.conn(), &format!("reindex:zz{n}"), "t:0").unwrap();
    }
    let batches = TANTIVY_BATCHES.with(|count| count.get());
    let scrubs = SCRUBS.with(|count| count.get());
    assert_eq!(settle_in_passes(&store, 2), Settled::default());
    assert_eq!(TANTIVY_BATCHES.with(|count| count.get()), batches + 4);
    assert_eq!(pending_keys(&store), Vec::<String>::new());
    assert_eq!(tantivy_term_frequency(&dir, "okapi"), 0);
    assert!(!in_hnsw(&dir, &id));
    assert_eq!(SCRUBS.with(|count| count.get()), scrubs + 1);
    assert_eq!(dirty_markers(&dir), Vec::<String>::new());
}

/// A derived memory that goes takes with it what the concept graph
/// and the episodes say about it and its canonical-state row, also on a
/// connection without foreign keys; and no row of `memories` can name a
/// derived memory, which is why its removal does not look through them.
#[test]
fn a_removed_derived_memory_leaves_no_reference_behind() {
    for foreign_keys in ["ON", "OFF"] {
        let store = hub();
        store
            .conn()
            .execute_batch(&format!("PRAGMA foreign_keys = {foreign_keys}"))
            .unwrap();
        push(
            &store,
            A,
            vec![upsert("a1", 1, "one fact"), upsert("a2", 2, "another fact")],
        );
        let ids = memory_ids(&store);
        let gone = rows(
            &store,
            "SELECT g.memory_id FROM hub_groups g JOIN hub_uploads u USING (group_key)
              WHERE u.origin_id = 'a1'",
        )
        .remove(0);
        let both = serde_json::to_string(&ids).unwrap();
        store
            .conn()
            .execute_batch(&format!(
                "INSERT INTO memoirs (id, name, created_at, updated_at) VALUES ('m', 'm', 't', 't');
                 INSERT INTO concepts (id, memoir_id, name, definition, source_memory_ids,
                                       created_at, updated_at)
                 VALUES ('c', 'm', 'c', 'd', '{both}', 't', 't');
                 INSERT INTO episodes (id, title, memory_ids, created_at)
                 VALUES ('e', 'e', '{both}', 't');"
            ))
            .unwrap();
        assert_eq!(
            rows(
                &store,
                "SELECT id FROM memories WHERE related_ids != '[]' OR superseded_by IS NOT NULL"
            ),
            Vec::<String>::new(),
            "a derived row names no other row"
        );

        push(&store, A, vec![withdraw("a1", 3)]);
        let kept: Vec<String> = ids.into_iter().filter(|id| *id != gone).collect();
        let kept = serde_json::to_string(&kept).unwrap();
        assert_eq!(
            rows(&store, "SELECT source_memory_ids FROM concepts"),
            [kept.clone()],
            "foreign_keys {foreign_keys}"
        );
        assert_eq!(rows(&store, "SELECT memory_ids FROM episodes"), [kept]);
        assert_eq!(
            rows(
                &store,
                "SELECT memory_id FROM memory_canonical_state
                  WHERE memory_id NOT IN (SELECT id FROM memories)
                     OR canonical_id NOT IN (SELECT id FROM memories)"
            ),
            Vec::<String>::new(),
            "foreign_keys {foreign_keys}"
        );
        clean(&store);
    }
}

// ── how much one request may hold ──────────────────────────────────────

/// A request with more items than a device ever sends is refused as a
/// whole, with nothing applied.
#[test]
fn a_request_over_the_item_bound_is_refused_whole() {
    let store = hub();
    let items = |count: usize| -> Vec<PushItem> {
        (0..count as u64)
            .map(|n| withdraw(&format!("w{n}"), n + 1))
            .collect()
    };
    let error = apply_request(&store, &config(), A, &request(items(MAX_REQUEST_ITEMS + 1)))
        .expect_err("too many items");
    assert_eq!(error.kind(), OpsErrorKind::BadRequest);
    assert!(error.to_string().contains(TOO_MANY_ITEMS), "{error}");
    assert_eq!(rows(&store, "SELECT origin_id FROM hub_uploads").len(), 0);
}

/// The bound is never met by a device. The smallest item a device can
/// send is a forget or a withdraw of a one-byte id at a one-digit `rev`;
/// as many of those as fit into the bytes a device puts into one request
/// are fewer than the bound, so a device that splits by bytes alone is
/// not refused either, and the count a device now splits at is far below.
#[test]
fn a_request_a_device_can_send_is_never_over_the_item_bound() {
    let smallest = [
        serde_json::to_vec(&forget("a", 1)).unwrap().len(),
        serde_json::to_vec(&withdraw("a", 1)).unwrap().len(),
    ]
    .into_iter()
    .min()
    .unwrap();
    // Each item but the first also costs the comma before it.
    let most_by_bytes = crate::hub::push::MAX_REQUEST_BYTES / (smallest + 1) + 1;
    assert!(
        most_by_bytes < MAX_REQUEST_ITEMS,
        "{most_by_bytes} items of {smallest} bytes fit into a device's request"
    );
    const { assert!(crate::hub::push::MAX_REQUEST_ITEMS * 4 <= MAX_REQUEST_ITEMS) };

    // And a request of exactly the bound is applied.
    let store = hub();
    let items: Vec<PushItem> = (0..MAX_REQUEST_ITEMS as u64)
        .map(|n| withdraw(&format!("w{n}"), n + 1))
        .collect();
    let outcome = apply_request(&store, &config(), A, &request(items)).unwrap();
    assert_eq!(outcome.response.results.len(), MAX_REQUEST_ITEMS);
}

/// The records of finished work are removed in one short transaction. When
/// another connection holds the database, `settle` does not wait for it
/// once per record: it leaves them all, and a later call removes them.
#[test]
fn settle_leaves_its_records_when_the_database_is_held() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    let items: Vec<PushItem> = (0..6u64)
        .map(|n| upsert(&format!("a{n}"), n + 1, &format!("fact {n}")))
        .collect();
    let outcome = apply_request(&store, &config(), A, &request(items)).unwrap();
    assert_eq!(outcome.changed.len(), 6);
    assert_eq!(pending_keys(&store).len(), 6);

    let other = rusqlite::Connection::open(dir.path().join("hub.db")).unwrap();
    other.execute_batch("BEGIN IMMEDIATE").unwrap();
    let started = std::time::Instant::now();
    let left = settle(&store);
    let took = started.elapsed();
    assert_eq!(left.reindex_pending, 6, "the records stay");
    assert!(
        took < std::time::Duration::from_secs(3),
        "one short wait, not one per record: {took:?}"
    );
    // The index work itself was done.
    assert_eq!(tantivy_hits(&dir, "fact").len(), 6);

    other.execute_batch("ROLLBACK").unwrap();
    assert_eq!(settle(&store), Settled::default());
    assert_eq!(pending_keys(&store), Vec::<String>::new());
}

fn tantivy_term_frequency(dir: &tempfile::TempDir, token: &str) -> u64 {
    crate::store::tantivy_fts::TantivyFts::open_existing(&dir.path().join("hub.tantivy"))
        .unwrap()
        .term_doc_freq(token)
        .unwrap()
}

/// A forget is committed by another request while a `settle` is between
/// its index work and its scrub. That settle has not taken the forgotten
/// memory out of Tantivy, so its scrub cannot have rewritten the segment
/// that holds it: the forget's scrub record stays, and the settle that
/// takes the document out also scrubs it.
#[test]
fn a_forget_committed_while_a_settle_runs_keeps_its_scrub_record() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    push(
        &store,
        A,
        vec![
            upsert("a1", 1, "the okapi fact"),
            upsert("a2", 2, "the quagga fact"),
        ],
    );
    assert_eq!(tantivy_term_frequency(&dir, "quagga"), 1);
    // A forget whose request never reached the indexes or the scrub.
    apply_request(&store, &config(), A, &request(vec![forget("a1", 3)])).unwrap();
    let path = dir.path().join("hub.db");
    AFTER_INDEX_SETTLE.lock().unwrap().insert(
        store.db_path().to_path_buf(),
        Box::new(move || {
            let other = SqliteStore::new(&path, "test-model", 8).unwrap();
            apply_request(&other, &config(), A, &request(vec![forget("a2", 4)])).unwrap();
        }),
    );

    let left = settle(&store);
    assert!(left.scrub_pending, "the second forget is not scrubbed yet");
    assert_eq!(left.reindex_pending, 1);
    assert!(pending_keys(&store).contains(&"scrub_pending".to_string()));
    assert_eq!(tantivy_term_frequency(&dir, "okapi"), 0, "the first is");

    assert_eq!(settle(&store), Settled::default());
    assert_eq!(
        tantivy_term_frequency(&dir, "quagga"),
        0,
        "no segment keeps the forgotten document"
    );
    assert_eq!(pending_keys(&store), Vec::<String>::new());
}

/// The Tantivy refresh could not be done (its writer stayed locked, or a
/// rebuild is running): the forgotten document is still in the index, so
/// the scrub is not run and its record stays with the reindex record.
#[test]
fn a_scrub_waits_for_a_tantivy_refresh_that_could_not_be_done() {
    use crate::store::sqlite::FAIL_TANTIVY_BATCH;
    let dir = tempfile::TempDir::new().unwrap();
    let (store, _) = removal_without_index_refresh(&dir, forget("a1", 2));
    let scrubs = SCRUBS.with(|count| count.get());

    FAIL_TANTIVY_BATCH.with(|fail| fail.set(true));
    let left = settle(&store);
    FAIL_TANTIVY_BATCH.with(|fail| fail.set(false));
    assert_eq!(left.reindex_pending, 1);
    assert!(left.scrub_pending);
    assert_eq!(SCRUBS.with(|count| count.get()), scrubs, "no scrub yet");
    assert_eq!(pending_keys(&store).len(), 2);
    assert_eq!(tantivy_term_frequency(&dir, "okapi"), 1);

    assert_eq!(settle(&store), Settled::default());
    assert_eq!(SCRUBS.with(|count| count.get()), scrubs + 1);
    assert_eq!(tantivy_term_frequency(&dir, "okapi"), 0);
}

/// HNSW could not be written while Tantivy could. The record stays for
/// HNSW alone: the settles after it do not index the memory in Tantivy
/// again, and the scrub does not wait for HNSW.
#[test]
fn an_hnsw_failure_leaves_a_record_that_does_not_reindex_tantivy() {
    use crate::store::sqlite::{FAIL_HNSW_BATCH, TANTIVY_BATCHES};
    let dir = tempfile::TempDir::new().unwrap();
    let (store, id) = removal_without_index_refresh(&dir, forget("a1", 2));
    let batches = || TANTIVY_BATCHES.with(|count| count.get());
    let before = batches();

    FAIL_HNSW_BATCH.with(|fail| fail.set(true));
    let left = settle(&store);
    assert_eq!(left.reindex_pending, 1, "HNSW is still to do");
    assert!(!left.scrub_pending, "the scrub ran: Tantivy was done");
    assert_eq!(batches(), before + 1);
    assert_eq!(tantivy_term_frequency(&dir, "okapi"), 0);
    assert!(in_hnsw(&dir, &id));

    let left = settle(&store);
    assert_eq!(left.reindex_pending, 1);
    assert_eq!(batches(), before + 1, "Tantivy is not written again");
    FAIL_HNSW_BATCH.with(|fail| fail.set(false));

    assert_eq!(settle(&store), Settled::default());
    assert_eq!(batches(), before + 1);
    assert!(!in_hnsw(&dir, &id));
    assert_eq!(pending_keys(&store), Vec::<String>::new());
}

// ── the background settle ──────────────────────────────────────────────

fn file_config(dir: &tempfile::TempDir) -> ReinConfig {
    let mut config = config();
    config.database.path = dir.path().join("hub.db").to_string_lossy().into_owned();
    config.embedding.dimensions = 8;
    config.embedding.provider = "none".into();
    config
}

/// Waits until `done` says so; fails after ten seconds.
fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let give_up = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !done() {
        assert!(std::time::Instant::now() < give_up, "never: {what}");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

fn settle_threads(store: &SqliteStore) -> usize {
    SETTLE_THREADS
        .lock()
        .unwrap()
        .get(store.db_path())
        .copied()
        .unwrap_or(0)
}

fn settle_is_queued(store: &SqliteStore) -> bool {
    settle_queued(store.db_path())
}

const SOON: std::time::Duration = std::time::Duration::from_millis(20);

/// The handler's receive does not wait for the index gate. While another
/// thread of the process holds it (a scrub that rewrites segments), the
/// request is answered with its index work left recorded.
#[test]
fn the_handlers_receive_does_not_wait_for_the_index_gate() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    let gate = index_gate(&store);
    let held = gate.lock().unwrap();
    let path = dir.path().join("hub.db");
    let (done, answered) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let store = SqliteStore::new(&path, "test-model", 8).unwrap();
        let received = receive_answering_first(
            &store,
            &config(),
            A,
            &request(vec![upsert("a1", 1, "the okapi fact")]),
        );
        let _ = done.send(received.map(|received| received.left));
    });
    let left = answered.recv_timeout(std::time::Duration::from_secs(5));
    drop(held);
    worker.join().unwrap();
    let left = left.expect("the answer waited for the index gate").unwrap();
    assert_eq!(left.reindex_pending, 1, "left recorded");
    assert_eq!(settle(&store), Settled::default());
    assert_eq!(tantivy_hits(&dir, "okapi").len(), 1);
}

/// A request that stopped because the database was busy says what is
/// recorded as still to do, the scrub of an earlier forget included.
#[test]
fn a_request_that_stopped_busy_reports_what_is_still_recorded() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, _) = removal_without_index_refresh(&dir, forget("a1", 2));
    store
        .conn()
        .busy_timeout(std::time::Duration::from_millis(50))
        .unwrap();
    let other = open(&dir);
    let received = with_before_item(
        store.db_path(),
        move |_| {
            other.conn().execute_batch("BEGIN IMMEDIATE").unwrap();
        },
        || {
            receive_answering_first(&store, &config(), B, &request(vec![upsert("b1", 1, "x y")]))
                .unwrap()
        },
    );
    assert!(received.busy);
    assert!(received.left.scrub_pending, "{:?}", received.left);
    assert_eq!(received.left.reindex_pending, 1);
}

/// A request that stopped at a revoked device is reported to the handler
/// with what is recorded as still to do for the items applied before.
#[test]
fn a_request_that_stopped_at_a_revoked_device_reports_what_is_still_recorded() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    push(&store, A, vec![upsert("a1", 1, "the okapi fact")]);
    let operator = open(&dir);
    let received = with_before_item(
        store.db_path(),
        move |index| {
            if index == 1 {
                crate::hub::server::devices::revoke(&operator, "name-0").unwrap();
            }
        },
        || {
            receive_answering_first(
                &store,
                &config(),
                A,
                &request(vec![forget("a1", 2), upsert("a2", 3, "another fact")]),
            )
        },
    );
    let received = received.expect("the handler is told, not failed");
    assert!(received.device_not_active);
    assert_eq!(received.response.results.len(), 1);
    assert!(received.left.scrub_pending, "{:?}", received.left);
    assert!(tantivy_hits(&dir, "okapi").is_empty());
}

/// The records could not be read: that counts as work still to do.
#[test]
fn records_that_cannot_be_read_count_as_pending() {
    let store = hub();
    store.conn().execute_batch("DROP TABLE hub_state").unwrap();
    let left = pending(store.conn());
    assert!(left.unread);
    assert!(!left.is_done());
    assert!(settle(&store).unread);
}

/// A background settle that could not finish (a reader kept the
/// write-ahead log) tries again on its own until the records are gone.
#[test]
fn a_background_settle_tries_again_until_the_records_are_gone() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, _) = removal_without_index_refresh(&dir, forget("a1", 2));
    let reader = rusqlite::Connection::open(dir.path().join("hub.db")).unwrap();
    reader.execute_batch("BEGIN").unwrap();
    let _: i64 = reader
        .query_row("SELECT COUNT(*) FROM memories", [], |row| row.get(0))
        .unwrap();

    settle_later_with(&file_config(&dir), SOON, SOON);
    wait_until("the index work is done", || {
        pending_keys(&store) == ["scrub_pending"]
    });
    assert!(
        settle_is_queued(&store),
        "it stays queued while work is left"
    );
    reader.execute_batch("COMMIT").unwrap();
    wait_until("the scrub is done", || pending_keys(&store).is_empty());
    wait_until("the thread has ended", || !settle_is_queued(&store));
    assert_eq!(settle_threads(&store), 1);
    assert_eq!(wal_bytes(&dir), 0);
}

/// While work stays (a reader keeps the write-ahead log for good), each
/// wait between two tries is twice the one before, up to the longest and
/// no further.
#[test]
fn a_background_settle_waits_twice_as_long_each_time_up_to_the_longest() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, _) = removal_without_index_refresh(&dir, forget("a1", 2));
    let reader = rusqlite::Connection::open(dir.path().join("hub.db")).unwrap();
    reader.execute_batch("BEGIN").unwrap();
    let _: i64 = reader
        .query_row("SELECT COUNT(*) FROM memories", [], |row| row.get(0))
        .unwrap();
    let waits = || {
        SETTLE_WAITS
            .lock()
            .unwrap()
            .get(store.db_path())
            .cloned()
            .unwrap_or_default()
    };
    let ms = std::time::Duration::from_millis;
    settle_later_with(&file_config(&dir), ms(5), ms(40));
    wait_until("six waits were chosen", || waits().len() >= 6);
    assert_eq!(
        waits()[..6],
        [ms(5), ms(10), ms(20), ms(40), ms(40), ms(40)]
    );
    reader.execute_batch("COMMIT").unwrap();
    wait_until("the scrub is done", || pending_keys(&store).is_empty());
    wait_until("the thread has ended", || !settle_is_queued(&store));
}

/// A background settle whose thread ends by a panic does not stay queued:
/// the records it left are done by the thread the next call starts.
#[test]
fn a_background_settle_that_panicked_is_not_left_queued() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, _) = removal_without_index_refresh(&dir, forget("a1", 2));
    BEFORE_SCRUB.lock().unwrap().insert(
        store.db_path().to_path_buf(),
        Box::new(|| panic!("a settle that fails unexpectedly, for the test")),
    );
    let config = file_config(&dir);
    settle_later_with(&config, SOON, SOON);
    wait_until("the thread has started", || settle_threads(&store) == 1);
    wait_until("the panicked thread is out of the queue", || {
        !settle_is_queued(&store)
    });
    assert_eq!(pending_keys(&store), ["scrub_pending"], "left recorded");

    settle_later_with(&config, SOON, SOON);
    wait_until("the scrub is done", || pending_keys(&store).is_empty());
    wait_until("the thread has ended", || !settle_is_queued(&store));
    assert_eq!(settle_threads(&store), 2, "a thread of its own");
}

/// A scrub that cannot finish (a reader keeps the write-ahead log) is
/// tried at every settle. None of those tries writes a line at INFO or
/// above: whoever tries says once that work is left.
#[test]
fn a_scrub_that_is_tried_again_and_again_logs_nothing_per_try() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, _) = removal_without_index_refresh(&dir, forget("a1", 2));
    let reader = rusqlite::Connection::open(dir.path().join("hub.db")).unwrap();
    reader.execute_batch("BEGIN").unwrap();
    let _: i64 = reader
        .query_row("SELECT COUNT(*) FROM memories", [], |row| row.get(0))
        .unwrap();
    let (left, log) = logged(|| {
        settle(&store);
        settle(&store);
        settle(&store)
    });
    assert!(left.scrub_pending, "{left:?}");
    assert_eq!(log, "", "three tries");
}

/// Asked for again and again while one is running, the background settle
/// stays one thread per database.
#[test]
fn a_background_settle_is_one_thread_however_often_it_is_asked_for() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, _) = removal_without_index_refresh(&dir, forget("a1", 2));
    let gate = index_gate(&store);
    let held = gate.lock().unwrap();
    let config = file_config(&dir);
    settle_later_with(&config, SOON, SOON);
    wait_until("the thread has started", || settle_threads(&store) == 1);
    for _ in 0..4 {
        settle_later_with(&config, SOON, SOON);
        std::thread::sleep(std::time::Duration::from_millis(30));
    }
    assert_eq!(settle_threads(&store), 1);
    drop(held);
    wait_until("everything is settled", || pending_keys(&store).is_empty());
    wait_until("the thread has ended", || !settle_is_queued(&store));
    assert_eq!(settle_threads(&store), 1);
}

/// A removal committed while the background settle is at work, whose
/// request asks for a settle as every request does, is done by the thread
/// that is running: it looks at the records again before it ends.
#[test]
fn a_removal_recorded_while_the_background_settle_runs_is_not_stranded() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    push(
        &store,
        A,
        vec![
            upsert("a1", 1, "the okapi fact"),
            upsert("a2", 2, "the quagga fact"),
        ],
    );
    apply_request(&store, &config(), A, &request(vec![forget("a1", 3)])).unwrap();
    let config_later = file_config(&dir);
    let path = dir.path().join("hub.db");
    AFTER_INDEX_SETTLE.lock().unwrap().insert(
        store.db_path().to_path_buf(),
        Box::new({
            let config_later = config_later.clone();
            move || {
                let other = SqliteStore::new(&path, "test-model", 8).unwrap();
                apply_request(&other, &config(), A, &request(vec![forget("a2", 4)])).unwrap();
                settle_later_with(&config_later, SOON, SOON);
            }
        }),
    );
    settle_later_with(&config_later, SOON, SOON);
    wait_until("everything is settled", || pending_keys(&store).is_empty());
    wait_until("the thread has ended", || !settle_is_queued(&store));
    assert_eq!(settle_threads(&store), 1);
    assert_eq!(tantivy_term_frequency(&dir, "quagga"), 0);
}

/// A reader on the write-ahead log, as a recall or the GUI is one.
fn reader_on_the_log(dir: &tempfile::TempDir) -> rusqlite::Connection {
    let reader = rusqlite::Connection::open(dir.path().join("hub.db")).unwrap();
    reader.execute_batch("BEGIN").unwrap();
    let _: i64 = reader
        .query_row("SELECT COUNT(*) FROM memories", [], |row| row.get(0))
        .unwrap();
    reader
}

/// The settle of an operator command tries again while work is left,
/// each wait twice the one before, and returns as soon as it is done. The
/// clock and the sleep are the test's: the reader goes during the third
/// wait.
#[test]
fn an_operator_settle_tries_again_until_the_work_is_done() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, _) = removal_without_index_refresh(&dir, forget("a1", 2));
    let reader = std::cell::RefCell::new(Some(reader_on_the_log(&dir)));
    let start = std::time::Instant::now();
    let slept = std::cell::RefCell::new(Vec::new());
    let ms = std::time::Duration::from_millis;
    let left = settle_retrying(
        &store,
        ms(250),
        ms(5000),
        &mut || start + slept.borrow().iter().sum::<std::time::Duration>(),
        &mut |wait| {
            slept.borrow_mut().push(wait);
            if slept.borrow().len() == 3 {
                reader.borrow_mut().take();
            }
        },
    );
    assert_eq!(left, Settled::default());
    assert_eq!(*slept.borrow(), [ms(250), ms(500), ms(1000)]);
    assert_eq!(wal_bytes(&dir), 0);
}

/// And it gives up once the time it has is over: the last wait is what
/// was left of it, and what could not be done is returned.
#[test]
fn an_operator_settle_gives_up_after_the_time_it_has() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, _) = removal_without_index_refresh(&dir, forget("a1", 2));
    let _reader = reader_on_the_log(&dir);
    let start = std::time::Instant::now();
    let slept = std::cell::RefCell::new(Vec::new());
    let ms = std::time::Duration::from_millis;
    let left = settle_retrying(
        &store,
        ms(250),
        ms(5000),
        &mut || start + slept.borrow().iter().sum::<std::time::Duration>(),
        &mut |wait| slept.borrow_mut().push(wait),
    );
    assert!(left.scrub_pending, "{left:?}");
    assert_eq!(left.reindex_pending, 0);
    assert_eq!(
        *slept.borrow(),
        [ms(250), ms(500), ms(1000), ms(2000), ms(1250)]
    );
    // Without any time it tries once.
    slept.borrow_mut().clear();
    let left = settle_retrying(&store, ms(250), ms(0), &mut || start, &mut |wait| {
        slept.borrow_mut().push(wait)
    });
    assert!(left.scrub_pending);
    assert!(slept.borrow().is_empty());
}

/// The three removal commands settle that way: a reader that goes a
/// moment after the command began does not leave a `Still to do:` line.
#[test]
fn a_removal_command_waits_out_a_reader_that_goes() {
    use crate::hub::server::operate;
    let wait_out = |run: &dyn Fn(&SqliteStore)| {
        let dir = tempfile::TempDir::new().unwrap();
        let store = file_hub(&dir);
        push(&store, A, vec![upsert("a1", 1, "the okapi fact")]);
        let reader = reader_on_the_log(&dir);
        // The reader goes once the command's first scrub has begun and
        // has had more than its one wait for the log.
        let (began, has_begun) = std::sync::mpsc::channel::<()>();
        BEFORE_SCRUB.lock().unwrap().insert(
            store.db_path().to_path_buf(),
            Box::new(move || {
                let _ = began.send(());
            }),
        );
        let releasing = std::thread::spawn(move || {
            let _ = has_begun.recv_timeout(std::time::Duration::from_secs(10));
            std::thread::sleep(SCRUB_CHECKPOINT_WAIT * 2);
            drop(reader);
        });
        OPERATOR_PATIENCE.with(|patience| patience.set(CONNECTION_BUSY_WAIT));
        run(&store);
        OPERATOR_PATIENCE.with(|patience| patience.set(std::time::Duration::ZERO));
        releasing.join().unwrap();
        assert_eq!(operate::render_left_after(&store), "");
        assert_eq!(wal_bytes(&dir), 0);
    };
    wait_out(&|store| {
        operate::forget_upload(store, &config(), "name-0", "a1").unwrap();
    });
    wait_out(&|store| {
        crate::hub::server::devices::revoke(store, "name-0").unwrap();
        operate::purge_device(store, &config(), "name-0").unwrap();
    });
    wait_out(&|store| {
        for name in ["name-0", "name-1"] {
            crate::hub::server::devices::revoke(store, name).unwrap();
        }
        crate::hub::server::disable(store, true).unwrap();
    });
}

/// What another process left recorded (a removal command that found a
/// reader on the log) is found by the look a running server takes, with
/// no push and no start: it starts the background settle. With nothing
/// recorded, and for a database that is not there, it starts nothing and
/// creates nothing.
#[test]
fn a_look_for_recorded_work_starts_the_background_settle() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, id) = removal_without_index_refresh(&dir, forget("a1", 2));
    let config = file_config(&dir);
    assert!(settle_later_if_pending_with(&config, SOON, SOON));
    wait_until("everything is settled", || pending_keys(&store).is_empty());
    wait_until("the thread has ended", || !settle_is_queued(&store));
    assert!(tantivy_hits(&dir, "okapi").is_empty());
    assert!(!in_hnsw(&dir, &id));
    assert_eq!(settle_threads(&store), 1);

    assert!(!settle_later_if_pending_with(&config, SOON, SOON));
    assert_eq!(settle_threads(&store), 1, "nothing recorded: no thread");

    let mut absent = config.clone();
    absent.database.path = dir.path().join("none.db").to_string_lossy().into_owned();
    assert!(!settle_later_if_pending_with(&absent, SOON, SOON));
    assert!(!dir.path().join("none.db").exists());
}

/// A look while a background settle is waiting leaves it alone: its
/// waits go on growing to the longest instead of starting over.
#[test]
fn a_look_does_not_wake_a_background_settle_that_is_waiting() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, _) = removal_without_index_refresh(&dir, forget("a1", 2));
    let reader = reader_on_the_log(&dir);
    let waits = || {
        SETTLE_WAITS
            .lock()
            .unwrap()
            .get(store.db_path())
            .cloned()
            .unwrap_or_default()
    };
    let ms = std::time::Duration::from_millis;
    let config = file_config(&dir);
    settle_later_with(&config, ms(5), ms(40));
    wait_until("six waits were chosen", || {
        assert!(!settle_later_if_pending_with(&config, ms(5), ms(40)));
        waits().len() >= 6
    });
    assert_eq!(
        waits()[..6],
        [ms(5), ms(10), ms(20), ms(40), ms(40), ms(40)]
    );
    assert_eq!(settle_threads(&store), 1);
    drop(reader);
    wait_until("the scrub is done", || pending_keys(&store).is_empty());
    wait_until("the thread has ended", || !settle_is_queued(&store));
}

/// An operator's removal that could not finish its index work says so
/// after its report, with a count and no id; one that finished says
/// nothing more.
#[test]
fn an_operator_removal_says_what_it_left_recorded() {
    use crate::hub::server::operate;
    use crate::store::sqlite::FAIL_TANTIVY_BATCH;
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    push(
        &store,
        A,
        vec![
            upsert("a1", 1, "the okapi fact"),
            upsert("a2", 2, "the quagga fact"),
        ],
    );
    let id = rows(
        &store,
        "SELECT g.memory_id FROM hub_groups g JOIN hub_uploads u USING (group_key)
          WHERE u.origin_id = 'a1'",
    )
    .remove(0);
    FAIL_TANTIVY_BATCH.with(|fail| fail.set(true));
    operate::forget_upload(&store, &config(), "name-0", "a1").unwrap();
    FAIL_TANTIVY_BATCH.with(|fail| fail.set(false));
    let said = operate::render_left_after(&store);
    assert!(said.starts_with("Still to do:"), "{said}");
    assert!(said.contains("1 memory"), "{said}");
    assert!(said.contains("scrub"), "{said}");
    assert!(said.contains("rein hub server status"), "{said}");
    assert!(!said.contains(&id), "{said}");

    operate::forget_upload(&store, &config(), "name-0", "a2").unwrap();
    assert_eq!(operate::render_left_after(&store), "");
}

#[test]
fn what_is_left_is_rendered_by_what_it_is() {
    assert_eq!(render_left(&Settled::default(), true), "");
    let unread = render_left(
        &Settled {
            unread: true,
            ..Settled::default()
        },
        true,
    );
    assert!(unread.contains("could not be read"), "{unread}");
    let scrub = render_left(
        &Settled {
            scrub_pending: true,
            ..Settled::default()
        },
        true,
    );
    assert!(
        scrub.contains("scrub") && !scrub.contains("memor"),
        "{scrub}"
    );
}

/// `rein hub server disable --purge` that could not finish its index work
/// leaves a database that is no hub any more: no push and no removal
/// command of a device can finish it there. What it prints names what
/// can: a server start, or the same command again, which then does it.
#[test]
fn what_a_purge_of_the_hub_left_is_finished_by_running_it_again() {
    use crate::hub::server::operate;
    use crate::store::sqlite::FAIL_TANTIVY_BATCH;
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    push(&store, A, vec![upsert("a1", 1, "the okapi fact")]);
    for name in ["name-0", "name-1"] {
        crate::hub::server::devices::revoke(&store, name).unwrap();
    }
    FAIL_TANTIVY_BATCH.with(|fail| fail.set(true));
    crate::hub::server::disable(&store, true).unwrap();
    FAIL_TANTIVY_BATCH.with(|fail| fail.set(false));
    assert!(!crate::hub::server::is_hub(store.conn()).unwrap());
    assert_eq!(tantivy_term_frequency(&dir, "okapi"), 1, "still indexed");
    let said = operate::render_left_after(&store);
    assert!(said.starts_with("Still to do:"), "{said}");
    assert!(said.contains("rein hub server disable --purge"), "{said}");
    assert!(said.contains("start of the server"), "{said}");
    assert!(!said.contains("push of a device"), "{said}");
    assert!(!said.contains("rein hub upload forget"), "{said}");
    let status = crate::hub::server::status(&store).unwrap().render();
    assert!(
        status.contains("rein hub server disable --purge"),
        "{status}"
    );

    crate::hub::server::disable(&store, true).unwrap();
    assert_eq!(pending_keys(&store), Vec::<String>::new());
    assert_eq!(tantivy_term_frequency(&dir, "okapi"), 0);
    assert_eq!(operate::render_left_after(&store), "");
}

/// A server start that could not finish what was recorded (a reader kept
/// the write-ahead log) hands it to the background settle, which tries
/// again until it is done.
#[test]
fn a_start_that_leaves_work_has_the_background_settle_try_again() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, _) = removal_without_index_refresh(&dir, forget("a1", 2));
    let reader = rusqlite::Connection::open(dir.path().join("hub.db")).unwrap();
    reader.execute_batch("BEGIN").unwrap();
    let _: i64 = reader
        .query_row("SELECT COUNT(*) FROM memories", [], |row| row.get(0))
        .unwrap();
    settle_at_start(&file_config(&dir));
    assert_eq!(pending_keys(&store), ["scrub_pending"]);
    assert!(settle_is_queued(&store), "handed to the background settle");
    reader.execute_batch("COMMIT").unwrap();
    wait_until("the scrub is done", || pending_keys(&store).is_empty());
    wait_until("the thread has ended", || !settle_is_queued(&store));
}

/// The files in the full-text index's directory that belong to a segment
/// (their name starts with a segment's id) and that `meta.json` does not
/// name: no search reads them, and nothing takes them away.
fn segment_files_the_index_does_not_name(dir: &tempfile::TempDir) -> Vec<String> {
    let index = dir.path().join("hub.tantivy");
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(index.join("meta.json")).unwrap()).unwrap();
    let named: Vec<String> = meta["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|segment| segment["segment_id"].as_str().unwrap().replace('-', ""))
        .collect();
    let mut orphans: Vec<String> = std::fs::read_dir(&index)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| {
            let stem = name.split('.').next().unwrap_or("");
            stem.len() == 32
                && stem.bytes().all(|b| b.is_ascii_hexdigit())
                && !named.iter().any(|id| id == stem)
        })
        .collect();
    orphans.sort();
    orphans
}

/// A process was killed between the two renames of a rebuild's swap: the
/// index directory is gone and the one that was moved aside holds a
/// document whose forget is recorded. A start puts that directory back
/// before it settles, so the forget is done on the index that holds the
/// document, not on a new empty one, and no directory keeps the document.
#[test]
fn a_start_after_an_interrupted_swap_settles_the_index_that_was_moved_aside() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, _) = removal_without_index_refresh(&dir, forget("a1", 2));
    assert_eq!(pending_keys(&store).len(), 2, "a refresh and the scrub");
    drop(store);
    let index = dir.path().join("hub.tantivy");
    let moved_aside = dir.path().join("hub.tantivy.old");
    std::fs::rename(&index, &moved_aside).unwrap();
    let orphan = dir.path().join("hub.tantivy.new");
    std::fs::create_dir(&orphan).unwrap();

    settle_at_start(&file_config(&dir));

    assert!(!moved_aside.exists(), "put back");
    assert!(!orphan.exists());
    assert_eq!(tantivy_term_frequency(&dir, "okapi"), 0);
    assert_eq!(pending_keys(&open(&dir)), Vec::<String>::new());
    // The restore asks for a rebuild.
    assert_eq!(dirty_markers(&dir), ["hub.tantivy.dirty"]);
}

/// A store that had the full-text index open before a rebuild put a new
/// one in its place writes into the one that is in place, and opens it
/// for that: a removal and an upload it settles afterwards are in the
/// index a search opens, what the rebuild indexed is still found, and no
/// file of the rebuilt segment is left in the directory unnamed, where a
/// forgotten document would outlive its scrub.
#[test]
fn a_store_that_had_the_index_open_before_a_rebuild_writes_the_new_one() {
    let dir = tempfile::TempDir::new().unwrap();
    let store = file_hub(&dir);
    push(
        &store,
        A,
        vec![
            upsert("a1", 1, "the okapi fact"),
            upsert("a3", 2, "the zebu fact"),
        ],
    );
    assert_eq!(tantivy_hits(&dir, "okapi").len(), 1);
    {
        let other = SqliteStore::new(&dir.path().join("hub.db"), "test-model", 8).unwrap();
        let rebuilt = crate::search::warmup::try_populate_tantivy(&other);
        assert!(
            matches!(
                rebuilt,
                crate::search::warmup::TantivyRebuildOutcome::Rebuilt { indexed: 2, .. }
            ),
            "{rebuilt:?}"
        );
    }
    assert_eq!(tantivy_hits(&dir, "okapi").len(), 1);
    assert_eq!(tantivy_hits(&dir, "zebu").len(), 1);
    push(
        &store,
        A,
        vec![forget("a1", 3), upsert("a2", 4, "the quagga fact")],
    );
    assert_eq!(pending_keys(&store), Vec::<String>::new());
    assert_eq!(dirty_markers(&dir), Vec::<String>::new());
    assert!(tantivy_hits(&dir, "okapi").is_empty());
    assert_eq!(tantivy_term_frequency(&dir, "okapi"), 0);
    assert_eq!(tantivy_hits(&dir, "quagga").len(), 1);
    assert_eq!(
        tantivy_hits(&dir, "zebu").len(),
        1,
        "what the rebuild wrote"
    );
    assert_eq!(
        segment_files_the_index_does_not_name(&dir),
        Vec::<String>::new()
    );

    // And after one more forget and its scrub.
    push(&store, A, vec![forget("a2", 5)]);
    assert_eq!(settle(&store), Settled::default());
    assert_eq!(tantivy_term_frequency(&dir, "quagga"), 0);
    assert_eq!(tantivy_hits(&dir, "zebu").len(), 1);
    assert_eq!(
        segment_files_the_index_does_not_name(&dir),
        Vec::<String>::new()
    );
}

/// Takes the lock on `name` in `dir` through an open file of its own, as
/// another process holds it; `flock(LOCK_UN)` or closing the file ends it.
#[cfg(unix)]
fn held_by_another(dir: &tempfile::TempDir, name: &str) -> std::fs::File {
    use std::os::unix::io::AsRawFd;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.path().join(name))
        .unwrap();
    assert_eq!(
        unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
        0
    );
    lock
}

/// While another process rebuilds the full-text index, a settle writes
/// neither index and waits for neither: Tantivy is not written and not
/// marked for another rebuild (the record has the work done again), and
/// the HNSW lock, which the same process may hold next for as long as its
/// rebuild takes, is not asked for. Once the rebuild is over a settle does
/// the work.
#[cfg(unix)]
#[test]
fn a_settle_during_a_rebuild_waits_for_no_index_and_marks_none() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, id) = removal_without_index_refresh(&dir, withdraw("a1", 2));
    let rebuilding = held_by_another(&dir, "hub.tantivy.rebuild.lock");
    let hnsw = held_by_another(&dir, "hub.usearch.lock");
    let path = dir.path().join("hub.db");
    let (done, settled) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let store = SqliteStore::new(&path, "test-model", 8).unwrap();
        let _ = done.send(settle(&store));
    });
    let left = settled.recv_timeout(std::time::Duration::from_secs(5));
    drop(hnsw);
    worker.join().unwrap();
    let left = left.expect("the settle waited for the HNSW lock");
    assert_eq!(left.reindex_pending, 1, "left recorded: {left:?}");
    assert_eq!(dirty_markers(&dir), Vec::<String>::new());
    assert_eq!(tantivy_hits(&dir, "okapi"), [id.clone()], "not written");
    assert!(in_hnsw(&dir, &id));
    drop(rebuilding);
    assert_eq!(settle(&store), Settled::default());
    assert!(tantivy_hits(&dir, "okapi").is_empty());
    assert!(!in_hnsw(&dir, &id));
}

/// A full-text index that could not be written for another reason than a
/// rebuild (here a write that fails) does not keep the vector index from
/// being brought up to date in the same pass. The record stays until both
/// are done.
#[test]
fn a_failed_full_text_write_does_not_keep_the_vector_index_waiting() {
    use crate::store::sqlite::FAIL_TANTIVY_BATCH;
    let dir = tempfile::TempDir::new().unwrap();
    let (store, id) = removal_without_index_refresh(&dir, withdraw("a1", 2));
    FAIL_TANTIVY_BATCH.with(|fail| fail.set(true));
    let left = settle(&store);
    FAIL_TANTIVY_BATCH.with(|fail| fail.set(false));
    assert_eq!(left.reindex_pending, 1, "left recorded: {left:?}");
    assert_eq!(tantivy_hits(&dir, "okapi"), [id.clone()], "not written");
    assert!(!in_hnsw(&dir, &id), "the vector index was written");
    assert_eq!(settle(&store), Settled::default());
    assert!(tantivy_hits(&dir, "okapi").is_empty());
    assert!(!in_hnsw(&dir, &id));
}

/// The scrub of a forget that finds a rebuild of the full-text index
/// running stays recorded and marks nothing; it is done once the rebuild
/// is over.
#[cfg(unix)]
#[test]
fn a_scrub_during_a_rebuild_stays_recorded_and_marks_nothing() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, _) = removal_without_index_refresh(&dir, forget("a1", 2));
    // The index work is done; the scrub is kept by a reader on the log.
    let reader = reader_on_the_log(&dir);
    let left = settle(&store);
    assert_eq!((left.reindex_pending, left.scrub_pending), (0, true));
    let rebuilding = held_by_another(&dir, "hub.tantivy.rebuild.lock");
    drop(reader);
    let left = settle(&store);
    assert_eq!((left.reindex_pending, left.scrub_pending), (0, true));
    assert_eq!(dirty_markers(&dir), Vec::<String>::new());
    drop(rebuilding);
    assert_eq!(settle(&store), Settled::default());
    assert_eq!(tantivy_term_frequency(&dir, "okapi"), 0);
}

/// An operator command does not wait for an HNSW lock another process
/// holds, neither between its batches nor in a try that is not its last:
/// it leaves the record and tries again, and a try that finds the lock
/// free does the work.
#[cfg(unix)]
#[test]
fn an_operator_settle_does_not_wait_for_the_hnsw_lock_before_its_last_try() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, id) = vector_dropped_without_index_refresh(&dir);
    drop(store);
    let hnsw = held_by_another(&dir, "hub.usearch.lock");
    let path = dir.path().join("hub.db");
    let (between, between_batches) = std::sync::mpsc::channel();
    let (slept, sleeps) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let store = SqliteStore::new(&path, "test-model", 8).unwrap();
        let _ = between.send(settle_indexes_only(&store));
        settle_retrying(
            &store,
            std::time::Duration::from_millis(10),
            std::time::Duration::from_secs(60),
            &mut std::time::Instant::now,
            &mut |wait| {
                let _ = slept.send(());
                std::thread::sleep(wait);
            },
        )
    });
    let patience = std::time::Duration::from_secs(5);
    let between_batches = between_batches.recv_timeout(patience);
    // Two tries that each went on to wait before the next.
    let tries = [sleeps.recv_timeout(patience), sleeps.recv_timeout(patience)];
    drop(hnsw);
    let left = worker.join().unwrap();
    let between_batches = between_batches.expect("the settle between batches waited");
    assert_eq!(between_batches.reindex_pending, 1, "{between_batches:?}");
    assert!(
        tries.iter().all(Result::is_ok),
        "a try that was not the last waited for the lock"
    );
    assert_eq!(left, Settled::default());
    assert!(!in_hnsw(&dir, &id));
    assert_eq!(dirty_markers(&dir), Vec::<String>::new());
}

/// The last try of an operator command, the only one when it has no time
/// to try again, waits for the HNSW lock until it is free.
#[cfg(unix)]
#[test]
fn the_last_try_of_an_operator_settle_waits_for_the_hnsw_lock() {
    let dir = tempfile::TempDir::new().unwrap();
    let (store, id) = vector_dropped_without_index_refresh(&dir);
    drop(store);
    let hnsw = held_by_another(&dir, "hub.usearch.lock");
    let path = dir.path().join("hub.db");
    let (began, has_begun) = std::sync::mpsc::channel();
    let (done, settled) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let store = SqliteStore::new(&path, "test-model", 8).unwrap();
        let _ = began.send(());
        let left = settle_retrying(
            &store,
            std::time::Duration::from_millis(10),
            std::time::Duration::ZERO,
            &mut std::time::Instant::now,
            &mut |_| panic!("a single try does not wait for another"),
        );
        let _ = done.send(left);
    });
    has_begun
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    let early = settled.recv_timeout(std::time::Duration::from_millis(300));
    drop(hnsw);
    worker.join().unwrap();
    assert!(early.is_err(), "it did not wait for the lock: {early:?}");
    assert_eq!(settled.recv().unwrap(), Settled::default());
    assert!(!in_hnsw(&dir, &id));
}
