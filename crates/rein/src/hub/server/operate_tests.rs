use super::*;
use crate::hub::protocol::{
    PushItem, PushRequest, PushResult, PushStatus, WireContributor, HUB_PROTOCOL_VERSION,
};
use crate::hub::server::{devices, ingest};

const T1: &str = "2026-03-02T10:00:00+00:00";

/// A hub with the devices `laptop` and `desk`, as the commands make one.
pub(super) struct Hub {
    pub store: SqliteStore,
    pub config: ReinConfig,
    pub laptop: String,
    pub desk: String,
    _dir: tempfile::TempDir,
}

pub(super) fn hub() -> Hub {
    let dir = tempfile::TempDir::new().unwrap();
    let mut config = ReinConfig::default();
    config.database.path = dir.path().join("hub.db").to_string_lossy().into_owned();
    config.hooks.buffer_dir = dir.path().join("buffer").to_string_lossy().into_owned();
    config.embedding.provider = "none".to_string();
    config.embedding.dimensions = 8;
    let store = SqliteStore::in_memory().unwrap();
    crate::hub::server::enable(&store, &config).unwrap();
    let laptop = devices::add(&store, "laptop").unwrap().device_id;
    let desk = devices::add(&store, "desk").unwrap().device_id;
    Hub {
        store,
        config,
        laptop,
        desk,
        _dir: dir,
    }
}

pub(super) fn upsert(origin_id: &str, rev: u64, content: &str, agent: &str) -> PushItem {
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
        layer: "LTM".into(),
        source: "hook".into(),
        created_at: T1.into(),
        updated_at: T1.into(),
        contributors: vec![WireContributor {
            agent: agent.into(),
            project: format!("{agent}-project"),
            origin: "hook".into(),
            first_seen: T1.into(),
            last_seen: T1.into(),
        }],
    }
}

impl Hub {
    pub(super) fn push(&self, device_id: &str, items: Vec<PushItem>) -> Vec<PushResult> {
        let request = PushRequest {
            protocol: HUB_PROTOCOL_VERSION,
            items,
        };
        ingest::receive(&self.store, &self.config, device_id, &request)
            .unwrap()
            .results
    }

    pub(super) fn rows(&self, sql: &str) -> Vec<String> {
        let mut stmt = self.store.conn().prepare(sql).unwrap();
        let columns = stmt.column_count();
        let rows = stmt
            .query_map([], |row| {
                let mut out = Vec::new();
                for column in 0..columns {
                    out.push(match row.get_ref(column)? {
                        rusqlite::types::ValueRef::Null => "NULL".to_string(),
                        rusqlite::types::ValueRef::Integer(n) => n.to_string(),
                        rusqlite::types::ValueRef::Real(n) => n.to_string(),
                        rusqlite::types::ValueRef::Text(text) => {
                            String::from_utf8_lossy(text).into_owned()
                        }
                        rusqlite::types::ValueRef::Blob(_) => "<blob>".to_string(),
                    });
                }
                Ok(out.join("|"))
            })
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        rows
    }

    /// Everything the commands here may change.
    fn dump(&self) -> Vec<String> {
        let mut all = Vec::new();
        for sql in [
            "SELECT 'upload', device_id, origin_id, rev, state, content FROM hub_uploads
              ORDER BY device_id, origin_id",
            "SELECT 'contributor', device_id, origin_id, agent FROM hub_upload_contributors
              ORDER BY 2, 3, 4",
            "SELECT 'group', group_key, memory_id FROM hub_groups ORDER BY 2",
            "SELECT 'audit', seq, device_id, origin_id, action, rev FROM hub_audit ORDER BY seq",
            "SELECT 'device', device_id, name, revoked_at IS NOT NULL FROM hub_devices ORDER BY 2",
            "SELECT 'memory', id, content FROM memories ORDER BY id",
            "SELECT 'provenance', memory_id, agent FROM memory_provenance ORDER BY 2, 3",
        ] {
            all.extend(self.rows(sql));
        }
        all
    }

    fn upload(&self, device_id: &str, origin_id: &str) -> Option<String> {
        self.rows(&format!(
            "SELECT state, rev, quote(content), quote(topic), quote(group_key) FROM hub_uploads
              WHERE device_id = '{device_id}' AND origin_id = '{origin_id}'"
        ))
        .pop()
    }

    fn audit(&self) -> Vec<String> {
        self.rows(
            "SELECT d.name, quote(a.origin_id), a.action, quote(a.rev)
               FROM hub_audit a JOIN hub_devices d USING (device_id)
              WHERE a.action NOT IN ('add', 'revoke') ORDER BY a.seq",
        )
    }

    fn memories(&self) -> Vec<String> {
        self.rows("SELECT content FROM memories ORDER BY content")
    }

    fn agents_of(&self, content: &str) -> Vec<String> {
        self.rows(&format!(
            "SELECT p.agent FROM memory_provenance p JOIN memories m ON m.id = p.memory_id
              WHERE m.content = '{content}' ORDER BY 1"
        ))
    }

    fn assert_verified(&self) {
        let report = ingest::verify(&self.store).unwrap();
        assert!(report.is_clean(), "{report:?}");
    }
}

fn refusal(result: ReinResult<impl std::fmt::Debug>) -> String {
    match result {
        Err(ReinError::Config(text)) => text,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

fn statuses(results: &[PushResult]) -> Vec<PushStatus> {
    results.iter().map(|result| result.status).collect()
}

#[test]
fn an_operator_forget_leaves_a_record_without_text_an_audit_row_and_no_memory() {
    let hub = hub();
    hub.push(
        &hub.laptop,
        vec![
            upsert("o1", 3, "The deploy needs the VPN.", "codex"),
            upsert("o2", 4, "Releases are cut on Thursdays.", "codex"),
        ],
    );
    let outcome = forget_upload(&hub.store, &hub.config, "laptop", "o1").unwrap();
    assert_eq!(
        outcome,
        ForgetOutcome {
            already: false,
            memory: MemoryAfter::Removed
        }
    );
    // The record keeps the id and the rev the device drew, and no text.
    assert_eq!(
        hub.upload(&hub.laptop, "o1").as_deref(),
        Some("forgotten|3|NULL|NULL|NULL")
    );
    assert!(hub
        .rows("SELECT 1 FROM hub_upload_contributors WHERE origin_id = 'o1'")
        .is_empty());
    assert_eq!(hub.audit(), ["laptop|'o1'|forget|3"]);
    assert_eq!(hub.memories(), ["Releases are cut on Thursdays."]);
    assert_eq!(hub.rows("SELECT COUNT(*) FROM hub_groups"), ["1"]);
    hub.assert_verified();
    assert!(render_forgotten(outcome).contains("the memory is removed"));
}

#[test]
fn an_operator_forget_keeps_the_memory_another_device_also_uploaded() {
    let hub = hub();
    let text = "The deploy needs the VPN.";
    hub.push(&hub.laptop, vec![upsert("o1", 1, text, "codex")]);
    hub.push(&hub.desk, vec![upsert("x9", 1, text, "claude-code")]);
    assert_eq!(hub.agents_of(text), ["claude-code", "codex"]);

    let outcome = forget_upload(&hub.store, &hub.config, "laptop", "o1").unwrap();
    assert_eq!(outcome.memory, MemoryAfter::HeldByOthers);
    assert_eq!(hub.memories(), [text]);
    assert_eq!(
        hub.agents_of(text),
        ["claude-code"],
        "attributed to the device that is left only"
    );
    assert_eq!(
        hub.upload(&hub.desk, "x9").map(|row| row[..6].to_string()),
        Some("held|1".to_string())
    );
    hub.assert_verified();
    assert!(render_forgotten(outcome).contains("the memory stays"));
}

#[test]
fn an_operator_forget_upgrades_a_withdrawn_upload_and_a_second_one_changes_nothing() {
    let hub = hub();
    hub.push(
        &hub.laptop,
        vec![upsert("o1", 1, "The deploy needs the VPN.", "codex")],
    );
    hub.push(
        &hub.laptop,
        vec![PushItem::Withdraw {
            origin_id: "o1".into(),
            rev: 2,
        }],
    );
    assert!(hub.audit().is_empty());
    let outcome = forget_upload(&hub.store, &hub.config, "laptop", "o1").unwrap();
    assert_eq!(
        outcome,
        ForgetOutcome {
            already: false,
            memory: MemoryAfter::Untouched
        }
    );
    assert_eq!(
        hub.upload(&hub.laptop, "o1").as_deref(),
        Some("forgotten|2|NULL|NULL|NULL")
    );
    assert_eq!(hub.audit(), ["laptop|'o1'|forget|2"]);

    let before = hub.dump();
    let again = forget_upload(&hub.store, &hub.config, "laptop", "o1").unwrap();
    assert!(again.already);
    assert_eq!(hub.dump(), before, "nothing written, no second audit row");
    assert!(render_forgotten(again).contains("already forgotten"));
}

/// The operator draws no revision: the device's own numbering goes on.
#[test]
fn after_an_operator_forget_a_replay_is_stale_and_a_new_upload_is_applied_and_audited() {
    let hub = hub();
    let text = "The deploy needs the VPN.";
    hub.push(&hub.laptop, vec![upsert("o1", 3, text, "codex")]);
    forget_upload(&hub.store, &hub.config, "laptop", "o1").unwrap();

    let replay = hub.push(&hub.laptop, vec![upsert("o1", 3, text, "codex")]);
    assert_eq!(statuses(&replay), [PushStatus::Stale]);
    assert!(hub.memories().is_empty());

    let again = hub.push(&hub.laptop, vec![upsert("o1", 4, text, "codex")]);
    assert_eq!(statuses(&again), [PushStatus::Stored]);
    assert_eq!(hub.memories(), [text]);
    assert_eq!(
        hub.audit(),
        [
            "laptop|'o1'|forget|3",
            "laptop|'o1'|reupload_after_forget|4"
        ]
    );
}

#[test]
fn an_operator_forget_works_for_a_revoked_device() {
    let hub = hub();
    hub.push(
        &hub.laptop,
        vec![upsert("o1", 1, "The deploy needs the VPN.", "codex")],
    );
    devices::revoke(&hub.store, "laptop").unwrap();
    forget_upload(&hub.store, &hub.config, "laptop", "o1").unwrap();
    assert!(hub.memories().is_empty());
}

#[test]
fn an_operator_forget_refuses_an_unknown_device_or_upload_and_writes_nothing() {
    let hub = hub();
    hub.push(
        &hub.laptop,
        vec![upsert("o1", 1, "The deploy needs the VPN.", "codex")],
    );
    let before = hub.dump();
    assert_eq!(
        refusal(forget_upload(&hub.store, &hub.config, "phone", "o1")),
        NO_SUCH_DEVICE
    );
    // The id belongs to another device.
    assert_eq!(
        refusal(forget_upload(&hub.store, &hub.config, "desk", "o1")),
        NO_SUCH_UPLOAD
    );
    assert_eq!(
        refusal(forget_upload(&hub.store, &hub.config, "laptop", "o2")),
        NO_SUCH_UPLOAD
    );
    // The device's id is not its name.
    assert_eq!(
        refusal(forget_upload(&hub.store, &hub.config, &hub.laptop, "o1")),
        NO_SUCH_DEVICE
    );
    assert_eq!(hub.dump(), before);
}

#[test]
fn a_purge_removes_every_record_of_a_revoked_device_and_rederives_what_others_share() {
    let hub = hub();
    let shared = "The deploy needs the VPN.";
    let own = "Releases are cut on Thursdays.";
    let others = "The staging database is refreshed nightly.";
    hub.push(
        &hub.laptop,
        vec![
            upsert("o1", 1, shared, "codex"),
            upsert("o2", 1, own, "codex"),
            upsert("o3", 1, "A note that is withdrawn.", "codex"),
            upsert("o4", 1, "A note that is forgotten.", "codex"),
        ],
    );
    hub.push(
        &hub.laptop,
        vec![
            PushItem::Withdraw {
                origin_id: "o3".into(),
                rev: 2,
            },
            PushItem::Forget {
                origin_id: "o4".into(),
                rev: 2,
            },
        ],
    );
    hub.push(
        &hub.desk,
        vec![
            upsert("x1", 1, shared, "claude-code"),
            upsert("x2", 1, others, "claude-code"),
        ],
    );
    let desk_before = hub.rows(&format!(
        "SELECT origin_id, rev, state, content FROM hub_uploads WHERE device_id = '{}'
          ORDER BY 1",
        hub.desk
    ));
    let audit_before = hub.audit();
    assert_eq!(audit_before, ["laptop|'o4'|forget|2"]);

    // An active device is not purged.
    let before = hub.dump();
    assert_eq!(
        refusal(purge_device(&hub.store, &hub.config, "laptop")),
        NOT_REVOKED
    );
    assert_eq!(
        refusal(purge_device(&hub.store, &hub.config, "phone")),
        NO_SUCH_DEVICE
    );
    assert_eq!(hub.dump(), before);

    devices::revoke(&hub.store, "laptop").unwrap();
    let outcome = purge_device(&hub.store, &hub.config, "laptop").unwrap();
    assert_eq!(
        outcome,
        PurgeOutcome {
            uploads_held: 2,
            removal_records: 2,
            memories_removed: 1,
            memories_kept: 1,
        }
    );
    assert!(hub
        .rows(&format!(
            "SELECT 1 FROM hub_uploads WHERE device_id = '{0}'
             UNION ALL SELECT 1 FROM hub_upload_contributors WHERE device_id = '{0}'",
            hub.laptop
        ))
        .is_empty());
    assert_eq!(hub.memories(), [shared, others]);
    assert_eq!(hub.agents_of(shared), ["claude-code"]);
    assert_eq!(
        hub.rows(&format!(
            "SELECT origin_id, rev, state, content FROM hub_uploads WHERE device_id = '{}'
              ORDER BY 1",
            hub.desk
        )),
        desk_before,
        "the other device's records are as they were"
    );
    // One audit row for the purge, naming the device and nothing else; the
    // earlier rows stay.
    assert_eq!(
        hub.audit(),
        ["laptop|'o4'|forget|2", "laptop|NULL|purge|NULL"]
    );
    // The device's row stays, revoked: its name is not free again.
    assert_eq!(
        hub.rows("SELECT name, revoked_at IS NOT NULL FROM hub_devices ORDER BY 1"),
        ["desk|0", "laptop|1"]
    );
    hub.assert_verified();
    let text = render_purged(outcome);
    assert!(text.contains("Removed 2 uploads and 2 records"), "{text}");

    // Again: nothing left to remove, nothing written.
    let before = hub.dump();
    let again = purge_device(&hub.store, &hub.config, "laptop").unwrap();
    assert_eq!(again, PurgeOutcome::default());
    assert_eq!(hub.dump(), before);
    assert!(render_purged(again).contains("Nothing was changed"));
}

/// A failure in the first transaction leaves every record and every
/// memory as it was.
#[test]
fn a_purge_that_fails_at_once_changes_nothing() {
    let hub = hub();
    hub.push(
        &hub.laptop,
        vec![
            upsert("o1", 1, "The deploy needs the VPN.", "codex"),
            upsert("o2", 1, "Releases are cut on Thursdays.", "codex"),
        ],
    );
    devices::revoke(&hub.store, "laptop").unwrap();
    let before = hub.dump();
    // The audit row cannot be written.
    hub.store
        .conn()
        .execute_batch(
            "CREATE TRIGGER no_purge_audit BEFORE INSERT ON hub_audit
             WHEN new.action = 'purge' BEGIN SELECT RAISE(ABORT, 'no audit'); END",
        )
        .unwrap();
    let error = purge_device(&hub.store, &hub.config, "laptop").unwrap_err();
    assert!(matches!(error, ReinError::Database(_)), "{error:?}");
    hub.store
        .conn()
        .execute_batch("DROP TRIGGER no_purge_audit")
        .unwrap();
    assert_eq!(hub.dump(), before);
    hub.assert_verified();
}

fn numbered(hub: &Hub, device_id: &str, count: u64, agent: &str) {
    for chunk in 0..count.div_ceil(500) {
        let items = (chunk * 500..count.min((chunk + 1) * 500))
            .map(|n| upsert(&format!("o{n:05}"), 1, &format!("note number {n}"), agent))
            .collect();
        hub.push(device_id, items);
    }
}

/// A purge works in batches. One that fails part-way has removed the
/// batches before the failure, the hub is what its records derive to, and
/// a second run removes the rest.
#[test]
fn a_purge_that_fails_part_way_leaves_a_hub_that_verifies_and_is_finished_by_a_rerun() {
    let hub = hub();
    let count = (2 * PURGE_BATCH + 5) as u64;
    numbered(&hub, &hub.laptop, count, "codex");
    // The same text under a second id, in the last batch: one memory.
    hub.push(
        &hub.laptop,
        vec![upsert("o99999", 1, "note number 3", "codex")],
    );
    hub.push(
        &hub.desk,
        vec![upsert("x1", 1, "note number 7", "claude-code")],
    );
    devices::revoke(&hub.store, "laptop").unwrap();
    // The first upload of the second batch cannot be deleted.
    let stuck = format!("o{:05}", PURGE_BATCH);
    hub.store
        .conn()
        .execute_batch(&format!(
            "CREATE TRIGGER stuck BEFORE DELETE ON hub_uploads
             WHEN old.origin_id = '{stuck}' BEGIN SELECT RAISE(ABORT, 'stuck'); END"
        ))
        .unwrap();
    let error = purge_device(&hub.store, &hub.config, "laptop").unwrap_err();
    assert!(matches!(error, ReinError::Database(_)), "{error:?}");
    let left = || {
        hub.rows(&format!(
            "SELECT COUNT(*) FROM hub_uploads WHERE device_id = '{}'",
            hub.laptop
        ))
    };
    assert_eq!(left(), [(PURGE_BATCH + 6).to_string()]);
    hub.assert_verified();
    assert_eq!(hub.audit(), ["laptop|NULL|purge|NULL"]);
    // The memory two of its uploads stand behind is still there: one of
    // them is in a batch that was not removed.
    assert!(hub.memories().contains(&"note number 3".to_string()));

    hub.store
        .conn()
        .execute_batch("DROP TRIGGER stuck")
        .unwrap();
    let outcome = purge_device(&hub.store, &hub.config, "laptop").unwrap();
    assert_eq!(
        outcome,
        PurgeOutcome {
            uploads_held: PURGE_BATCH + 6,
            removal_records: 0,
            // The memory the other device shares was counted by the
            // first run, which removed this device's upload of it.
            memories_removed: PURGE_BATCH + 6,
            memories_kept: 0,
        }
    );
    assert_eq!(left(), ["0"]);
    assert_eq!(hub.memories(), ["note number 7"]);
    assert_eq!(
        hub.audit(),
        ["laptop|NULL|purge|NULL", "laptop|NULL|purge|NULL"]
    );
    hub.assert_verified();
}

/// A memory two uploads of the purged device stand behind, removed in
/// different batches, is counted once.
#[test]
fn a_purge_counts_a_memory_once_whatever_batches_its_uploads_are_in() {
    let hub = hub();
    numbered(&hub, &hub.laptop, PURGE_BATCH as u64, "codex");
    hub.push(
        &hub.laptop,
        vec![upsert("o99999", 1, "note number 3", "codex")],
    );
    devices::revoke(&hub.store, "laptop").unwrap();
    let outcome = purge_device(&hub.store, &hub.config, "laptop").unwrap();
    assert_eq!(
        outcome,
        PurgeOutcome {
            uploads_held: PURGE_BATCH + 1,
            removal_records: 0,
            memories_removed: PURGE_BATCH,
            memories_kept: 0,
        }
    );
    assert!(hub.memories().is_empty());
}

/// A purge takes the write lock once per batch, not once for the whole
/// device: a device that pushes meanwhile waits for one batch.
#[test]
fn a_purge_is_one_transaction_per_batch() {
    let hub = hub();
    let count = 5 * PURGE_BATCH;
    numbered(&hub, &hub.laptop, count as u64, "codex");
    hub.push(
        &hub.desk,
        vec![upsert("x1", 1, "note number 7", "claude-code")],
    );
    devices::revoke(&hub.store, "laptop").unwrap();
    let begins = || crate::hub::outbox::IMMEDIATE_BEGINS.with(|count| count.get());
    let before = begins();
    let outcome = purge_device(&hub.store, &hub.config, "laptop").unwrap();
    assert_eq!(
        outcome,
        PurgeOutcome {
            uploads_held: count,
            removal_records: 0,
            memories_removed: count - 1,
            memories_kept: 1,
        }
    );
    assert_eq!(hub.memories(), ["note number 7"]);
    hub.assert_verified();
    // Five full batches, and one that finds nothing left.
    assert_eq!(begins() - before, 6);
}

#[test]
fn a_refusal_is_shown_as_it_is_and_any_other_failure_by_kind_only() {
    for text in OPERATE_REFUSALS {
        let shown = render_failure("device purge", &ReinError::Config(text.to_string()));
        assert!(shown.contains(text), "{shown}");
    }
    let path = "/Users/someone/.rein/memories.db";
    let shown = render_failure("upload forget", &ReinError::Config(path.to_string()));
    assert!(!shown.contains(path), "{shown}");
    assert!(shown.contains("hub upload forget failed with a local config error"));
}
