use super::*;
use crate::hub::protocol::{
    PushItem, PushRequest, PushResult, PushStatus, WireContributor, HUB_PROTOCOL_VERSION,
};
use crate::hub::server::{devices, ingest};

const T1: &str = "2026-03-02T10:00:00+00:00";

/// A hub with the devices `laptop` and `desk`, as the commands make one.
pub(in crate::hub::server) struct Hub {
    pub store: SqliteStore,
    pub config: ReinConfig,
    pub laptop: String,
    pub desk: String,
    _dir: tempfile::TempDir,
}

pub(in crate::hub::server) fn hub() -> Hub {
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

pub(in crate::hub::server) fn upsert(
    origin_id: &str,
    rev: u64,
    content: &str,
    agent: &str,
) -> PushItem {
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
    pub(in crate::hub::server) fn push(
        &self,
        device_id: &str,
        items: Vec<PushItem>,
    ) -> Vec<PushResult> {
        let request = PushRequest {
            protocol: HUB_PROTOCOL_VERSION,
            items,
        };
        ingest::receive(&self.store, &self.config, device_id, &request)
            .unwrap()
            .results
    }

    pub(in crate::hub::server) fn rows(&self, sql: &str) -> Vec<String> {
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
    // Five full batches and one that finds nothing left; and after each
    // of the five, the short transaction that removes the records of its
    // finished index work.
    assert_eq!(begins() - before, 6 + 5);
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

// `rein hub server disable --purge`.

use crate::hub::server::{disable, is_hub, DisableOutcome, HubPurge};
use crate::types::traits::MemoryStore;

fn counts(hub: &Hub) -> Vec<String> {
    hub.rows(
        "SELECT (SELECT COUNT(*) FROM hub_devices) || ' devices, '
             || (SELECT COUNT(*) FROM hub_uploads) || ' uploads, '
             || (SELECT COUNT(*) FROM hub_upload_contributors) || ' contributors, '
             || (SELECT COUNT(*) FROM hub_groups) || ' groups, '
             || (SELECT COUNT(*) FROM memories) || ' memories, '
             || (SELECT COUNT(*) FROM memory_evidence) || ' evidence, '
             || (SELECT COUNT(*) FROM memory_provenance) || ' provenance, '
             || (SELECT COUNT(*) FROM memories_fts) || ' fts'",
    )
}

fn two_devices_with_uploads() -> Hub {
    let hub = hub();
    let shared = "The deploy needs the VPN.";
    hub.push(
        &hub.laptop,
        vec![
            upsert("o1", 1, shared, "codex"),
            upsert("o2", 1, "Releases are cut on Thursdays.", "codex"),
            upsert("o3", 1, "A note that is withdrawn.", "codex"),
        ],
    );
    hub.push(
        &hub.laptop,
        vec![PushItem::Withdraw {
            origin_id: "o3".into(),
            rev: 2,
        }],
    );
    hub.push(&hub.desk, vec![upsert("x1", 1, shared, "claude-code")]);
    assert_eq!(
        counts(&hub),
        [
            "2 devices, 4 uploads, 3 contributors, 2 groups, 2 memories, 2 evidence, \
          3 provenance, 2 fts"
        ]
    );
    hub
}

#[test]
fn disable_with_purge_is_refused_while_a_device_is_active() {
    let hub = two_devices_with_uploads();
    devices::revoke(&hub.store, "laptop").unwrap();
    let before = hub.dump();
    assert_eq!(
        refusal(disable(&hub.store, true)),
        crate::hub::server::DEVICES_ACTIVE
    );
    assert_eq!(hub.dump(), before);
    assert!(is_hub(hub.store.conn()).unwrap());
    assert!(crate::hub::server::SERVER_REFUSALS.contains(&crate::hub::server::DEVICES_ACTIVE));
}

#[test]
fn disable_with_purge_removes_everything_the_hub_holds_and_the_role() {
    let hub = two_devices_with_uploads();
    devices::revoke(&hub.store, "laptop").unwrap();
    devices::revoke(&hub.store, "desk").unwrap();
    let audit_before = hub.rows("SELECT COUNT(*) FROM hub_audit");

    let outcome = disable(&hub.store, true).unwrap();
    assert_eq!(
        outcome,
        DisableOutcome {
            purged: Some(HubPurge {
                devices: 2,
                uploads_held: 3,
                removal_records: 1,
                memories_removed: 2,
                memories_left: 0,
            })
        }
    );
    assert_eq!(
        counts(&hub),
        [
            "0 devices, 0 uploads, 0 contributors, 0 groups, 0 memories, 0 evidence, \
          0 provenance, 0 fts"
        ]
    );
    assert!(hub.rows("SELECT key FROM hub_state").is_empty());
    assert!(!is_hub(hub.store.conn()).unwrap());
    // The audit rows stay, with one `purge` row per device that had
    // uploads; they hold ids and no text.
    assert_eq!(
        hub.rows("SELECT COUNT(*) FROM hub_audit"),
        [(audit_before[0].parse::<i64>().unwrap() + 2).to_string()]
    );
    assert_eq!(
        hub.rows(
            "SELECT device_id, quote(origin_id), quote(rev) FROM hub_audit
              WHERE action = 'purge' ORDER BY seq"
        ),
        {
            let mut ids = [hub.laptop.clone(), hub.desk.clone()];
            ids.sort();
            ids.map(|id| format!("{id}|NULL|NULL"))
        }
    );
    let text = outcome.render();
    for expected in [
        "Removed 2 devices, 3 uploads, 1 records of removed uploads and 2 derived memories",
        "no longer a hub",
    ] {
        assert!(text.contains(expected), "{text}");
    }
    assert!(!text.contains("left in place"), "{text}");

    // An ordinary database again: a memory can be stored.
    hub.store
        .store(crate::hub::tests::memory(
            "deploys",
            "Stored after the hub was disabled.",
            crate::types::MemoryLayer::LTM,
        ))
        .unwrap();
}

/// A memory no group stands behind is nothing an upload derived: it is not
/// removed, and the outcome says so.
#[test]
fn disable_with_purge_leaves_a_memory_no_group_stands_behind_and_counts_it() {
    let hub = two_devices_with_uploads();
    devices::revoke(&hub.store, "laptop").unwrap();
    devices::revoke(&hub.store, "desk").unwrap();
    hub.store
        .conn()
        .execute(
            "INSERT INTO memories (id, layer, topic, summary, content, importance, source,
                                   strength, decay_lambda, created_at, updated_at, last_accessed)
             VALUES ('stray', 'LTM', 'notes', 's', 'A stray memory.', 'medium', 'manual', 1.0,
                     0.0, '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00',
                     '2026-01-01T00:00:00+00:00')",
            [],
        )
        .unwrap();
    let outcome = disable(&hub.store, true).unwrap();
    let purged = outcome.purged.unwrap();
    assert_eq!((purged.memories_removed, purged.memories_left), (2, 1));
    assert_eq!(hub.memories(), ["A stray memory."]);
    assert!(!is_hub(hub.store.conn()).unwrap());
    assert!(outcome
        .render()
        .contains("1 memories that no upload stood behind were left in place"));
}

#[test]
fn disable_with_purge_that_fails_changes_nothing() {
    let hub = two_devices_with_uploads();
    devices::revoke(&hub.store, "laptop").unwrap();
    devices::revoke(&hub.store, "desk").unwrap();
    let before = hub.dump();
    hub.store
        .conn()
        .execute_batch(
            "CREATE TRIGGER stuck BEFORE DELETE ON hub_devices
             BEGIN SELECT RAISE(ABORT, 'stuck'); END",
        )
        .unwrap();
    let error = disable(&hub.store, true).unwrap_err();
    assert!(matches!(error, ReinError::Database(_)), "{error:?}");
    hub.store
        .conn()
        .execute_batch("DROP TRIGGER stuck")
        .unwrap();
    assert_eq!(hub.dump(), before);
    assert!(is_hub(hub.store.conn()).unwrap());
    hub.assert_verified();
}

#[test]
fn disable_with_purge_works_on_a_hub_that_holds_nothing_and_on_no_hub_at_all() {
    let hub = hub();
    devices::revoke(&hub.store, "laptop").unwrap();
    devices::revoke(&hub.store, "desk").unwrap();
    let purged = disable(&hub.store, true).unwrap().purged.unwrap();
    assert_eq!(
        purged,
        HubPurge {
            devices: 2,
            ..HubPurge::default()
        }
    );
    assert!(!is_hub(hub.store.conn()).unwrap());
    // Not a hub: nothing to remove, no error.
    let again = disable(&hub.store, true).unwrap().purged.unwrap();
    assert_eq!(again, HubPurge::default());
    // A hub whose role was lost is purged by its rows.
    let lost = two_devices_with_uploads();
    crate::hub::state::remove(lost.store.conn(), crate::hub::state::KEY_ROLE).unwrap();
    devices::revoke(&lost.store, "laptop").unwrap();
    devices::revoke(&lost.store, "desk").unwrap();
    assert!(is_hub(lost.store.conn()).unwrap());
    disable(&lost.store, true).unwrap();
    assert!(!is_hub(lost.store.conn()).unwrap());
}

/// A command that refuses changes nothing: not the full-text index's
/// delete mode either, which is stored in the database.
#[test]
fn the_operators_commands_leave_a_database_that_is_not_a_hub_as_it_was() {
    let store = SqliteStore::in_memory().unwrap();
    let config = ReinConfig::default();
    let fts_mode = |store: &SqliteStore| -> Option<i64> {
        use rusqlite::OptionalExtension;
        store
            .conn()
            .query_row(
                "SELECT v FROM memories_fts_config WHERE k = 'secure-delete'",
                [],
                |row| row.get(0),
            )
            .optional()
            .unwrap()
    };
    let before = fts_mode(&store);
    assert_ne!(before, Some(1));
    assert_eq!(
        refusal(forget_upload(&store, &config, "laptop", "o1")),
        NO_SUCH_DEVICE
    );
    assert_eq!(fts_mode(&store), before, "upload forget");
    assert_eq!(
        refusal(purge_device(&store, &config, "laptop")),
        NO_SUCH_DEVICE
    );
    assert_eq!(fts_mode(&store), before, "device purge");
    assert_eq!(
        disable(&store, true).unwrap().purged,
        Some(HubPurge::default())
    );
    assert_eq!(fts_mode(&store), before, "disable --purge");
}

/// M5: a command that refuses on a hub leaves the full-text index's
/// delete mode as it was; one that removes something sets it.
#[test]
fn a_refused_command_does_not_store_the_delete_mode() {
    let hub = hub();
    let mode = |hub: &Hub| hub.rows("SELECT v FROM memories_fts_config WHERE k = 'secure-delete'");
    assert_eq!(mode(&hub), Vec::<String>::new(), "a fresh hub has none");
    // Seeded without a push, which sets the mode itself.
    hub.store
        .conn()
        .execute(
            "INSERT INTO hub_uploads (device_id, origin_id, rev, state, received_at, removed_at)
             VALUES (?1, 'gone', 3, 'forgotten', 't', 't')",
            [&hub.laptop],
        )
        .unwrap();
    refusal(forget_upload(&hub.store, &hub.config, "nobody", "o1"));
    refusal(forget_upload(&hub.store, &hub.config, "laptop", "unknown"));
    assert!(
        forget_upload(&hub.store, &hub.config, "laptop", "gone")
            .unwrap()
            .already
    );
    refusal(purge_device(&hub.store, &hub.config, "nobody"));
    refusal(purge_device(&hub.store, &hub.config, "laptop"));
    refusal(crate::hub::server::disable(&hub.store, true));
    assert_eq!(mode(&hub), Vec::<String>::new(), "nothing was removed");

    devices::revoke(&hub.store, "laptop").unwrap();
    purge_device(&hub.store, &hub.config, "laptop").unwrap();
    assert_eq!(mode(&hub), ["1"]);
}
