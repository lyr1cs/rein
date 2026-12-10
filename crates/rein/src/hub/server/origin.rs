//! Who uploaded a hub memory: the read path behind `rein hub origin`.
//!
//! A hub memory stands for the group of held uploads that share its text.
//! [`origin`] lists those uploads, each with the device that pushed it and
//! the contributors that device recorded for it. It reads the upload
//! records (`hub_uploads`, `hub_upload_contributors`, `hub_devices`), not
//! the memory's own provenance rows: those are the union over all devices
//! and do not say which device a contributor came from.

use super::ingest;
use crate::store::SqliteStore;
use crate::types::error::{ReinError, ReinResult};
use rusqlite::OptionalExtension;
use serde::Serialize;

const NOT_A_HUB: &str = "this database is not a hub: its memories were not uploaded by devices";
const NO_SUCH_MEMORY: &str = "no memory has this id";
const NO_GROUP: &str = "this memory was not derived from uploads: no group of upload records \
stands behind it (`rein hub server verify` counts such memories)";

/// Every sentence [`origin`] refuses with by its own decision. Each is
/// fixed text that names no id or stored value.
pub const ORIGIN_REFUSALS: [&str; 3] = [NOT_A_HUB, NO_SUCH_MEMORY, NO_GROUP];

/// One contributor a device recorded for an upload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct OriginContributor {
    /// The agent's label; empty when the device did not know it.
    pub agent: String,
    /// The project; empty when the device did not know it.
    pub project: String,
    /// How the device established this entry: `hook`, `local`, `client`,
    /// `claimed` or `backfill` (see `store/provenance.rs`).
    pub origin: String,
    pub first_seen: String,
    pub last_seen: String,
}

/// One held upload behind a memory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct OriginUpload {
    pub device_id: String,
    /// The operator's name for the device; `None` when `hub_devices` has
    /// no row for the id.
    pub device_name: Option<String>,
    /// When the device was revoked, if it was.
    pub device_revoked_at: Option<String>,
    /// The memory's id on the device. With the device's name it is what
    /// `rein hub upload forget` takes.
    pub origin_id: String,
    pub rev: i64,
    /// When the hub received this revision.
    pub received_at: String,
    /// When the device wrote the memory, and last changed it.
    pub created_at: String,
    pub updated_at: String,
    /// Ordered by agent, project and origin. Empty when the device
    /// recorded nobody.
    pub contributors: Vec<OriginContributor>,
}

/// The uploads behind one hub memory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct OriginReport {
    pub memory_id: String,
    /// Ordered by device name, then upload id.
    pub uploads: Vec<OriginUpload>,
}

/// The held uploads the memory `memory_id` stands for, with their devices
/// and contributors. Reads only, in one read transaction.
///
/// Refused on a database that is not a hub, for an id no memory has, and
/// for a memory no group stands behind.
pub fn origin(store: &SqliteStore, memory_id: &str) -> ReinResult<OriginReport> {
    let conn = store.conn();
    let own = conn.is_autocommit();
    if own {
        conn.execute_batch("BEGIN")?;
    }
    let report = origin_in_snapshot(store, memory_id);
    if own {
        let _ = conn.execute_batch("COMMIT");
    }
    report
}

fn origin_in_snapshot(store: &SqliteStore, memory_id: &str) -> ReinResult<OriginReport> {
    let conn = store.conn();
    let refuse = |text: &str| ReinError::Config(text.into());
    if !super::is_hub(conn)? {
        return Err(refuse(NOT_A_HUB));
    }
    let group_key: Option<String> = conn
        .query_row(
            "SELECT group_key FROM hub_groups WHERE memory_id = ?1",
            rusqlite::params![memory_id],
            |row| row.get(0),
        )
        .optional()?;
    let Some(group_key) = group_key else {
        let exists: bool = conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM memories WHERE id = ?1)",
            rusqlite::params![memory_id],
            |row| row.get(0),
        )?;
        return Err(refuse(if exists { NO_GROUP } else { NO_SUCH_MEMORY }));
    };
    // The device row is joined from the left: an upload is listed also
    // when its device's row is gone. Contributors are read per upload, so
    // an upload without any is listed too.
    let mut stmt = conn.prepare(
        "SELECT u.device_id, d.name, d.revoked_at, u.origin_id, u.rev, u.received_at,
                u.created_at, u.updated_at
           FROM hub_uploads u LEFT JOIN hub_devices d ON d.device_id = u.device_id
          WHERE u.group_key = ?1 AND u.state = 'held'
          ORDER BY COALESCE(d.name, u.device_id), u.device_id, u.origin_id",
    )?;
    let mut uploads = stmt
        .query_map(rusqlite::params![group_key], |row| {
            Ok(OriginUpload {
                device_id: row.get(0)?,
                device_name: row.get(1)?,
                device_revoked_at: row.get(2)?,
                origin_id: row.get(3)?,
                rev: row.get(4)?,
                received_at: row.get(5)?,
                created_at: row.get::<_, Option<String>>(6)?.unwrap_or_default(),
                updated_at: row.get::<_, Option<String>>(7)?.unwrap_or_default(),
                contributors: Vec::new(),
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    for upload in &mut uploads {
        upload.contributors =
            ingest::read_contributors(conn, &upload.device_id, &upload.origin_id)?
                .into_iter()
                .map(|who| OriginContributor {
                    agent: who.agent,
                    project: who.project,
                    origin: who.origin,
                    first_seen: who.first_seen,
                    last_seen: who.last_seen,
                })
                .collect();
    }
    Ok(OriginReport {
        memory_id: memory_id.to_string(),
        uploads,
    })
}

impl OriginReport {
    /// What `rein hub origin` prints. Every value a device supplied, and
    /// every stored value next to it, goes through `printable`: the upload
    /// id, the agent, the project and the origin are whatever the device
    /// sent, within the lengths the hub accepts.
    pub fn render(&self) -> String {
        use super::printable;
        let mut devices: Vec<&str> = self.uploads.iter().map(|u| u.device_id.as_str()).collect();
        devices.dedup();
        let mut out = format!(
            "Memory {} stands for {} from {}.\n",
            self.memory_id,
            plural(self.uploads.len(), "upload"),
            plural(devices.len(), "device"),
        );
        if self.uploads.is_empty() {
            out.push_str(
                "No upload record stands behind it any more (`rein hub server verify` reports \
                 this).\n",
            );
            return out;
        }
        let mut last_device: Option<&str> = None;
        for upload in &self.uploads {
            if last_device != Some(upload.device_id.as_str()) {
                last_device = Some(upload.device_id.as_str());
                let state = match &upload.device_revoked_at {
                    Some(at) => format!("revoked {}", printable(at)),
                    None => "active".to_string(),
                };
                out.push_str(&format!(
                    "\nDevice {} (id {}, {state})\n",
                    printable(upload.device_name.as_deref().unwrap_or("(no device row)")),
                    printable(&upload.device_id),
                ));
            }
            out.push_str(&format!(
                "  upload {}, revision {}, received {}\n    written {} and last changed {} on \
                 the device\n",
                printable(&upload.origin_id),
                upload.rev,
                printable(&upload.received_at),
                printable(&upload.created_at),
                printable(&upload.updated_at)
            ));
            if upload.contributors.is_empty() {
                out.push_str("    no contributor recorded\n");
            }
            for who in &upload.contributors {
                let or = |text: &'_ str, unknown: &'static str| -> String {
                    if text.is_empty() {
                        unknown.to_string()
                    } else {
                        printable(text)
                    }
                };
                out.push_str(&format!(
                    "    agent {}, project {} [{}], first seen {}, last seen {}\n",
                    or(&who.agent, "(unknown)"),
                    or(&who.project, "(unknown)"),
                    printable(&who.origin),
                    printable(&who.first_seen),
                    printable(&who.last_seen)
                ));
            }
        }
        out.push_str(
            "\nIn brackets: how the device knows the contributor (hook, local, client, claimed \
             or backfill).\n",
        );
        out
    }
}

fn plural(count: usize, noun: &str) -> String {
    if count == 1 {
        format!("1 {noun}")
    } else {
        format!("{count} {noun}s")
    }
}

/// What `rein hub origin` reports for a failure: its own refusals
/// ([`ORIGIN_REFUSALS`]) as they are, and for anything else what
/// [`crate::hub::admin::render_failure`] says.
pub fn render_failure(error: &ReinError) -> String {
    if let ReinError::Config(text) = error {
        if ORIGIN_REFUSALS.contains(&text.as_str()) {
            return error.to_string();
        }
    }
    crate::hub::admin::render_failure("origin", error)
}

#[cfg(test)]
mod tests {
    use super::super::operate::tests::{hub, upsert, Hub};
    use super::super::{devices, operate};
    use super::*;
    use crate::hub::protocol::{PushItem, WireContributor};

    const T1: &str = "2026-03-02T10:00:00+00:00";
    const T2: &str = "2026-04-05T08:30:00+00:00";
    const TEXT: &str = "The deploy needs the VPN.";

    fn memory_id(hub: &Hub, content: &str) -> String {
        hub.rows(&format!(
            "SELECT id FROM memories WHERE content = '{content}'"
        ))
        .pop()
        .expect("a memory with this text")
    }

    fn with_contributors(item: PushItem, who: Vec<WireContributor>) -> PushItem {
        match item {
            PushItem::Upsert {
                origin_id,
                rev,
                content_hash,
                supersedes,
                topic,
                summary,
                content,
                keywords,
                importance,
                layer,
                source,
                created_at,
                updated_at,
                ..
            } => PushItem::Upsert {
                origin_id,
                rev,
                content_hash,
                supersedes,
                topic,
                summary,
                content,
                keywords,
                importance,
                layer,
                source,
                created_at,
                updated_at,
                contributors: who,
            },
            other => other,
        }
    }

    fn who(agent: &str, project: &str, origin: &str, first: &str, last: &str) -> WireContributor {
        WireContributor {
            agent: agent.into(),
            project: project.into(),
            origin: origin.into(),
            first_seen: first.into(),
            last_seen: last.into(),
        }
    }

    fn refusal(result: ReinResult<OriginReport>) -> String {
        match result {
            Err(ReinError::Config(text)) => text,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    /// Two devices hold the same text, one of them under two ids. The
    /// memory is one; its origin names every upload with its own device
    /// and that device's own contributors, in every layer.
    fn shared(hub: &Hub) -> String {
        hub.push(
            &hub.laptop,
            vec![
                with_contributors(
                    upsert("lap-1", 3, TEXT, "x"),
                    vec![
                        who("codex", "billing", "hook", T1, T2),
                        who("claude-code", "billing", "claimed", T2, T2),
                        who("", "infra", "local", T1, T1),
                    ],
                ),
                // The same text again, under a second id, with nobody
                // recorded.
                with_contributors(upsert("lap-2", 4, TEXT, "x"), vec![]),
                upsert("lap-3", 5, "Releases are cut on Thursdays.", "codex"),
            ],
        );
        hub.push(
            &hub.desk,
            vec![with_contributors(
                upsert("desk-1", 9, &format!("  {TEXT}\n"), "x"),
                vec![who("codex", "website", "client", T2, T2)],
            )],
        );
        assert_eq!(hub.rows("SELECT COUNT(*) FROM memories"), ["2"]);
        memory_id(hub, TEXT)
    }

    #[test]
    fn origin_names_every_upload_with_its_device_and_that_devices_contributors() {
        let hub = hub();
        let id = shared(&hub);
        let report = origin(&hub.store, &id).unwrap();
        assert_eq!(report.memory_id, id);
        let summary: Vec<(Option<&str>, &str, &str, i64, Vec<String>)> = report
            .uploads
            .iter()
            .map(|upload| {
                (
                    upload.device_name.as_deref(),
                    upload.device_id.as_str(),
                    upload.origin_id.as_str(),
                    upload.rev,
                    upload
                        .contributors
                        .iter()
                        .map(|c| format!("{}|{}|{}", c.agent, c.project, c.origin))
                        .collect(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            [
                (
                    Some("desk"),
                    hub.desk.as_str(),
                    "desk-1",
                    9,
                    vec!["codex|website|client".to_string()]
                ),
                (
                    Some("laptop"),
                    hub.laptop.as_str(),
                    "lap-1",
                    3,
                    vec![
                        "|infra|local".to_string(),
                        "claude-code|billing|claimed".to_string(),
                        "codex|billing|hook".to_string(),
                    ]
                ),
                // An upload nobody is recorded for is still listed.
                (Some("laptop"), hub.laptop.as_str(), "lap-2", 4, vec![]),
            ]
        );
        let lap_1 = &report.uploads[1];
        assert_eq!(lap_1.device_revoked_at, None);
        assert_eq!(
            (lap_1.created_at.as_str(), lap_1.updated_at.as_str()),
            (T1, T1)
        );
        assert!(!lap_1.received_at.is_empty());
        let codex = &lap_1.contributors[2];
        assert_eq!(
            (codex.first_seen.as_str(), codex.last_seen.as_str()),
            (T1, T2)
        );

        // The memory's own provenance is the union and cannot say which
        // device `codex | website` came from; the report can.
        let text = report.render();
        for expected in [
            format!("Memory {id} stands for 3 uploads from 2 devices."),
            format!("Device desk (id {}, active)", hub.desk),
            format!("Device laptop (id {}, active)", hub.laptop),
            "upload desk-1, revision 9".to_string(),
            "upload lap-1, revision 3".to_string(),
            "upload lap-2, revision 4".to_string(),
            "agent codex, project website [client]".to_string(),
            "agent codex, project billing [hook]".to_string(),
            "agent claude-code, project billing [claimed]".to_string(),
            "agent (unknown), project infra [local]".to_string(),
            "no contributor recorded".to_string(),
            format!("first seen {T1}, last seen {T2}"),
        ] {
            assert!(text.contains(&expected), "{expected}:\n{text}");
        }
        assert_eq!(text.matches("Device laptop").count(), 1, "{text}");
        let desk_at = text.find("Device desk").unwrap();
        let laptop_at = text.find("Device laptop").unwrap();
        let website_at = text.find("project website").unwrap();
        assert!(desk_at < website_at && website_at < laptop_at, "{text}");

        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["memory_id"], id.as_str());
        assert_eq!(json["uploads"][0]["device_name"], "desk");
        assert_eq!(json["uploads"][0]["origin_id"], "desk-1");
        assert_eq!(json["uploads"][0]["contributors"][0]["project"], "website");
        assert_eq!(json["uploads"][1]["contributors"][2]["origin"], "hook");

        // The other memory has one upload from one device.
        let other = origin(
            &hub.store,
            &memory_id(&hub, "Releases are cut on Thursdays."),
        )
        .unwrap();
        assert_eq!(other.uploads.len(), 1);
        assert!(other
            .render()
            .contains("stands for 1 upload from 1 device."));
    }

    /// What the report prints is what `rein hub upload forget` takes, and
    /// the report follows every removal.
    #[test]
    fn origin_follows_a_withdraw_a_forget_a_revoke_and_a_purge() {
        let hub = hub();
        let id = shared(&hub);
        let ids = |report: &OriginReport| -> Vec<String> {
            report
                .uploads
                .iter()
                .map(|u| format!("{}/{}", u.device_name.as_deref().unwrap(), u.origin_id))
                .collect()
        };
        assert_eq!(
            ids(&origin(&hub.store, &id).unwrap()),
            ["desk/desk-1", "laptop/lap-1", "laptop/lap-2"]
        );

        hub.push(
            &hub.laptop,
            vec![PushItem::Withdraw {
                origin_id: "lap-2".into(),
                rev: 6,
            }],
        );
        let report = origin(&hub.store, &id).unwrap();
        assert_eq!(ids(&report), ["desk/desk-1", "laptop/lap-1"]);

        // The pair the report gives is the pair the forget takes.
        let upload = &report.uploads[1];
        operate::forget_upload(
            &hub.store,
            &hub.config,
            upload.device_name.as_deref().unwrap(),
            &upload.origin_id,
        )
        .unwrap();
        assert_eq!(ids(&origin(&hub.store, &id).unwrap()), ["desk/desk-1"]);

        devices::revoke(&hub.store, "desk").unwrap();
        let report = origin(&hub.store, &id).unwrap();
        assert!(report.uploads[0].device_revoked_at.is_some());
        assert!(
            report.render().contains(", revoked 2"),
            "{}",
            report.render()
        );

        operate::purge_device(&hub.store, &hub.config, "desk").unwrap();
        assert_eq!(refusal(origin(&hub.store, &id)), NO_SUCH_MEMORY);
    }

    #[test]
    fn origin_refuses_what_it_cannot_answer() {
        let hub = hub();
        shared(&hub);
        assert_eq!(refusal(origin(&hub.store, "01JNOSUCHID")), NO_SUCH_MEMORY);
        // An upload's id is not a memory's id.
        assert_eq!(refusal(origin(&hub.store, "lap-1")), NO_SUCH_MEMORY);
        hub.store
            .conn()
            .execute(
                "INSERT INTO memories (id, layer, topic, summary, content, importance, source,
                     strength, decay_lambda, created_at, updated_at, last_accessed)
                 VALUES ('stray', 'LTM', 'notes', 's', 'A stray memory.', 'medium', 'manual',
                     1.0, 0.0, '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00',
                     '2026-01-01T00:00:00+00:00')",
                [],
            )
            .unwrap();
        assert_eq!(refusal(origin(&hub.store, "stray")), NO_GROUP);

        let ordinary = SqliteStore::in_memory().unwrap();
        assert_eq!(refusal(origin(&ordinary, "stray")), NOT_A_HUB);

        for text in ORIGIN_REFUSALS {
            assert!(render_failure(&ReinError::Config(text.to_string())).contains(text));
        }
        let path = "/Users/someone/.rein/memories.db";
        let shown = render_failure(&ReinError::Config(path.to_string()));
        assert!(!shown.contains(path), "{shown}");
        assert!(shown.contains("hub origin failed with a local config error"));
    }

    /// Damage the report must survive: an upload whose device row is gone,
    /// and a group whose uploads are gone.
    #[test]
    fn origin_reports_an_upload_without_a_device_row_and_a_group_without_uploads() {
        let hub = hub();
        let id = shared(&hub);
        hub.store
            .conn()
            .execute(
                "DELETE FROM hub_devices WHERE device_id = ?1",
                rusqlite::params![hub.desk],
            )
            .unwrap();
        let report = origin(&hub.store, &id).unwrap();
        assert_eq!(report.uploads.len(), 3);
        let orphan = report
            .uploads
            .iter()
            .find(|u| u.device_id == hub.desk)
            .unwrap();
        assert_eq!(orphan.device_name, None);
        assert!(report.render().contains("Device (no device row)"));

        hub.store
            .conn()
            .execute_batch("DELETE FROM hub_uploads; DELETE FROM hub_upload_contributors;")
            .unwrap();
        let report = origin(&hub.store, &id).unwrap();
        assert!(report.uploads.is_empty());
        assert!(report
            .render()
            .contains("No upload record stands behind it"));
    }

    /// M2: what a device supplied is printed so that it cannot move the
    /// cursor, start a line of its own or reorder the text around it.
    #[test]
    fn device_supplied_text_is_printed_with_its_control_characters_escaped() {
        let hub = hub();
        let origin_id = "id\u{1b}[2J\nDevice forged (id x, active)";
        let item = with_contributors(
            upsert(origin_id, 1, TEXT, "x"),
            vec![WireContributor {
                agent: "agent\rback".into(),
                project: "proj\u{202e}tcej\u{7}".into(),
                origin: "hook\n  upload forged".into(),
                first_seen: T1.into(),
                last_seen: T1.into(),
            }],
        );
        hub.push(&hub.laptop, vec![item]);
        let clean = with_contributors(
            upsert("plain", 2, TEXT, "x"),
            vec![WireContributor {
                agent: "agent".into(),
                project: "proj".into(),
                origin: "hook".into(),
                first_seen: T1.into(),
                last_seen: T1.into(),
            }],
        );
        hub.push(&hub.desk, vec![clean]);
        let report = origin(&hub.store, &memory_id(&hub, TEXT)).unwrap();
        // The report itself holds what was stored.
        assert!(report.uploads.iter().any(|u| u.origin_id == origin_id));
        let text = report.render();
        assert!(
            text.chars().all(|c| c == '\n' || !c.is_control()),
            "{text:?}"
        );
        assert!(!text.contains('\u{202e}'), "{text:?}");
        // One line per upload and contributor, as for plain values: the
        // forged lines did not become lines.
        let lines = |needle: &str| {
            text.lines()
                .filter(|l| l.trim_start().starts_with(needle))
                .count()
        };
        assert_eq!(lines("Device "), 2, "{text}");
        assert_eq!(lines("upload "), 2, "{text}");
        for shown in [
            "upload id\\u{1b}[2J\\u{a}Device forged (id x, active), revision 1",
            "agent agent\\u{d}back, project proj\\u{202e}tcej\\u{7} [hook\\u{a}  upload forged]",
        ] {
            assert!(text.contains(shown), "{shown}:\n{text}");
        }
        // A backslash a device sent is told apart from an escape.
        assert_eq!(super::super::printable("a\\u{1b}b"), "a\\\\u{1b}b");
        assert_eq!(
            super::super::printable("plain text, 记忆 ü"),
            "plain text, 记忆 ü"
        );
    }
}
