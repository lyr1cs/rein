//! What the operator of a hub does to its upload records from the command
//! line: forget one upload of a device ([`forget_upload`]), remove
//! everything a revoked device uploaded ([`purge_device`]), and remove
//! everything the hub holds (`purge_hub`, for `rein hub server disable
//! --purge`).
//!
//! All change the upload records and, in the same transaction, the
//! memories derived from them, the way a device's push does
//! ([`super::ingest`]); all then bring the side indexes up to date and run
//! the scrub measures of a forget (`ingest::scrub_after_forget`), since
//! text was removed on request.

use super::ingest::{self, ChangedMemory};
use crate::config::ReinConfig;
use crate::hub::outbox::in_transaction;
use crate::store::SqliteStore;
use crate::types::error::{ReinError, ReinResult};
use chrono::Utc;
use rusqlite::{Connection, OptionalExtension};
use std::collections::{BTreeMap, BTreeSet};

/// `hub_audit.action` of [`purge_device`].
pub const AUDIT_PURGE: &str = "purge";

const NO_SUCH_DEVICE: &str = "no device has this name (`rein hub device list` shows them). \
Nothing was changed";
const NO_SUCH_UPLOAD: &str = "the hub has no upload record with this id for this device (`rein \
hub origin <memory id>` shows the ids behind a memory). Nothing was changed";
const NOT_REVOKED: &str = "this device is not revoked. Revoke it first (`rein hub device \
revoke`), so that it cannot upload again while its uploads are removed. Nothing was changed";

/// Every sentence [`forget_upload`] and [`purge_device`] refuse with by
/// their own decision. Each is fixed text that names no device, id or
/// stored value; [`render_failure`] shows these, and only these, as they
/// are.
pub const OPERATE_REFUSALS: [&str; 3] = [NO_SUCH_DEVICE, NO_SUCH_UPLOAD, NOT_REVOKED];

fn refuse(text: &str) -> ReinError {
    ReinError::Config(text.into())
}

/// What became of the memory an upload stood behind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryAfter {
    /// The upload held no text (it had been withdrawn): no memory changed.
    Untouched,
    /// No other upload has the text: the memory is gone.
    Removed,
    /// Another upload has the same text: the memory stays, derived from
    /// the uploads that are left.
    HeldByOthers,
}

/// What [`forget_upload`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForgetOutcome {
    /// The upload was forgotten before this call; nothing was written.
    pub already: bool,
    pub memory: MemoryAfter,
}

/// What [`purge_device`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PurgeOutcome {
    /// Upload records with text that were deleted.
    pub uploads_held: usize,
    /// Records of withdrawn or forgotten uploads that were deleted.
    pub removal_records: usize,
    /// Memories that are gone: no other device had uploaded their text.
    pub memories_removed: usize,
    /// Memories that stay, derived from what other devices uploaded.
    pub memories_kept: usize,
}

/// Sets the connection, and the database's full-text index, to leave no
/// deleted text behind (`ingest::keep_no_deleted_text`). Called inside the
/// command's transaction, once every check that can refuse has passed and
/// before anything is removed: the setting of the full-text index is
/// stored in the database, and a command that refuses must change nothing.
fn overwrite_deleted_text(conn: &Connection) {
    ingest::keep_no_deleted_text(conn);
}

/// A device's id and whether it is revoked, by its name.
fn device_by_name(conn: &Connection, name: &str) -> ReinResult<Option<(String, bool)>> {
    Ok(conn
        .query_row(
            "SELECT device_id, revoked_at IS NOT NULL FROM hub_devices WHERE name = ?1",
            rusqlite::params![name],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?)
}

/// The operator's forget of one upload: the upload `origin_id` of the
/// device named `device` becomes `forgotten`, as a forget pushed by the
/// device would leave it.
///
/// One transaction: the upload row loses its text and its contributors
/// and keeps its `rev`; an audit row (`forget`, with that `rev`) is
/// written; the memory of the upload's group is derived again from the
/// uploads that are left, or removed with the last of them. Afterwards the
/// side indexes are brought up to date and the scrub measures of a forget
/// run.
///
/// The `rev` is not raised: the operator draws no revisions for a device.
/// So a later upsert of the device for this id (after an edit there, or
/// after `rein hub enable --reset`) is applied and audited as
/// `reupload_after_forget`. The device is not told; it keeps its memory.
///
/// The device may be active or revoked. Refused, with nothing written, for
/// a name no device has and for an id the hub has no record of for this
/// device. An upload that is already forgotten changes nothing and is no
/// error; a withdrawn one becomes forgotten and is audited.
pub fn forget_upload(
    store: &SqliteStore,
    config: &ReinConfig,
    device: &str,
    origin_id: &str,
) -> ReinResult<ForgetOutcome> {
    let conn = store.conn();
    let outcome = in_transaction(conn, || {
        let Some((device_id, _revoked)) = device_by_name(conn, device)? else {
            return Err(refuse(NO_SUCH_DEVICE));
        };
        let Some(row) = ingest::read_upload(conn, &device_id, origin_id)? else {
            return Err(refuse(NO_SUCH_UPLOAD));
        };
        if row.state == ingest::STATE_FORGOTTEN {
            let outcome = ForgetOutcome {
                already: true,
                memory: MemoryAfter::Untouched,
            };
            return Ok(outcome);
        }
        overwrite_deleted_text(conn);
        ingest::note_scrub(conn)?;
        let now = Utc::now();
        let now_text = now.to_rfc3339();
        ingest::remove_upload(
            conn,
            &device_id,
            origin_id,
            row.rev,
            ingest::STATE_FORGOTTEN,
            &now_text,
        )?;
        ingest::audit(
            conn,
            &now_text,
            &device_id,
            origin_id,
            ingest::AUDIT_FORGET,
            row.rev,
        )?;
        let memory = match &row.group_key {
            None => MemoryAfter::Untouched,
            Some(group_key) => {
                ingest::rederive(store, config, group_key, now)?;
                match ingest::group_memory_id(conn, group_key)? {
                    Some(_) => MemoryAfter::HeldByOthers,
                    None => MemoryAfter::Removed,
                }
            }
        };
        let outcome = ForgetOutcome {
            already: false,
            memory,
        };
        Ok(outcome)
    })?;
    // Also when nothing was written: what an earlier request or command
    // left to do for the indexes or the scrub is done now, and tried again
    // for a few seconds while something keeps it from finishing.
    ingest::settle_before_reporting(store);
    Ok(outcome)
}

/// How many uploads with text one transaction of [`purge_device`] removes.
/// Measured in an unoptimized build on an in-memory database: about half a
/// second for a batch of 200 whose memories all go.
#[cfg(not(test))]
const PURGE_BATCH: usize = 200;
/// Small in tests, so that a few dozen uploads span several batches.
#[cfg(test)]
const PURGE_BATCH: usize = 20;

/// Removes everything the device named `name` uploaded: its upload
/// records, with and without text, and their contributors are deleted
/// (not kept as removal records), and every memory one of them stood
/// behind is derived again from what other devices uploaded, or removed.
///
/// The work is done in transactions of [`PURGE_BATCH`] uploads, so that a
/// device that is pushing meanwhile waits for one batch and not for the
/// whole purge. Each transaction checks the device again, deletes its
/// batch of records and writes the memories of the groups they belonged
/// to; the last one also deletes the records of removed uploads. No
/// reader sees a memory that is not what the upload records derive to.
/// The first transaction that deletes something writes one audit row
/// (`purge`, no id, no text). After each transaction the side indexes are
/// brought up to date, and at the end, also after a failure, the scrub
/// measures of a forget run.
///
/// A purge that fails part-way has removed the batches before the failure
/// and nothing of the one that failed; running it again removes the rest
/// (and writes another audit row).
///
/// The device's row stays: its name is not free again and the audit rows
/// keep naming something.
///
/// Refused, with nothing written, for a name no device has and for a
/// device that is not revoked. A device without upload records changes
/// nothing and writes no audit row.
pub fn purge_device(
    store: &SqliteStore,
    config: &ReinConfig,
    name: &str,
) -> ReinResult<PurgeOutcome> {
    let conn = store.conn();
    let mut outcome = PurgeOutcome::default();
    // Per group the device had an upload in: whether its memory is still
    // there. A group can come up in more than one batch.
    let mut groups: BTreeMap<String, bool> = BTreeMap::new();
    let mut audited = false;
    let purged = loop {
        let batch = in_transaction(conn, || purge_batch(store, config, name, !audited));
        let batch = match batch {
            Ok(batch) => batch,
            Err(error) => break Err(error),
        };
        outcome.uploads_held += batch.uploads_held;
        outcome.removal_records += batch.removal_records;
        audited |= batch.uploads_held + batch.removal_records > 0;
        groups.extend(batch.groups);
        ingest::settle_indexes_only(store);
        if batch.last {
            break Ok(());
        }
    };
    // Also after a failure, for the batches before it; not after a
    // refusal, which has changed nothing.
    if audited || purged.is_ok() {
        ingest::settle_before_reporting(store);
    }
    purged?;
    outcome.memories_kept = groups.values().filter(|kept| **kept).count();
    outcome.memories_removed = groups.len() - outcome.memories_kept;
    Ok(outcome)
}

/// What one transaction of [`purge_device`] did.
struct PurgeBatch {
    uploads_held: usize,
    removal_records: usize,
    /// The groups whose memory was derived again, with whether it stays.
    groups: Vec<(String, bool)>,
    /// Nothing of the device is left.
    last: bool,
}

/// One transaction of [`purge_device`], inside the caller's transaction.
fn purge_batch(
    store: &SqliteStore,
    config: &ReinConfig,
    name: &str,
    write_audit: bool,
) -> ReinResult<PurgeBatch> {
    let conn = store.conn();
    let device_id = match device_by_name(conn, name)? {
        None => return Err(refuse(NO_SUCH_DEVICE)),
        Some((_, false)) => return Err(refuse(NOT_REVOKED)),
        Some((device_id, true)) => device_id,
    };
    overwrite_deleted_text(conn);
    let held: Vec<(String, Option<String>)> = conn
        .prepare(
            "SELECT origin_id, group_key FROM hub_uploads
              WHERE device_id = ?1 AND state = 'held' ORDER BY origin_id LIMIT ?2",
        )?
        .query_map(
            rusqlite::params![device_id, i64::try_from(PURGE_BATCH).unwrap_or(i64::MAX)],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?
        .collect::<Result<_, _>>()?;
    let last = held.len() < PURGE_BATCH;
    {
        let mut delete =
            conn.prepare("DELETE FROM hub_uploads WHERE device_id = ?1 AND origin_id = ?2")?;
        for (origin_id, _) in &held {
            delete.execute(rusqlite::params![device_id, origin_id])?;
            conn.execute(
                "DELETE FROM hub_upload_contributors WHERE device_id = ?1 AND origin_id = ?2",
                rusqlite::params![device_id, origin_id],
            )?;
        }
    }
    let mut removal_records = 0;
    if last {
        removal_records = conn.execute(
            "DELETE FROM hub_uploads WHERE device_id = ?1",
            rusqlite::params![device_id],
        )?;
        conn.execute(
            "DELETE FROM hub_upload_contributors WHERE device_id = ?1",
            rusqlite::params![device_id],
        )?;
    }
    let now = Utc::now();
    if write_audit && held.len() + removal_records > 0 {
        conn.execute(
            "INSERT INTO hub_audit (at, device_id, origin_id, action, rev)
             VALUES (?1, ?2, NULL, ?3, NULL)",
            rusqlite::params![now.to_rfc3339(), device_id, AUDIT_PURGE],
        )?;
    }
    if held.len() + removal_records > 0 {
        ingest::note_scrub(conn)?;
    }
    let group_keys: BTreeSet<&String> = held.iter().filter_map(|(_, key)| key.as_ref()).collect();
    let mut groups = Vec::with_capacity(group_keys.len());
    for group_key in group_keys {
        ingest::rederive(store, config, group_key, now)?;
        let kept = ingest::group_memory_id(conn, group_key)?.is_some();
        groups.push((group_key.clone(), kept));
    }
    Ok(PurgeBatch {
        uploads_held: held.len(),
        removal_records,
        groups,
        last,
    })
}

/// `rein hub server disable --purge`: see [`super::disable`].
pub(super) fn purge_hub(store: &SqliteStore) -> ReinResult<super::HubPurge> {
    let conn = store.conn();
    let (purged, was_hub) = in_transaction(conn, || {
        let mut purged = super::HubPurge::default();
        if !super::is_hub(conn)? {
            return Ok((purged, false));
        }
        // A table that is missing holds nothing to remove.
        let missing = super::missing_tables(conn)?;
        let has = |table: &'static str| !missing.contains(&table);
        if has("hub_devices") {
            let active: bool = conn.query_row(
                "SELECT EXISTS (SELECT 1 FROM hub_devices WHERE revoked_at IS NULL)",
                [],
                |row| row.get(0),
            )?;
            if active {
                return Err(refuse(super::DEVICES_ACTIVE));
            }
        }
        overwrite_deleted_text(conn);
        // Memories an index refresh is recorded for below.
        let mut reindexed = 0usize;
        if has("hub_groups") {
            let removed: Vec<String> = conn
                .prepare("SELECT memory_id FROM hub_groups ORDER BY memory_id")?
                .query_map([], |row| row.get(0))?
                .collect::<Result<_, _>>()?;
            reindexed += removed.len();
            for memory_id in removed {
                if store.remove_derived_memory(&memory_id)? {
                    purged.memories_removed += 1;
                }
                ingest::note_reindex(
                    conn,
                    &ChangedMemory {
                        memory_id,
                        vector_dropped: true,
                    },
                )?;
            }
            conn.execute("DELETE FROM hub_groups", [])?;
        }
        if has("hub_uploads") {
            if has("hub_audit") {
                conn.execute(
                    "INSERT INTO hub_audit (at, device_id, origin_id, action, rev)
                     SELECT ?1, device_id, NULL, ?2, NULL
                       FROM (SELECT DISTINCT device_id FROM hub_uploads ORDER BY device_id)",
                    rusqlite::params![Utc::now().to_rfc3339(), AUDIT_PURGE],
                )?;
            }
            purged.uploads_held =
                conn.execute("DELETE FROM hub_uploads WHERE state = 'held'", [])?;
            purged.removal_records = conn.execute("DELETE FROM hub_uploads", [])?;
        }
        if has("hub_upload_contributors") {
            conn.execute("DELETE FROM hub_upload_contributors", [])?;
        }
        if has("hub_devices") {
            purged.devices = conn.execute("DELETE FROM hub_devices", [])?;
        }
        // Once, for everything above: whenever an index refresh was
        // recorded or an upload record went, the scrub is to follow.
        if reindexed + purged.uploads_held + purged.removal_records > 0 {
            ingest::note_scrub(conn)?;
        }
        crate::hub::state::remove(conn, crate::hub::state::KEY_ROLE)?;
        let left: i64 = conn.query_row("SELECT COUNT(*) FROM memories", [], |row| row.get(0))?;
        purged.memories_left = usize::try_from(left).unwrap_or(0);
        Ok((purged, true))
    })?;
    // Also on a database that is no hub any more: what an earlier run of
    // this command left recorded has nothing else to finish it but a
    // server start.
    if was_hub || !ingest::pending(conn).is_done() {
        ingest::settle_before_reporting(store);
    }
    Ok(purged)
}

/// What a removal command prints after its report when index or scrub
/// work is still recorded once it has returned ([`ingest::render_left`]);
/// nothing when all of it was done.
pub fn render_left_after(store: &SqliteStore) -> String {
    let conn = store.conn();
    // A database that cannot say is spoken to as a hub.
    let hub = !matches!(super::is_hub(conn), Ok(false));
    ingest::render_left(&ingest::pending(conn), hub)
}

/// What `rein hub upload forget` prints.
pub fn render_forgotten(outcome: ForgetOutcome) -> String {
    if outcome.already {
        return "The upload was already forgotten. Nothing was changed.\n".to_string();
    }
    let memory = match outcome.memory {
        MemoryAfter::Untouched => {
            "It held no text any more (it had been withdrawn); no memory changed."
        }
        MemoryAfter::Removed => "No other upload has its text: the memory is removed.",
        MemoryAfter::HeldByOthers => {
            "Another upload has the same text: the memory stays, attributed to the uploads \
             that are left."
        }
    };
    format!(
        "The upload is forgotten: the hub keeps its id and revision and none of its text. \
         {memory}\n\
         The device is not told and still has its memory; a later upload of it is accepted. \
         Forget it on the device to keep it gone.\n"
    )
}

/// What `rein hub device purge` prints.
pub fn render_purged(outcome: PurgeOutcome) -> String {
    if outcome.uploads_held + outcome.removal_records == 0 {
        return "The hub holds no upload record of this device. Nothing was changed.\n".to_string();
    }
    format!(
        "Removed {} uploads and {} records of removed uploads of this device.\n\
         Memories removed: {}. Memories kept because another device uploaded the same text: {}.\n",
        outcome.uploads_held,
        outcome.removal_records,
        outcome.memories_removed,
        outcome.memories_kept
    )
}

/// What `rein hub upload forget` and `rein hub device purge` report for a
/// failure: their own refusals ([`OPERATE_REFUSALS`]) as they are, and for
/// anything else what [`crate::hub::admin::render_failure`] says, a fixed
/// sentence with the kind of the error and never its text.
pub fn render_failure(command: &'static str, error: &ReinError) -> String {
    if let ReinError::Config(text) = error {
        if OPERATE_REFUSALS.contains(&text.as_str()) {
            return error.to_string();
        }
    }
    crate::hub::admin::render_failure(command, error)
}

#[cfg(test)]
#[path = "operate_tests.rs"]
pub(super) mod tests;
