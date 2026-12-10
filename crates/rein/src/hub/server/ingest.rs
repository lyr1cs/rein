//! Applying what a device pushed: the upload records and the memories
//! derived from them. No HTTP here; the caller has already established
//! which device is pushing and passes its id.
//!
//! `hub_uploads` is the truth: one row per `(device, origin_id)` with the
//! last `rev` applied for it, kept after the upload is removed. A memory is
//! derived per group of held uploads with the same text
//! ([`super::derive`]).
//!
//! Each item is one `BEGIN IMMEDIATE` transaction that holds both the
//! change to the upload records (and their contributors, tombstones and
//! audit rows) and the derived memory of every group the item touched:
//! the group's held uploads are read inside the transaction, derived, and
//! the memory row is left, replaced or removed (`store/derived.rs`). No
//! reader sees a group half applied, and two requests cannot interleave
//! inside one item. An item that fails rolls back as a whole and gets no
//! answer, so the device keeps it pending.
//!
//! Tantivy and HNSW are not transactional. They are brought up to date
//! once per request, after its last item ([`refresh_indexes`]).

use super::derive::{self, DerivedMemory, HeldUpload, UploadContributor};
use crate::config::ReinConfig;
use crate::hub::outbox::in_transaction;
use crate::hub::protocol::{
    PushItem, PushRequest, PushResponse, PushResult, PushStatus, RejectReason, WireContributor,
    HUB_PROTOCOL_VERSION,
};
use crate::hub::state::REV_CEILING;
use crate::store::derived::DerivedWrite;
use crate::store::SqliteStore;
use crate::types::error::{ReinError, ReinResult};
use crate::types::{Importance, OpsErrorKind, Source};
use chrono::Utc;
use rusqlite::{Connection, OptionalExtension};
use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;

/// Longest `origin_id`, in bytes.
pub const MAX_ORIGIN_ID_BYTES: usize = 128;
/// Longest `content`, in bytes.
pub const MAX_CONTENT_BYTES: usize = 256 * 1024;
/// Longest `topic` and longest `summary`, in bytes. Far above what rein
/// writes: a device applies no cap of its own before it sends, and an item
/// the hub rejects is one the device can never deliver.
pub const MAX_TOPIC_OR_SUMMARY_BYTES: usize = 64 * 1024;
/// Longest single keyword, in bytes.
pub const MAX_KEYWORD_BYTES: usize = 256;
/// Longest `agent`, `project` or `origin` of a contributor, in bytes.
pub const MAX_CONTRIBUTOR_FIELD_BYTES: usize = 256;

/// What [`apply_request`] says for a request whose `protocol` this hub
/// does not speak (kind `BadRequest`).
pub const UNSUPPORTED_PROTOCOL: &str = "this hub does not speak the request's protocol version";
/// What the ingest says on a database that is not a hub (kind `Conflict`).
pub const NOT_A_HUB: &str = "this database is not a hub (`rein hub server enable` makes it \
one): nothing was received";
const UNDERIVABLE: &str = "the uploads of a group could not be combined into a memory";

/// `audit.action` of a forget.
pub const AUDIT_FORGET: &str = "forget";
/// `audit.action` of an upsert for an id whose upload had been forgotten.
pub const AUDIT_REUPLOAD: &str = "reupload_after_forget";

/// A derived memory an item wrote or removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChangedMemory {
    pub memory_id: String,
    /// The row is gone, or was written without its old vector: its HNSW
    /// entry, if any, has to go.
    pub vector_dropped: bool,
}

/// What applying one item did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ItemOutcome {
    /// The answer for the device.
    pub result: PushResult,
    /// The derived memories whose row changed. Empty for an item that was
    /// `stale`, `rejected`, or changed no group's memory.
    pub changed: Vec<ChangedMemory>,
    /// The item was a forget of an upload the hub had a record of that
    /// was not forgotten before: one that held text, or a withdrawn one,
    /// whose text was removed without the scrub measures.
    pub forgot_text: bool,
}

/// What applying one request did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestOutcome {
    /// One result per item that was applied or refused, in item order. An
    /// item that failed has none.
    pub response: PushResponse,
    /// The memory ids whose side indexes need refreshing
    /// ([`refresh_indexes`]), each with whether its vector may be gone.
    pub changed: BTreeMap<String, bool>,
    /// Items that failed and got no answer.
    pub failed: usize,
    /// Why the items after the last answered or failed one were not
    /// looked at, when the request was not gone through to its end.
    pub stopped: Option<Stopped>,
    /// A forget of this request was of an upload that held text or had
    /// been withdrawn (`ItemOutcome::forgot_text`).
    pub forgot_text: bool,
}

/// Why [`apply_request`] did not go through a request to its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stopped {
    /// The device has no row any more, or is revoked: nothing more is
    /// taken from it ([`DEVICE_NOT_ACTIVE`]).
    DeviceNotActive,
    /// Another connection holds the database (SQLite's `BUSY` or
    /// `LOCKED`). Every further item would wait as long as this one did.
    Busy,
}

/// What an item says when its device is revoked or has no row (kind
/// `Unauthorized`). Fixed text.
pub const DEVICE_NOT_ACTIVE: &str = "the device is not an active device of this hub";

fn device_not_active() -> ReinError {
    ReinError::Config(DEVICE_NOT_ACTIVE.into()).with_kind(OpsErrorKind::Unauthorized)
}

/// Whether `error` is the one an item of a device that is not active
/// fails with.
pub fn is_device_not_active(error: &ReinError) -> bool {
    match error {
        ReinError::Kinded { inner, .. } => is_device_not_active(inner),
        ReinError::Config(text) => text == DEVICE_NOT_ACTIVE,
        _ => false,
    }
}

/// Whether `error` is SQLite's `BUSY` or `LOCKED`: another connection
/// holds the database, which says nothing about the item.
fn is_contention(error: &ReinError) -> bool {
    match error {
        ReinError::Kinded { inner, .. } => is_contention(inner),
        ReinError::Database(rusqlite::Error::SqliteFailure(failure, _)) => matches!(
            failure.code,
            rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked
        ),
        _ => false,
    }
}

#[cfg(test)]
type BeforeItem = Box<dyn FnMut(usize) + Send>;

// Per database file: called with the index of each item of a request
// before it is applied, for the tests that change the database in the
// middle of a request (also one the HTTP server applies on its own
// thread).
#[cfg(test)]
pub(crate) static BEFORE_ITEM: std::sync::Mutex<BTreeMap<std::path::PathBuf, BeforeItem>> =
    std::sync::Mutex::new(BTreeMap::new());

#[cfg(test)]
thread_local! {
    // How often the scrub measures of a forget ran on this thread.
    pub(crate) static SCRUBS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn before_item(store: &SqliteStore, index: usize) {
    let path = store.db_path().to_path_buf();
    let hook = BEFORE_ITEM
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .remove(&path);
    if let Some(mut hook) = hook {
        hook(index);
        BEFORE_ITEM
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(path, hook);
    }
}

fn not_a_hub() -> ReinError {
    ReinError::Config(NOT_A_HUB.into()).with_kind(OpsErrorKind::Conflict)
}

/// Applies a request for `device_id`, refreshes the side indexes for what
/// it changed, and returns the response. The whole of the receive path
/// below HTTP.
///
/// The scrub measures of a forget run when a forget of the request was
/// applied to an upload that held text or had been withdrawn, and not for
/// one that was stale or rejected, of an id the hub has no record of, or
/// of an upload that was forgotten already. A request that stopped because the device is
/// no longer active ([`Stopped::DeviceNotActive`]) fails with
/// [`DEVICE_NOT_ACTIVE`] (kind `Unauthorized`), after the indexes were
/// refreshed for the items applied before that; those stay applied.
pub fn receive(
    store: &SqliteStore,
    config: &ReinConfig,
    device_id: &str,
    request: &PushRequest,
) -> ReinResult<PushResponse> {
    receive_reporting(store, config, device_id, request).map(|received| received.response)
}

/// What [`receive_reporting`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Received {
    pub response: PushResponse,
    /// The request stopped at an item that found the database held by
    /// another connection ([`Stopped::Busy`]): a write right after it
    /// would wait for the same lock.
    pub busy: bool,
}

/// [`receive`], also saying whether the request stopped at a busy item.
pub fn receive_reporting(
    store: &SqliteStore,
    config: &ReinConfig,
    device_id: &str,
    request: &PushRequest,
) -> ReinResult<Received> {
    let outcome = apply_request(store, config, device_id, request)?;
    refresh_indexes(store, &outcome.changed);
    if outcome.forgot_text {
        scrub_after_forget(store);
    }
    if outcome.stopped == Some(Stopped::DeviceNotActive) {
        return Err(device_not_active());
    }
    Ok(Received {
        response: outcome.response,
        busy: outcome.stopped == Some(Stopped::Busy),
    })
}

#[cfg(test)]
thread_local! {
    // Switches the scrub measures off, for the test that shows what a
    // forget leaves behind without them.
    pub(crate) static SCRUB_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn scrub_is_on() -> bool {
    !SCRUB_OFF.with(|off| off.get())
}

#[cfg(not(test))]
pub(crate) fn scrub_is_on() -> bool {
    true
}

/// Makes this connection leave no deleted text in the database file.
/// Called for every request, before anything is written: what is freed
/// later can only be overwritten if the connection that frees it has this
/// on, and an edit frees the old text long before a forget asks for it.
///
/// - `PRAGMA secure_delete = ON` (per connection): SQLite overwrites with
///   zeros what a delete or an update frees, in table pages, overflow
///   pages and pages that go to the freelist. Every connection opened on
///   a hub has it already (`store::pool::apply_rein_pragmas`); it is set
///   here again for the one that was opened before the database became a
///   hub or while it could not be read.
/// - FTS5 `secure-delete` (stored in the database, set once): a delete
///   takes the row's entries out of the full-text index instead of adding
///   a marker next to them, where they would stay until segments merge.
///
/// Best effort: a failure is logged and the request goes on.
pub(super) fn keep_no_deleted_text(conn: &Connection) {
    if !scrub_is_on() {
        return;
    }
    let done = (|| -> rusqlite::Result<()> {
        // The pragma answers with the value it now has.
        conn.query_row("PRAGMA secure_delete = ON", [], |_| Ok(()))?;
        let set: Option<i64> = conn
            .query_row(
                "SELECT v FROM memories_fts_config WHERE k = 'secure-delete'",
                [],
                |row| row.get(0),
            )
            .optional()?;
        if set != Some(1) {
            conn.execute(
                "INSERT INTO memories_fts(memories_fts, rank) VALUES('secure-delete', 1)",
                [],
            )?;
        }
        Ok(())
    })();
    if let Err(error) = done {
        tracing::debug!(error = %error, "secure delete could not be switched on");
        tracing::warn!("a hub connection could not be set to overwrite deleted text");
    }
}

/// After a request that held a forget, and after its side indexes were
/// refreshed: empties the write-ahead log, which still holds every page
/// the request and those before it wrote, into the database file
/// (`wal_checkpoint(TRUNCATE)`), and rewrites the Tantivy segments that
/// hold deleted documents (`SqliteStore::purge_tantivy_deletes`).
///
/// The checkpoint takes milliseconds. The rewrite is what a forget costs:
/// it copies every document of the segments it touches, so it grows with
/// the index (about three seconds for a segment of 3 500 documents in an
/// unoptimized build; `scrub_tests` measures it). It runs once per request,
/// however many forgets the request holds.
///
/// Never fails the answer: the forget is applied and committed. A
/// checkpoint another connection keeps from finishing is done by the next
/// one that can; SQLite checkpoints on its own as the log grows.
///
/// Not removed by this, and not by a forget at all: the vector's bytes in
/// the HNSW file (the entry is gone; the file keeps the bytes until the
/// index is rebuilt), `embed_cache` rows keyed by a hash of the text, what
/// another device uploaded with the same text, and whatever the file
/// system or a backup keeps of blocks that were overwritten or truncated.
pub fn scrub_after_forget(store: &SqliteStore) {
    #[cfg(test)]
    SCRUBS.with(|count| count.set(count.get() + 1));
    if !scrub_is_on() {
        return;
    }
    let checkpoint: rusqlite::Result<i64> =
        store
            .conn()
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| row.get(0));
    match checkpoint {
        Ok(0) => {}
        Ok(_) => tracing::warn!(
            "the write-ahead log could not be emptied after a forget: another connection is \
             using it; a later checkpoint does it"
        ),
        Err(error) => {
            tracing::debug!(error = %error, "checkpoint after a forget failed");
            tracing::warn!("the write-ahead log could not be emptied after a forget");
        }
    }
    store.purge_tantivy_deletes();
}

/// Applies every item of `request` for `device_id`, in order, each in its
/// own transaction ([`apply_item`]). An item that fails gets no result and
/// does not stop the items after it, with two exceptions that end the
/// request where it is (`stopped`): an item that found the database held
/// by another connection, since each item after it would wait as long
/// again, and an item that found its device revoked or without a row.
/// What was applied before stays applied and answered.
///
/// Fails as a whole, with nothing applied, when the request's `protocol`
/// is not [`HUB_PROTOCOL_VERSION`] ([`UNSUPPORTED_PROTOCOL`]) or the
/// database is not a hub ([`NOT_A_HUB`]).
///
/// Side indexes are not touched: pass the returned `changed` to
/// [`refresh_indexes`] afterwards.
pub fn apply_request(
    store: &SqliteStore,
    config: &ReinConfig,
    device_id: &str,
    request: &PushRequest,
) -> ReinResult<RequestOutcome> {
    if request.protocol != HUB_PROTOCOL_VERSION {
        return Err(
            ReinError::Config(UNSUPPORTED_PROTOCOL.into()).with_kind(OpsErrorKind::BadRequest)
        );
    }
    if !super::is_hub_for_write(store.conn())? {
        return Err(not_a_hub());
    }
    keep_no_deleted_text(store.conn());
    let mut outcome = RequestOutcome {
        response: PushResponse {
            protocol: HUB_PROTOCOL_VERSION,
            results: Vec::with_capacity(request.items.len()),
        },
        changed: BTreeMap::new(),
        failed: 0,
        stopped: None,
        forgot_text: false,
    };
    #[cfg_attr(not(test), allow(unused_variables))]
    for (index, item) in request.items.iter().enumerate() {
        #[cfg(test)]
        before_item(store, index);
        match apply_item(store, config, device_id, item) {
            Ok(applied) => {
                outcome.response.results.push(applied.result);
                outcome.forgot_text |= applied.forgot_text;
                for changed in applied.changed {
                    *outcome.changed.entry(changed.memory_id).or_insert(false) |=
                        changed.vector_dropped;
                }
            }
            Err(error) if is_device_not_active(&error) => {
                outcome.stopped = Some(Stopped::DeviceNotActive);
                break;
            }
            Err(error) => {
                // The error can quote stored text; DEBUG only.
                tracing::debug!(error = %error, "a pushed item was not applied");
                outcome.failed += 1;
                if is_contention(&error) {
                    outcome.stopped = Some(Stopped::Busy);
                    break;
                }
            }
        }
    }
    match outcome.stopped {
        Some(Stopped::Busy) => tracing::warn!(
            answered = outcome.response.results.len(),
            items = request.items.len(),
            "a push stopped at an item that found the database busy; the rest was left \
             unanswered"
        ),
        Some(Stopped::DeviceNotActive) => tracing::warn!(
            answered = outcome.response.results.len(),
            items = request.items.len(),
            "a push stopped: its device was revoked or removed while it was applied"
        ),
        None => {}
    }
    if outcome.failed > 0 {
        tracing::warn!(
            failed = outcome.failed,
            "pushed items could not be applied and were left unanswered"
        );
    }
    Ok(outcome)
}

/// Brings Tantivy and HNSW up to date for the memories a request changed.
/// Never fails: what cannot be done marks the index dirty for the next
/// rebuild (`SqliteStore::refresh_derived_indexes`).
pub fn refresh_indexes(store: &SqliteStore, changed: &BTreeMap<String, bool>) {
    store.refresh_derived_indexes(changed);
}

/// Applies one item for `device_id` and returns the answer for it.
///
/// An item that does not pass validation is `rejected` and changes
/// nothing. Otherwise one transaction holds everything:
///
/// - `rev` at or below the last one recorded for `(device, origin_id)`:
///   `stale` with the recorded `rev`, nothing changes. The recorded `rev`
///   outlives the upload.
/// - **upsert**: each id in `supersedes` (other than the item's own) that
///   this device holds is withdrawn when the item's `rev` is above its
///   last `rev`, and named in `not_removed` otherwise; one that is already
///   removed only has its `rev` raised; one the hub has no record of gets a
///   `withdrawn` tombstone at the item's `rev`, so that its own upsert,
///   arriving late or replayed with a lower `rev`, is `stale` instead of
///   being stored (it is not named in `not_removed`; an id no item could
///   carry, empty or over [`MAX_ORIGIN_ID_BYTES`], gets none). The upload
///   row is written as held. `unchanged` when it was
///   held with the same fields and contributors, `stored` otherwise. An
///   upsert for a forgotten id is applied like any other and audited.
/// - **withdraw**: the upload loses its text and contributors and becomes
///   `withdrawn`; an unknown id gets a tombstone; a forgotten one stays
///   forgotten. `removed`.
/// - **forget**: as withdraw, with state `forgotten` (also for an id that
///   was withdrawn before) and an audit row. `removed`.
///
/// Then the memory of every group the item touched is derived again from
/// the group's held uploads and left, replaced or removed.
///
/// An error means nothing was changed and the item has no answer.
pub fn apply_item(
    store: &SqliteStore,
    config: &ReinConfig,
    device_id: &str,
    item: &PushItem,
) -> ReinResult<ItemOutcome> {
    let (origin_id, rev) = match item {
        PushItem::Upsert { origin_id, rev, .. }
        | PushItem::Withdraw { origin_id, rev }
        | PushItem::Forget { origin_id, rev } => (origin_id.as_str(), *rev),
    };
    let answer = |status: PushStatus| PushResult {
        origin_id: origin_id.to_string(),
        status,
        reason: None,
        rev: Some(rev),
        not_removed: Vec::new(),
    };
    let upload = match validate(item) {
        Ok(upload) => upload,
        Err(reason) => {
            return Ok(ItemOutcome {
                result: PushResult {
                    reason: Some(reason),
                    ..answer(PushStatus::Rejected)
                },
                changed: Vec::new(),
                forgot_text: false,
            })
        }
    };
    let conn = store.conn();
    let rev_sql = i64::try_from(rev).map_err(|_| ReinError::Config(UNDERIVABLE.into()))?;
    in_transaction(conn, || {
        if !super::is_hub_for_write(conn)? {
            return Err(not_a_hub());
        }
        // Asked inside the transaction: a revoke or a purge that committed
        // while this request was being applied counts for this item.
        if !device_is_active(conn, device_id)? {
            return Err(device_not_active());
        }
        let now = Utc::now();
        let now_text = now.to_rfc3339();
        let existing = read_upload(conn, device_id, origin_id)?;
        if let Some(recorded) = existing.as_ref().filter(|row| rev_sql <= row.rev) {
            return Ok(ItemOutcome {
                result: PushResult {
                    rev: Some(u64::try_from(recorded.rev).unwrap_or(0)),
                    ..answer(PushStatus::Stale)
                },
                changed: Vec::new(),
                forgot_text: false,
            });
        }
        let mut touched: BTreeSet<String> = BTreeSet::new();
        let mut forgot_text = false;
        let mut result;
        match (item, upload) {
            (PushItem::Upsert { supersedes, .. }, Some(upload)) => {
                let mut not_removed = Vec::new();
                let mut seen: BTreeSet<&str> = BTreeSet::new();
                for replaced in supersedes {
                    if replaced == origin_id || !seen.insert(replaced.as_str()) {
                        continue;
                    }
                    let Some(row) = read_upload(conn, device_id, replaced)? else {
                        // No record: the replaced id's own upsert has not
                        // arrived, and must not be stored when it does.
                        if !replaced.is_empty() && replaced.len() <= MAX_ORIGIN_ID_BYTES {
                            remove_upload(
                                conn,
                                device_id,
                                replaced,
                                rev_sql,
                                STATE_WITHDRAWN,
                                &now_text,
                            )?;
                        }
                        continue;
                    };
                    if row.state != STATE_HELD {
                        if rev_sql > row.rev {
                            conn.execute(
                                "UPDATE hub_uploads SET rev = ?3
                                  WHERE device_id = ?1 AND origin_id = ?2",
                                rusqlite::params![device_id, replaced, rev_sql],
                            )?;
                        }
                    } else if rev_sql > row.rev {
                        remove_upload(
                            conn,
                            device_id,
                            replaced,
                            rev_sql,
                            STATE_WITHDRAWN,
                            &now_text,
                        )?;
                        touched.extend(row.group_key);
                    } else {
                        not_removed.push(replaced.clone());
                    }
                }

                let key = derive::group_key(&upload.content);
                let unchanged = existing.as_ref().is_some_and(|row| {
                    row.state == STATE_HELD && row.held.as_ref() == Some(&upload.stored())
                }) && read_contributors(conn, device_id, origin_id)?
                    == upload.contributors;
                write_upload(
                    conn, device_id, origin_id, rev_sql, &key, &upload, &now_text,
                )?;
                if existing
                    .as_ref()
                    .is_some_and(|row| row.state == STATE_FORGOTTEN)
                {
                    audit(
                        conn,
                        &now_text,
                        device_id,
                        origin_id,
                        AUDIT_REUPLOAD,
                        rev_sql,
                    )?;
                }
                touched.extend(existing.and_then(|row| row.group_key));
                touched.insert(key);
                result = answer(if unchanged {
                    PushStatus::Unchanged
                } else {
                    PushStatus::Stored
                });
                result.not_removed = not_removed;
            }
            (PushItem::Withdraw { .. } | PushItem::Forget { .. }, _) => {
                let forget = matches!(item, PushItem::Forget { .. });
                let was_forgotten = existing
                    .as_ref()
                    .is_some_and(|row| row.state == STATE_FORGOTTEN);
                let state = if forget || was_forgotten {
                    STATE_FORGOTTEN
                } else {
                    STATE_WITHDRAWN
                };
                remove_upload(conn, device_id, origin_id, rev_sql, state, &now_text)?;
                if forget {
                    audit(conn, &now_text, device_id, origin_id, AUDIT_FORGET, rev_sql)?;
                    // A withdrawn upload counts: its text went without
                    // the scrub measures, and this forget asks for them.
                    forgot_text = existing
                        .as_ref()
                        .is_some_and(|row| row.state != STATE_FORGOTTEN);
                }
                touched.extend(existing.and_then(|row| row.group_key));
                result = answer(PushStatus::Removed);
            }
            // `validate` returns the upload for an upsert.
            (PushItem::Upsert { .. }, None) => return Err(ReinError::Config(UNDERIVABLE.into())),
        }

        let mut changed = Vec::new();
        for key in &touched {
            changed.extend(rederive(store, config, key, now)?);
        }
        Ok(ItemOutcome {
            result,
            changed,
            forgot_text,
        })
    })
}

/// Whether `device_id` has a row in `hub_devices` that is not revoked.
fn device_is_active(conn: &Connection, device_id: &str) -> ReinResult<bool> {
    let mut stmt = conn.prepare_cached(
        "SELECT EXISTS (SELECT 1 FROM hub_devices
                         WHERE device_id = ?1 AND revoked_at IS NULL)",
    )?;
    Ok(stmt.query_row(rusqlite::params![device_id], |row| row.get(0))?)
}

pub(super) const STATE_HELD: &str = "held";
pub(super) const STATE_WITHDRAWN: &str = "withdrawn";
pub(super) const STATE_FORGOTTEN: &str = "forgotten";

/// A validated upsert: what is stored for the upload.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Upload {
    topic: String,
    summary: String,
    content: String,
    keywords: Vec<String>,
    importance: Importance,
    source: Source,
    /// In the spelling of [`derive::instant_text`].
    created_at: String,
    updated_at: String,
    /// One per `(agent, project, origin)`, ordered by that key, with the
    /// earliest `first_seen` and the latest `last_seen` of the entries the
    /// device sent for the key, both in the spelling of
    /// [`derive::instant_text`].
    contributors: Vec<UploadContributor>,
}

/// The text columns of a held upload row.
#[derive(Debug, Clone, PartialEq, Eq)]
struct StoredFields {
    topic: String,
    summary: String,
    content: String,
    keywords: String,
    importance: String,
    source: String,
    created_at: String,
    updated_at: String,
}

impl Upload {
    fn stored(&self) -> StoredFields {
        StoredFields {
            topic: self.topic.clone(),
            summary: self.summary.clone(),
            content: self.content.clone(),
            keywords: serde_json::to_string(&self.keywords).unwrap_or_else(|_| "[]".into()),
            importance: self.importance.as_str().to_string(),
            source: self.source.as_str().to_string(),
            created_at: self.created_at.clone(),
            updated_at: self.updated_at.clone(),
        }
    }
}

/// Checks an item. `Ok(Some(_))` for an upsert that may be applied,
/// `Ok(None)` for a withdraw or forget that may, `Err` with the reason
/// otherwise. Reads nothing from the database.
///
/// `invalid`: `origin_id` empty or over [`MAX_ORIGIN_ID_BYTES`]; `rev` 0
/// or above `REV_CEILING`; and for an upsert an `importance` or `source`
/// that is not one of the stored spellings, content that is empty after
/// trimming, a `created_at`, `updated_at`, `first_seen` or `last_seen`
/// that is not an RFC 3339 time or whose UTC spelling does not read back
/// as one (a year beyond 9999), or a contributor field over
/// [`MAX_CONTRIBUTOR_FIELD_BYTES`]. `too_large`: content over
/// [`MAX_CONTENT_BYTES`], topic or summary over
/// [`MAX_TOPIC_OR_SUMMARY_BYTES`], a keyword over [`MAX_KEYWORD_BYTES`].
/// There is no limit on how many keywords, contributors or `supersedes`
/// an item carries, and `layer` and `content_hash` are not looked at.
fn validate(item: &PushItem) -> Result<Option<Upload>, RejectReason> {
    let (origin_id, rev) = match item {
        PushItem::Upsert { origin_id, rev, .. }
        | PushItem::Withdraw { origin_id, rev }
        | PushItem::Forget { origin_id, rev } => (origin_id, *rev),
    };
    if origin_id.is_empty() || origin_id.len() > MAX_ORIGIN_ID_BYTES {
        return Err(RejectReason::Invalid);
    }
    if rev == 0 || rev > REV_CEILING {
        return Err(RejectReason::Invalid);
    }
    let PushItem::Upsert {
        topic,
        summary,
        content,
        keywords,
        importance,
        source,
        created_at,
        updated_at,
        contributors,
        ..
    } = item
    else {
        return Ok(None);
    };
    // The one spelling must read back as the same instant: it is what is
    // stored and what every later derivation parses.
    let instant = |text: &str| {
        derive::parse_instant(text)
            .and_then(|at| {
                let spelled = derive::instant_text(at);
                (derive::parse_instant(&spelled) == Some(at)).then_some(spelled)
            })
            .ok_or(RejectReason::Invalid)
    };
    let importance = Importance::from_str(importance)
        .ok()
        .filter(|parsed| parsed.as_str() == importance)
        .ok_or(RejectReason::Invalid)?;
    let source = Source::from_str(source)
        .ok()
        .filter(|parsed| parsed.as_str() == source)
        .ok_or(RejectReason::Invalid)?;
    if content.trim().is_empty() {
        return Err(RejectReason::Invalid);
    }
    let created_at = instant(created_at)?;
    let updated_at = instant(updated_at)?;
    let mut merged: BTreeMap<(&str, &str, &str), (String, String)> = BTreeMap::new();
    for contributor in contributors {
        let WireContributor {
            agent,
            project,
            origin,
            first_seen,
            last_seen,
        } = contributor;
        if [agent, project, origin]
            .iter()
            .any(|field| field.len() > MAX_CONTRIBUTOR_FIELD_BYTES)
        {
            return Err(RejectReason::Invalid);
        }
        let first = instant(first_seen)?;
        let last = instant(last_seen)?;
        merged
            .entry((agent, project, origin))
            .and_modify(|(earliest, latest)| {
                if earlier(&first, earliest) {
                    earliest.clone_from(&first);
                }
                if earlier(latest, &last) {
                    latest.clone_from(&last);
                }
            })
            .or_insert((first, last));
    }
    if content.len() > MAX_CONTENT_BYTES
        || topic.len() > MAX_TOPIC_OR_SUMMARY_BYTES
        || summary.len() > MAX_TOPIC_OR_SUMMARY_BYTES
        || keywords
            .iter()
            .any(|keyword| keyword.len() > MAX_KEYWORD_BYTES)
    {
        return Err(RejectReason::TooLarge);
    }
    Ok(Some(Upload {
        topic: topic.clone(),
        summary: summary.clone(),
        content: content.clone(),
        keywords: keywords.clone(),
        importance,
        source,
        created_at,
        updated_at,
        contributors: merged
            .into_iter()
            .map(
                |((agent, project, origin), (first_seen, last_seen))| UploadContributor {
                    agent: agent.to_string(),
                    project: project.to_string(),
                    origin: origin.to_string(),
                    first_seen,
                    last_seen,
                },
            )
            .collect(),
    }))
}

/// Whether instant `a` is before instant `b`; both were written by
/// [`derive::instant_text`].
fn earlier(a: &str, b: &str) -> bool {
    match (derive::parse_instant(a), derive::parse_instant(b)) {
        (Some(a), Some(b)) => a < b,
        _ => false,
    }
}

/// A row of `hub_uploads`.
pub(super) struct UploadRow {
    pub(super) rev: i64,
    pub(super) state: String,
    pub(super) group_key: Option<String>,
    /// The text columns, when every one of them is there.
    held: Option<StoredFields>,
}

pub(super) fn read_upload(
    conn: &Connection,
    device_id: &str,
    origin_id: &str,
) -> ReinResult<Option<UploadRow>> {
    let mut stmt = conn.prepare_cached(
        "SELECT rev, state, group_key, topic, summary, content, keywords, importance, source,
                created_at, updated_at
           FROM hub_uploads WHERE device_id = ?1 AND origin_id = ?2",
    )?;
    Ok(stmt
        .query_row(rusqlite::params![device_id, origin_id], |row| {
            let text = |index: usize| row.get::<_, Option<String>>(index);
            let held = (|| {
                Some(StoredFields {
                    topic: text(3).ok()??,
                    summary: text(4).ok()??,
                    content: text(5).ok()??,
                    keywords: text(6).ok()??,
                    importance: text(7).ok()??,
                    source: text(8).ok()??,
                    created_at: text(9).ok()??,
                    updated_at: text(10).ok()??,
                })
            })();
            Ok(UploadRow {
                rev: row.get(0)?,
                state: row.get(1)?,
                group_key: row.get(2)?,
                held,
            })
        })
        .optional()?)
}

pub(super) fn read_contributors(
    conn: &Connection,
    device_id: &str,
    origin_id: &str,
) -> ReinResult<Vec<UploadContributor>> {
    let mut stmt = conn.prepare_cached(
        "SELECT agent, project, origin, first_seen, last_seen FROM hub_upload_contributors
          WHERE device_id = ?1 AND origin_id = ?2 ORDER BY agent, project, origin",
    )?;
    let rows = stmt
        .query_map(rusqlite::params![device_id, origin_id], |row| {
            Ok(UploadContributor {
                agent: row.get(0)?,
                project: row.get(1)?,
                origin: row.get(2)?,
                first_seen: row.get(3)?,
                last_seen: row.get(4)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

/// Writes the upload as held at `rev`, with its contributors.
fn write_upload(
    conn: &Connection,
    device_id: &str,
    origin_id: &str,
    rev: i64,
    group_key: &str,
    upload: &Upload,
    now: &str,
) -> ReinResult<()> {
    let fields = upload.stored();
    conn.execute(
        "INSERT INTO hub_uploads (device_id, origin_id, rev, state, group_key, topic, summary,
             content, keywords, importance, source, created_at, updated_at, received_at,
             removed_at)
         VALUES (?1, ?2, ?3, 'held', ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, NULL)
         ON CONFLICT(device_id, origin_id) DO UPDATE SET
             rev = excluded.rev, state = excluded.state, group_key = excluded.group_key,
             topic = excluded.topic, summary = excluded.summary, content = excluded.content,
             keywords = excluded.keywords, importance = excluded.importance,
             source = excluded.source, created_at = excluded.created_at,
             updated_at = excluded.updated_at, received_at = excluded.received_at,
             removed_at = NULL",
        rusqlite::params![
            device_id,
            origin_id,
            rev,
            group_key,
            fields.topic,
            fields.summary,
            fields.content,
            fields.keywords,
            fields.importance,
            fields.source,
            fields.created_at,
            fields.updated_at,
            now,
        ],
    )?;
    conn.execute(
        "DELETE FROM hub_upload_contributors WHERE device_id = ?1 AND origin_id = ?2",
        rusqlite::params![device_id, origin_id],
    )?;
    let mut insert = conn.prepare_cached(
        "INSERT INTO hub_upload_contributors
             (device_id, origin_id, agent, project, origin, first_seen, last_seen)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
    )?;
    for contributor in &upload.contributors {
        insert.execute(rusqlite::params![
            device_id,
            origin_id,
            contributor.agent,
            contributor.project,
            contributor.origin,
            contributor.first_seen,
            contributor.last_seen,
        ])?;
    }
    Ok(())
}

/// Leaves `(device, origin_id)` as a removed upload at `rev`: `state`, no
/// text in any column, no contributor rows. Writes the row when there is
/// none (a tombstone). `removed_at` keeps the time of the first removal.
pub(super) fn remove_upload(
    conn: &Connection,
    device_id: &str,
    origin_id: &str,
    rev: i64,
    state: &str,
    now: &str,
) -> ReinResult<()> {
    conn.execute(
        "INSERT INTO hub_uploads (device_id, origin_id, rev, state, received_at, removed_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?5)
         ON CONFLICT(device_id, origin_id) DO UPDATE SET
             rev = excluded.rev, state = excluded.state, group_key = NULL, topic = NULL,
             summary = NULL, content = NULL, keywords = NULL, importance = NULL,
             source = NULL, created_at = NULL, updated_at = NULL,
             removed_at = COALESCE(removed_at, excluded.removed_at)",
        rusqlite::params![device_id, origin_id, rev, state, now],
    )?;
    conn.execute(
        "DELETE FROM hub_upload_contributors WHERE device_id = ?1 AND origin_id = ?2",
        rusqlite::params![device_id, origin_id],
    )?;
    Ok(())
}

pub(super) fn audit(
    conn: &Connection,
    now: &str,
    device_id: &str,
    origin_id: &str,
    action: &str,
    rev: i64,
) -> ReinResult<()> {
    conn.execute(
        "INSERT INTO hub_audit (at, device_id, origin_id, action, rev)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        rusqlite::params![now, device_id, origin_id, action, rev],
    )?;
    Ok(())
}

/// The held uploads of a group, with their contributors.
fn held_uploads(conn: &Connection, group_key: &str) -> ReinResult<Vec<HeldUpload>> {
    let mut stmt = conn.prepare_cached(
        "SELECT device_id, origin_id, topic, summary, content, keywords, importance, source,
                created_at
           FROM hub_uploads WHERE group_key = ?1 AND state = 'held'",
    )?;
    let underivable = || ReinError::Config(UNDERIVABLE.into());
    let rows = stmt
        .query_map(rusqlite::params![group_key], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, String>(6)?,
                row.get::<_, String>(7)?,
                row.get::<_, String>(8)?,
            ))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    let mut uploads = Vec::with_capacity(rows.len());
    for (device_id, origin_id, topic, summary, content, keywords, importance, source, created_at) in
        rows
    {
        let contributors = read_contributors(conn, &device_id, &origin_id)?;
        uploads.push(HeldUpload {
            keywords: serde_json::from_str(&keywords).map_err(|_| underivable())?,
            importance: Importance::from_str(&importance).map_err(|_| underivable())?,
            source: Source::from_str(&source).map_err(|_| underivable())?,
            device_id,
            origin_id,
            topic,
            summary,
            content,
            created_at,
            contributors,
        });
    }
    Ok(uploads)
}

/// What a group's held uploads derive to right now.
fn derive_group(conn: &Connection, group_key: &str) -> ReinResult<Option<DerivedMemory>> {
    derive::derive(&held_uploads(conn, group_key)?).map_err(|error| {
        tracing::debug!(error = %error, "a group could not be derived");
        ReinError::Config(UNDERIVABLE.into())
    })
}

pub(super) fn group_memory_id(conn: &Connection, group_key: &str) -> ReinResult<Option<String>> {
    Ok(conn
        .query_row(
            "SELECT memory_id FROM hub_groups WHERE group_key = ?1",
            rusqlite::params![group_key],
            |row| row.get(0),
        )
        .optional()?)
}

/// Makes the memory of one group what its held uploads derive to, inside
/// the caller's transaction: no upload left, the memory and the group row
/// go; the stored row is what the group derives to, it is left alone;
/// otherwise the row is replaced (or created, with an id drawn once for
/// the group). Returns the memory that changed, if one did.
pub(super) fn rederive(
    store: &SqliteStore,
    config: &ReinConfig,
    group_key: &str,
    now: chrono::DateTime<Utc>,
) -> ReinResult<Option<ChangedMemory>> {
    let conn = store.conn();
    let memory_id = group_memory_id(conn, group_key)?;
    let Some(derived) = derive_group(conn, group_key)? else {
        let Some(memory_id) = memory_id else {
            return Ok(None);
        };
        store.remove_derived_memory(&memory_id)?;
        conn.execute(
            "DELETE FROM hub_groups WHERE group_key = ?1",
            rusqlite::params![group_key],
        )?;
        return Ok(Some(ChangedMemory {
            memory_id,
            vector_dropped: true,
        }));
    };
    let memory_id = match memory_id {
        Some(memory_id) => memory_id,
        None => {
            let memory_id = ulid::Ulid::new().to_string();
            conn.execute(
                "INSERT INTO hub_groups (group_key, memory_id) VALUES (?1, ?2)",
                rusqlite::params![group_key, memory_id],
            )?;
            memory_id
        }
    };
    if store
        .stored_derived(&memory_id)?
        .is_some_and(|stored| stored.equals(&derived))
    {
        return Ok(None);
    }
    let decay_lambda = config.decay.base_lambda * derived.importance.decay_factor();
    let written = store.replace_derived_memory(&memory_id, &derived, decay_lambda, now)?;
    Ok(Some(ChangedMemory {
        memory_id,
        vector_dropped: matches!(written, DerivedWrite::Replaced { vector_kept: false }),
    }))
}

/// How a group's stored memory differs from what its uploads derive to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DifferenceKind {
    /// The group has held uploads and a memory id, and no row with it.
    MissingRow,
    /// The row is not what the uploads derive to.
    Differs,
    /// Held uploads share this text and `hub_groups` has no row for it.
    NoGroupRow,
    /// `hub_groups` has a row and no held upload has this text.
    EmptyGroup,
    /// The held uploads cannot be combined (a stored value is damaged).
    Underivable,
}

/// One group whose memory is not what its uploads derive to.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct GroupDifference {
    pub group_key: String,
    pub memory_id: Option<String>,
    pub kind: DifferenceKind,
}

/// What [`verify`] found.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct VerifyReport {
    /// Groups looked at: those of `hub_groups` and those of held uploads.
    pub groups: usize,
    /// The groups whose memory is not what their uploads derive to.
    pub differences: Vec<GroupDifference>,
    /// Ids of memories no group stands behind.
    pub memories_without_group: Vec<String>,
}

impl VerifyReport {
    /// Whether every memory is exactly what the upload records derive to.
    pub fn is_clean(&self) -> bool {
        self.differences.is_empty() && self.memories_without_group.is_empty()
    }

    /// What `rein hub server verify` prints: counts, and no id or text.
    pub fn render(&self) -> String {
        if self.is_clean() {
            return format!(
                "Checked {} groups of uploads: every memory is what its uploads derive to.\n",
                self.groups
            );
        }
        let mut out = format!(
            "Checked {} groups of uploads: {} are not what their uploads derive to.\n",
            self.groups,
            self.differences.len()
        );
        for (kind, what) in [
            (DifferenceKind::MissingRow, "whose memory is missing"),
            (DifferenceKind::Differs, "whose memory differs"),
            (DifferenceKind::NoGroupRow, "without a group row"),
            (DifferenceKind::EmptyGroup, "without any upload"),
            (
                DifferenceKind::Underivable,
                "whose uploads cannot be combined",
            ),
        ] {
            let count = self.differences.iter().filter(|d| d.kind == kind).count();
            if count > 0 {
                out.push_str(&format!("  {count} {what}\n"));
            }
        }
        match self.memories_without_group.len() {
            0 => {}
            1 => out.push_str("1 memory that no group stands behind.\n"),
            n => out.push_str(&format!("{n} memories that no group stands behind.\n")),
        }
        out.push_str(
            "Nothing was changed. `--json` names the groups and memories; `rein hub origin \
             <memory id>` shows the uploads behind one.\n",
        );
        out
    }
}

/// Derives every group again from its held uploads and compares the result
/// with the stored memory (topic, summary, content, keywords, importance,
/// source, layer, `created_at`, provenance set). Reads only, in one read
/// transaction, so pushes may run next to it.
pub fn verify(store: &SqliteStore) -> ReinResult<VerifyReport> {
    let conn = store.conn();
    let own = conn.is_autocommit();
    if own {
        conn.execute_batch("BEGIN")?;
    }
    let report = verify_in_snapshot(store);
    if own {
        let _ = conn.execute_batch("COMMIT");
    }
    report
}

fn verify_in_snapshot(store: &SqliteStore) -> ReinResult<VerifyReport> {
    let conn = store.conn();
    let mut groups: BTreeMap<String, Option<String>> = BTreeMap::new();
    {
        let mut stmt = conn.prepare("SELECT group_key, memory_id FROM hub_groups")?;
        for row in stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))? {
            let (group_key, memory_id): (String, String) = row?;
            groups.insert(group_key, Some(memory_id));
        }
        let mut stmt = conn.prepare(
            "SELECT DISTINCT group_key FROM hub_uploads
              WHERE state = 'held' AND group_key IS NOT NULL",
        )?;
        for row in stmt.query_map([], |row| row.get::<_, String>(0))? {
            groups.entry(row?).or_insert(None);
        }
    }
    let mut report = VerifyReport {
        groups: groups.len(),
        ..Default::default()
    };
    for (group_key, memory_id) in groups {
        let kind = match (derive_group(conn, &group_key), &memory_id) {
            (Err(_), _) => Some(DifferenceKind::Underivable),
            (Ok(None), _) => Some(DifferenceKind::EmptyGroup),
            (Ok(Some(_)), None) => Some(DifferenceKind::NoGroupRow),
            (Ok(Some(derived)), Some(memory_id)) => match store.stored_derived(memory_id)? {
                None => Some(DifferenceKind::MissingRow),
                Some(stored) if !stored.equals(&derived) => Some(DifferenceKind::Differs),
                Some(_) => None,
            },
        };
        if let Some(kind) = kind {
            report.differences.push(GroupDifference {
                group_key,
                memory_id,
                kind,
            });
        }
    }
    let mut stmt = conn.prepare(
        "SELECT id FROM memories
          WHERE id NOT IN (SELECT memory_id FROM hub_groups) ORDER BY id",
    )?;
    report.memories_without_group = stmt
        .query_map([], |row| row.get(0))?
        .collect::<Result<Vec<String>, _>>()?;
    Ok(report)
}

#[cfg(test)]
#[path = "ingest_tests.rs"]
mod tests;
