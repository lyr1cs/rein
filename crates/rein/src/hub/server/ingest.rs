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
//! once per request, after its last item. Each item's transaction records
//! which memories that is still to do for, and a forget's that the scrub
//! is still to run (`hub_state` rows, [`note_reindex`] and
//! [`note_scrub`]); [`settle`] does the work and removes the records. A
//! process killed in between leaves them, and the next request, operator
//! command or server start settles them.

use super::derive::{self, DerivedMemory, HeldUpload, UploadContributor};
use crate::config::ReinConfig;
use crate::hub::outbox::in_transaction;
use crate::hub::protocol::{
    PushItem, PushRequest, PushResponse, PushResult, PushStatus, RejectReason, WireContributor,
    HUB_PROTOCOL_VERSION,
};
use crate::hub::state::REV_CEILING;
use crate::store::derived::{DerivedWrite, IndexWait};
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

/// Most items a request may hold. More is not a device's request: a device
/// ends a request at `hub::push::MAX_REQUEST_ITEMS` items and at
/// `hub::push::MAX_REQUEST_BYTES` bytes, and the smallest item there is (a
/// forget of a one-byte id) takes 40 bytes of a request, so not even a
/// device that splits by bytes alone sends this many
/// (`a_request_a_device_can_send_is_never_over_the_item_bound`). A request
/// over it is refused as a whole ([`TOO_MANY_ITEMS`]): each item is a
/// transaction, and a body of the size the server accepts could hold tens
/// of thousands.
///
/// How many keywords, contributors or `supersedes` one item carries is not
/// limited: a device's memory can legitimately have any number of each,
/// and an item the hub refuses is one the device can never deliver. They
/// are bounded by the size of the body.
pub const MAX_REQUEST_ITEMS: usize = 16_384;

/// What [`apply_request`] says for a request with more than
/// [`MAX_REQUEST_ITEMS`] items (kind `BadRequest`).
pub const TOO_MANY_ITEMS: &str = "the request holds more items than one push request may";

/// What [`apply_request`] says for a request whose `protocol` this hub
/// does not speak (kind `BadRequest`).
pub const UNSUPPORTED_PROTOCOL: &str = "this hub does not speak the request's protocol version";
/// The fixed sentence of a request [`apply_request`] refused whole
/// (`error` of kind `BadRequest`), for the caller that answers with it.
pub fn refusal_text(error: &ReinError) -> &'static str {
    match error {
        ReinError::Kinded { inner, .. } => refusal_text(inner),
        ReinError::Config(text) if text == TOO_MANY_ITEMS => TOO_MANY_ITEMS,
        _ => UNSUPPORTED_PROTOCOL,
    }
}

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

/// `hub_state` key prefix of a memory whose side indexes are still to be
/// brought up to date ([`settle`]).
pub const KEY_REINDEX_PREFIX: &str = "reindex:";
/// `hub_state` key that says the scrub measures of a forget are still to
/// run ([`settle`]).
pub const KEY_SCRUB_PENDING: &str = "scrub_pending";

/// How many recorded index refreshes [`settle`] reads and does at a
/// time: one writer and one commit in Tantivy and one lock on HNSW for as
/// many, then the next. However many are recorded, all are gone through.
pub const REINDEX_PASS: usize = 20_000;

/// How long the checkpoint of the scrub, and the removal of the records
/// of finished work, wait for another connection. They run at the end of
/// a request, before the answer; what they could not do stays recorded
/// and is done by a later one.
const SCRUB_CHECKPOINT_WAIT: std::time::Duration = std::time::Duration::from_millis(250);
/// The busy timeout every rein connection has (`store/pool.rs`), put back
/// after the checkpoint.
const CONNECTION_BUSY_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

/// One at a time per database in this process: the work on the side
/// indexes after a request or a command, and the scrub. Keyed by the
/// database's path; a server has one, the tests of one binary have many.
static INDEX_GATES: std::sync::Mutex<
    BTreeMap<std::path::PathBuf, std::sync::Arc<std::sync::Mutex<()>>>,
> = std::sync::Mutex::new(BTreeMap::new());

fn index_gate(store: &SqliteStore) -> std::sync::Arc<std::sync::Mutex<()>> {
    INDEX_GATES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .entry(store.db_path().to_path_buf())
        .or_default()
        .clone()
}

/// Runs `body` with the connection waiting only [`SCRUB_CHECKPOINT_WAIT`]
/// for a database another connection holds, and puts the usual wait back.
/// For what runs before an answer and can be left for a later call.
fn with_a_short_wait<T>(conn: &Connection, body: impl FnOnce() -> T) -> T {
    let _ = conn.busy_timeout(SCRUB_CHECKPOINT_WAIT);
    let out = body();
    let _ = conn.busy_timeout(CONNECTION_BUSY_WAIT);
    out
}

/// What is recorded as still to do for the side indexes and the scrub:
/// what [`settle`] left undone, and what [`pending`] reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct Settled {
    /// Memories whose side indexes are still to be brought up to date.
    pub reindex_pending: usize,
    /// The scrub measures of a forget are still to run, or to be finished.
    pub scrub_pending: bool,
    /// The records could not be read: whether something is still to do is
    /// not known, and is taken as yes.
    pub unread: bool,
}

impl Settled {
    /// Nothing is recorded as still to do.
    pub fn is_done(&self) -> bool {
        *self == Self::default()
    }
}

/// Records, in the transaction that changed it, that the side indexes are
/// still to be brought up to date for a derived memory: a `hub_state` row
/// under [`KEY_REINDEX_PREFIX`] and the memory's id. It is committed with
/// the change, so a process that is killed before it reached Tantivy and
/// HNSW leaves the row, and [`settle`] finds it.
///
/// The value is a token drawn for this change and whether the memory's
/// vector may be gone (kept once it was set): `<token>:<0 or 1>`.
/// [`settle`] removes the row only while it still holds the value it read,
/// so a change committed while a refresh was running keeps its own record.
/// A settle that brought Tantivy up to date and could not write HNSW adds
/// [`TANTIVY_DONE`] to the value, and the record then stands for HNSW
/// alone; a later change writes it without the mark again.
pub(super) fn note_reindex(conn: &Connection, memory: &ChangedMemory) -> ReinResult<()> {
    let key = format!("{KEY_REINDEX_PREFIX}{}", memory.memory_id);
    let dropped = memory.vector_dropped
        || crate::hub::state::get(conn, &key)?.is_some_and(|value| vector_may_be_gone(&value));
    crate::hub::state::set(
        conn,
        &key,
        &format!("{}:{}", ulid::Ulid::new(), u8::from(dropped)),
    )
}

/// Records, in the transaction of a removal on request (a forget, an
/// operator's forget or purge), that the scrub measures are still to run:
/// the `hub_state` row [`KEY_SCRUB_PENDING`], with a token drawn for this
/// removal. [`settle`] removes it once the scrub is done, and only while
/// it still holds the token it read.
pub(super) fn note_scrub(conn: &Connection) -> ReinResult<()> {
    crate::hub::state::set(conn, KEY_SCRUB_PENDING, &ulid::Ulid::new().to_string())
}

/// What a settle adds to a reindex record once Tantivy holds the memory
/// as the database does and only HNSW is still to do.
const TANTIVY_DONE: &str = ":t";

/// Whether a reindex record's value says the memory's vector may be gone.
fn vector_may_be_gone(value: &str) -> bool {
    value
        .strip_suffix(TANTIVY_DONE)
        .unwrap_or(value)
        .ends_with(":1")
}

/// One recorded index refresh.
struct Reindex {
    key: String,
    value: String,
}

impl Reindex {
    fn memory_id(&self) -> &str {
        &self.key[KEY_REINDEX_PREFIX.len()..]
    }

    fn tantivy_done(&self) -> bool {
        self.value.ends_with(TANTIVY_DONE)
    }
}

/// Up to `limit` recorded index refreshes whose key is above `after`, in
/// key order.
fn reindex_page(conn: &Connection, after: &str, limit: usize) -> ReinResult<Vec<Reindex>> {
    // A range over the primary key, not `LIKE`: the prefix ends in `:`,
    // and `;` is the next byte.
    let mut stmt = conn.prepare_cached(
        "SELECT key, value FROM hub_state
          WHERE key > ?1 AND key < 'reindex;' AND typeof(value) = 'text'
          ORDER BY key LIMIT ?2",
    )?;
    let rows = stmt
        .query_map(
            rusqlite::params![after, i64::try_from(limit).unwrap_or(i64::MAX)],
            |row| {
                Ok(Reindex {
                    key: row.get(0)?,
                    value: row.get(1)?,
                })
            },
        )?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

/// What the database records as still to do for the side indexes and the
/// scrub. Reads two index ranges of `hub_state` and nothing else. Never
/// fails: what cannot be read is reported as [`Settled::unread`].
pub fn pending(conn: &Connection) -> Settled {
    let read = (|| -> ReinResult<Settled> {
        let reindex: i64 = conn.query_row(
            "SELECT COUNT(*) FROM hub_state
              WHERE key > 'reindex:' AND key < 'reindex;' AND typeof(value) = 'text'",
            [],
            |row| row.get(0),
        )?;
        Ok(Settled {
            reindex_pending: usize::try_from(reindex).unwrap_or(usize::MAX),
            scrub_pending: crate::hub::state::read(conn, KEY_SCRUB_PENDING)?.is_some(),
            unread: false,
        })
    })();
    read.unwrap_or_else(|error| {
        tracing::debug!(error = %error, "the records of pending hub work could not be read");
        Settled {
            reindex_pending: 0,
            scrub_pending: false,
            unread: true,
        }
    })
}

/// What an operator command and `rein hub server status` print about work
/// that is recorded as still to do; nothing when there is none. `hub` is
/// whether the database is a hub, which decides what can finish it.
pub fn render_left(left: &Settled, hub: bool) -> String {
    match left_in_words(left) {
        Some(what) => format!(
            "Still to do: {what}. It stays recorded in the database and is finished by {}. \
             `rein hub server status` shows it.\n",
            finished_by(hub)
        ),
        None => String::new(),
    }
}

/// What finishes recorded work, in words: on a hub, and on a database
/// that is none any more (`rein hub server disable --purge` can leave
/// work there, where no device pushes and no upload is left to remove).
pub(super) fn finished_by(hub: bool) -> &'static str {
    if hub {
        "a server that is running on this database (it looks for such work once a minute), \
         the next push of a device, the next `rein hub upload forget` or `rein hub device \
         purge`, or the next start of the server, whichever comes first"
    } else {
        "a server that is running on this database (it looks for such work once a minute), \
         the next start of the server on it, or by running `rein hub server disable --purge` \
         again"
    }
}

/// What `left` holds, as a clause; `None` when it holds nothing. Counts
/// only.
pub(super) fn left_in_words(left: &Settled) -> Option<String> {
    let mut what = Vec::new();
    match left.reindex_pending {
        0 => {}
        1 => what.push("the search indexes are not up to date for 1 memory".to_string()),
        n => what.push(format!(
            "the search indexes are not up to date for {n} memories"
        )),
    }
    if left.scrub_pending {
        what.push(
            "the scrub after a removal has not finished (the write-ahead log or the files of \
             the full-text index may still hold removed text)"
                .to_string(),
        );
    }
    if left.unread {
        what.push("the records of pending index and scrub work could not be read".to_string());
    }
    (!what.is_empty()).then(|| what.join("; "))
}

/// Removes a record [`settle`] acted on, unless it was written again.
fn clear_pending(conn: &Connection, key: &str, value: &str) -> ReinResult<()> {
    conn.execute(
        "DELETE FROM hub_state WHERE key = ?1 AND value = ?2",
        rusqlite::params![key, value],
    )?;
    Ok(())
}

/// Does what is recorded as still to do: brings Tantivy and HNSW up to
/// date for every memory under [`KEY_REINDEX_PREFIX`] (from what the
/// database holds now, so doing it twice is harmless), and runs the scrub
/// measures when [`KEY_SCRUB_PENDING`] is set. A record is removed once
/// its work is done and stays otherwise, for the next call.
///
/// The scrub rewrites the Tantivy segments that hold deleted documents,
/// so it is only of use once the forgotten memory's document is deleted
/// there. Hence the order: the scrub record is read first, then the index
/// work is done, and the scrub runs and its record is removed only when
/// Tantivy was brought up to date for every record that was read, and
/// only while the record still holds what was read first. A forget
/// committed after that read has a record of its own, which this call
/// leaves; a Tantivy refresh that could not be done leaves both.
///
/// Returns what the database records as still to do afterwards
/// ([`pending`]). Never fails.
pub fn settle(store: &SqliteStore) -> Settled {
    settle_in_passes(store, REINDEX_PASS)
}

/// [`settle`] with the number of records one pass takes.
fn settle_in_passes(store: &SqliteStore, pass: usize) -> Settled {
    settle_waiting(store, pass, IndexWait::Patient)
}

/// [`settle`] with the number of records one pass takes and how long the
/// index work waits for a writer or a lock another process holds.
fn settle_waiting(store: &SqliteStore, pass: usize, wait: IndexWait) -> Settled {
    let gate = index_gate(store);
    let _gate = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    settle_gated(store, pass, true, wait)
}

/// The scrub record as read before the index work.
enum ScrubRecord {
    Absent,
    /// The stored value; `None` for one that is not text.
    Present(Option<String>),
}

/// [`settle`], for a caller that holds the index gate. Without `scrub`
/// only the index work is done. `wait` is how long the index work waits
/// for a writer or a lock another process holds.
fn settle_gated(store: &SqliteStore, pass: usize, scrub: bool, wait: IndexWait) -> Settled {
    let conn = store.conn();
    let record = if scrub {
        match crate::hub::state::read(conn, KEY_SCRUB_PENDING) {
            Ok(None) => ScrubRecord::Absent,
            Ok(Some(token)) => ScrubRecord::Present(token),
            Err(error) => {
                // Left for a call that can read it.
                tracing::debug!(error = %error, "the pending scrub could not be read");
                ScrubRecord::Absent
            }
        }
    } else {
        ScrubRecord::Absent
    };
    let tantivy_current = settle_indexes(store, pass, wait);
    #[cfg(test)]
    after_index_settle(store);
    if let (ScrubRecord::Present(token), true) = (record, tantivy_current) {
        settle_scrub(store, token.as_deref());
    }
    pending(conn)
}

#[cfg(test)]
thread_local! {
    // How long an operator command on this thread goes on trying
    // ([`settle_before_reporting`]). Nothing unless a test sets it: the
    // tests that leave work on purpose do not wait for it.
    pub(crate) static OPERATOR_PATIENCE: std::cell::Cell<std::time::Duration> =
        const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

/// [`settle`] for an operator command that is about to say what it left
/// ([`render_left`]): while work is left it is tried again, after
/// [`SETTLE_RETRY_FIRST`] at first and twice as long each time, until
/// [`CONNECTION_BUSY_WAIT`] has passed since the first try, which is as
/// long as any rein connection waits for a database another one holds.
/// What usually keeps a settle from finishing ends within that: a reader
/// on the write-ahead log (a recall, the GUI, `rein hub server verify`),
/// another request's index work. A try that itself took that long (the
/// index writer stayed locked) is followed by the last one only.
///
/// Every try but the last does not wait for the HNSW lock when another
/// process holds it (a server's rebuild holds it for as long as the
/// rebuild takes): it leaves the record and goes on. The last try, the
/// one made when the time is over, waits for that lock until it is free,
/// since nothing of the command comes after it.
///
/// The command line has nothing that tries again after it has returned;
/// a server that is running on the database looks for what it left
/// ([`settle_later_if_pending`]).
pub fn settle_before_reporting(store: &SqliteStore) -> Settled {
    #[cfg(test)]
    let for_at_most = OPERATOR_PATIENCE.with(|patience| patience.get());
    #[cfg(not(test))]
    let for_at_most = CONNECTION_BUSY_WAIT;
    settle_retrying(
        store,
        SETTLE_RETRY_FIRST,
        for_at_most,
        &mut std::time::Instant::now,
        &mut |wait| std::thread::sleep(wait),
    )
}

/// [`settle_before_reporting`] with its first wait, how long it goes on,
/// its clock and its sleep.
fn settle_retrying(
    store: &SqliteStore,
    first_wait: std::time::Duration,
    for_at_most: std::time::Duration,
    now: &mut dyn FnMut() -> std::time::Instant,
    sleep: &mut dyn FnMut(std::time::Duration),
) -> Settled {
    let give_up = now() + for_at_most;
    let mut wait = first_wait;
    loop {
        let remaining = give_up.saturating_duration_since(now());
        let last = remaining.is_zero();
        let for_the_indexes = if last {
            IndexWait::Patient
        } else {
            IndexWait::NotForTheHnswLock
        };
        let left = settle_waiting(store, REINDEX_PASS, for_the_indexes);
        if left.is_done() || last {
            return left;
        }
        let remaining = give_up.saturating_duration_since(now());
        sleep(wait.min(remaining));
        wait = wait.saturating_mul(2);
    }
}

/// [`settle`] when the server starts: what the last process left recorded
/// when it was killed is done now, on the calling thread, and what could
/// not be done is handed to the background settle ([`settle_later`]).
/// Opens the store only to look; a database without such a record is left
/// alone. Never fails.
///
/// Before the settle, what an interrupted rebuild of the full-text index
/// left is put in order (`search::warmup::cleanup_tantivy_staging`): a
/// process killed between the two renames of the swap leaves no index
/// directory and the old one moved aside, and a settle that found it so
/// would open a new empty index, clear its records against that, and
/// leave the old directory with the documents it was to remove. The
/// cleanup moves the old directory back and marks the index for a
/// rebuild. It does nothing while the rebuild lock is held, by a rebuild
/// in another process (the settle then finds it running and leaves the
/// records) or, for an instant, by a thread that is asking whether one
/// runs (the settle then goes on without the cleanup). It is called only
/// when work is recorded.
pub fn settle_at_start(config: &ReinConfig) {
    let store = match config.open_store() {
        Ok(store) => store,
        Err(error) => {
            tracing::debug!(error = %error, "the store did not open to settle hub work");
            return;
        }
    };
    if pending(store.conn()).is_done() {
        return;
    }
    if store.db_path().to_str() != Some(":memory:") {
        crate::search::warmup::cleanup_tantivy_staging(store.db_path());
    }
    let left = settle(&store);
    tracing::info!(
        reindex_pending = left.reindex_pending,
        scrub_pending = left.scrub_pending,
        "hub: did the index and scrub work an earlier process left recorded"
    );
    // What could not be done now is tried again in the background.
    if !left.is_done() {
        drop(store);
        settle_later(config);
    }
}

/// The databases a background [`settle`] is queued or running for, by
/// path, each with whether it was asked for again since its thread last
/// began a run.
struct SettleQueue {
    waiting: std::sync::Mutex<BTreeMap<std::path::PathBuf, bool>>,
    /// Wakes a thread that waits before its next try.
    asked: std::sync::Condvar,
}

static SETTLE_QUEUE: SettleQueue = SettleQueue {
    waiting: std::sync::Mutex::new(BTreeMap::new()),
    asked: std::sync::Condvar::new(),
};

impl SettleQueue {
    fn waiting(&self) -> std::sync::MutexGuard<'_, BTreeMap<std::path::PathBuf, bool>> {
        self.waiting
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Whether a background settle is queued or running for the database.
#[cfg(test)]
pub(crate) fn settle_queued(path: &std::path::Path) -> bool {
    SETTLE_QUEUE.waiting().contains_key(path)
}

/// The first wait of a background settle that left work. Each further
/// one is twice as long, up to [`SETTLE_RETRY_MOST`].
const SETTLE_RETRY_FIRST: std::time::Duration = SCRUB_CHECKPOINT_WAIT;
/// The longest wait between two tries of a background settle. What keeps
/// a settle from finishing (a reader on the write-ahead log, an index
/// writer another process holds, a rebuild of the index) ends on its own;
/// a try that finds it still there costs one short wait for the database
/// and at most one wait for the index writer.
const SETTLE_RETRY_MOST: std::time::Duration = std::time::Duration::from_secs(60);

// Per database file: how many background settle threads were started.
#[cfg(test)]
pub(crate) static SETTLE_THREADS: std::sync::Mutex<BTreeMap<std::path::PathBuf, usize>> =
    std::sync::Mutex::new(BTreeMap::new());

// Per database file: every wait a background settle chose between two
// tries, in order.
#[cfg(test)]
pub(crate) static SETTLE_WAITS: std::sync::Mutex<
    BTreeMap<std::path::PathBuf, Vec<std::time::Duration>>,
> = std::sync::Mutex::new(BTreeMap::new());

/// Takes a database out of the queue when the thread of its background
/// settle ends by a panic. Without it the entry would stay, and every
/// later [`settle_later`] for the database would only mark it as asked
/// for again and start no thread. The records stay in the database: the
/// next call starts a new thread for them.
///
/// This runs only where a panic unwinds (dev and test builds). The release
/// profile is built with `panic = "abort"`: there a panic ends the
/// process, nothing is dropped, and the next start settles the records.
struct QueuedSettle<'a>(&'a std::path::Path);

impl Drop for QueuedSettle<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            SETTLE_QUEUE.waiting().remove(self.0);
            tracing::warn!(
                "the hub's background index and scrub work ended unexpectedly; what is left \
                 stays recorded and is done by the next request, operator command or start"
            );
        }
    }
}

/// Has [`settle`] run on a thread of its own, so that the caller can
/// answer first. One thread per database at a time. It runs [`settle`]
/// and, while work is left recorded, waits and runs it again, each wait
/// twice as long as the one before up to a minute, until nothing is
/// recorded any more or the process ends. A call while it runs or waits
/// has it run once more at once: a call during a run makes the waits
/// start from the first again, while a call that ends a wait early only
/// ends that wait, and the next one is still twice as long. Before the
/// thread ends it reads, under the queue's lock, whether it was asked
/// for again since its run began (the flag a call sets, not the records
/// in the database), so what a request recorded meanwhile is not left
/// behind.
///
/// A plain thread the server never joins, not a task of the runtime's
/// blocking pool, which a shutdown would wait for: if the process ends
/// first, the records in the database stay and the next request, operator
/// command or start settles them, or the next look of a running server
/// ([`settle_later_if_pending`]).
pub fn settle_later(config: &ReinConfig) {
    settle_later_with(config, SETTLE_RETRY_FIRST, SETTLE_RETRY_MOST)
}

/// [`settle_later`] with the first and the longest wait between tries.
fn settle_later_with(
    config: &ReinConfig,
    first_wait: std::time::Duration,
    longest_wait: std::time::Duration,
) {
    queue_settle(config, first_wait, longest_wait, true);
}

/// How often a running server looks whether index or scrub work is
/// recorded that no thread of it is doing ([`settle_later_if_pending`]):
/// as often as a background settle that is waiting tries at its slowest.
pub const SETTLE_LOOK_EVERY: std::time::Duration = SETTLE_RETRY_MOST;

/// Starts the background settle ([`settle_later`]) when the database
/// records index or scrub work and no background settle is queued or
/// running for it. For a running server, on a timer
/// ([`SETTLE_LOOK_EVERY`]): work that another process left (a removal
/// command on the command line that found a reader on the write-ahead
/// log) has no request of this server to start it, and after the last
/// device was purged no push may ever come.
///
/// It looks at the records and not at the role. Only a hub writes them,
/// so on a database that never was one this is two reads of an index
/// range that find nothing; and what `rein hub server disable --purge`
/// left on a database that is no hub any more is found too. It reads
/// through a read-only connection that initialises nothing, creates no
/// database that is not there, and leaves a settle that is already
/// waiting alone, so that its waits keep growing. Records that cannot be
/// read start nothing. Returns whether it started one.
pub fn settle_later_if_pending(config: &ReinConfig) -> bool {
    settle_later_if_pending_with(config, SETTLE_RETRY_FIRST, SETTLE_RETRY_MOST)
}

fn settle_later_if_pending_with(
    config: &ReinConfig,
    first_wait: std::time::Duration,
    longest_wait: std::time::Duration,
) -> bool {
    let path = config.resolve_db_path();
    if path.to_str() == Some(":memory:") || !path.exists() {
        return false;
    }
    if SETTLE_QUEUE.waiting().contains_key(&path) {
        return false;
    }
    let recorded = (|| -> ReinResult<Settled> {
        let conn = Connection::open_with_flags(
            &path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.busy_timeout(SCRUB_CHECKPOINT_WAIT)?;
        Ok(pending(&conn))
    })();
    match recorded {
        Ok(left) if left.reindex_pending > 0 || left.scrub_pending => {
            queue_settle(config, first_wait, longest_wait, false)
        }
        Ok(_) => false,
        Err(error) => {
            tracing::debug!(error = %error, "the database did not open to look for hub work");
            false
        }
    }
}

/// Queues the background settle for the database and starts its thread.
/// When one is queued or running already: with `wake` it is asked to run
/// once more at once (its waits start from the first again when the call
/// came during a run; a call that ends a wait early leaves the next wait
/// twice as long as the one it ended), without it nothing is done.
/// Returns whether a thread was started.
fn queue_settle(
    config: &ReinConfig,
    first_wait: std::time::Duration,
    longest_wait: std::time::Duration,
    wake: bool,
) -> bool {
    let path = config.resolve_db_path();
    {
        let mut waiting = SETTLE_QUEUE.waiting();
        if let Some(again) = waiting.get_mut(&path) {
            if wake {
                *again = true;
                SETTLE_QUEUE.asked.notify_all();
            }
            return false;
        }
        waiting.insert(path.clone(), false);
    }
    let config = config.clone();
    let queued = path.clone();
    let spawned = std::thread::Builder::new()
        .name("rein-hub-settle".to_string())
        .spawn(move || settle_until_done(&config, &queued, first_wait, longest_wait));
    if spawned.is_err() {
        SETTLE_QUEUE.waiting().remove(&path);
        tracing::warn!(
            "no thread for the hub's index and scrub work; the next request or start does it"
        );
        return false;
    }
    true
}

/// The body of the background settle's thread ([`settle_later`]).
fn settle_until_done(
    config: &ReinConfig,
    path: &std::path::Path,
    first_wait: std::time::Duration,
    longest_wait: std::time::Duration,
) {
    #[cfg(test)]
    {
        *SETTLE_THREADS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(path.to_path_buf())
            .or_default() += 1;
    }
    // Not on a return: the entry is removed there under the queue's lock,
    // and one that a later call put in is not this thread's to remove.
    let _queued = QueuedSettle(path);
    let mut wait = first_wait;
    let mut warned = false;
    loop {
        if let Some(again) = SETTLE_QUEUE.waiting().get_mut(path) {
            *again = false;
        }
        // A database that is gone has nothing to settle, and is not
        // created here.
        let left = if path.to_str() != Some(":memory:") && !path.exists() {
            Settled::default()
        } else {
            match config.open_store() {
                Ok(store) => settle(&store),
                Err(error) => {
                    tracing::debug!(error = %error, "the store did not open to settle hub work");
                    Settled {
                        unread: true,
                        ..Settled::default()
                    }
                }
            }
        };
        let mut waiting = SETTLE_QUEUE.waiting();
        let asked_again = waiting.get(path).copied().unwrap_or(false);
        if left.is_done() && !asked_again {
            waiting.remove(path);
            return;
        }
        if asked_again {
            wait = first_wait;
            continue;
        }
        if !warned {
            warned = true;
            tracing::warn!(
                reindex_pending = left.reindex_pending,
                scrub_pending = left.scrub_pending,
                "hub index or scrub work could not be finished; it stays recorded and is \
                 tried again until it is done"
            );
        }
        #[cfg(test)]
        SETTLE_WAITS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(path.to_path_buf())
            .or_default()
            .push(wait);
        let (waiting, _) = SETTLE_QUEUE
            .asked
            .wait_timeout_while(waiting, wait, |waiting| {
                !waiting.get(path).copied().unwrap_or(false)
            })
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        drop(waiting);
        // Also when a call ended the wait early: the flag it set is
        // cleared at the top of the loop before the run, so the run that
        // follows does not see it and the waits go on growing. Only a
        // call that comes during a run starts them from the first again.
        wait = wait.saturating_mul(2).min(longest_wait);
    }
}

/// [`settle`] without the scrub: the index work alone, for an operator
/// command between its batches. It does not wait for an HNSW lock another
/// process holds; what it leaves recorded the command's last settle does
/// ([`settle_before_reporting`]).
pub fn settle_indexes_only(store: &SqliteStore) -> Settled {
    let gate = index_gate(store);
    let _gate = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    settle_gated(store, REINDEX_PASS, false, IndexWait::NotForTheHnswLock)
}

/// [`settle_indexes_only`] for a caller that must not wait: the end of a
/// request ([`receive_answering_first`]), which holds its device's push
/// slot until it has answered. When another thread of this process holds
/// the index gate (a scrub that rewrites segments can hold it for
/// seconds), nothing is done here and the records stay. Another process
/// can hold what the gate does not cover (a removal command at work on
/// the index, a rebuild): Tantivy's writer is then waited for only as
/// long as the database is at the end of a request
/// ([`SCRUB_CHECKPOINT_WAIT`]), and the HNSW lock not at all, and the
/// records of what could not be written stay. The caller has
/// [`settle_later`] do the work.
fn settle_indexes_unless_held(store: &SqliteStore) -> Settled {
    let gate = index_gate(store);
    let held = match gate.try_lock() {
        Ok(held) => held,
        Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return pending(store.conn()),
    };
    let left = settle_gated(
        store,
        REINDEX_PASS,
        false,
        IndexWait::AtMost(SCRUB_CHECKPOINT_WAIT),
    );
    drop(held);
    left
}

/// The index half of [`settle`]: goes through every recorded refresh,
/// `pass` at a time in key order. Each pass brings Tantivy up to date for
/// its records that still need it and HNSW for those whose vector may be
/// gone, and then, in one short transaction, removes the records both are
/// done for and marks those only HNSW is left for ([`TANTIVY_DONE`]).
/// While another connection holds the database that transaction is given
/// up after a short wait and the records stay as they were; the next call
/// does the (harmless) work again.
///
/// Stops at the first pass Tantivy could not be written for: every later
/// one would wait for the same writer. When it was a rebuild in another
/// process that kept Tantivy from being written, HNSW is not asked for in
/// that pass either: that process usually holds the HNSW lock next, and
/// the call comes again. After any other Tantivy failure (a writer that
/// stayed locked, a write that failed) HNSW is brought up to date in the
/// same pass; the records stay until both are done.
///
/// Returns whether Tantivy now holds every recorded memory as the
/// database does: every record was read and every pass wrote it.
fn settle_indexes(store: &SqliteStore, pass: usize, wait: IndexWait) -> bool {
    let conn = store.conn();
    let pass = pass.max(1);
    let mut after = KEY_REINDEX_PREFIX.to_string();
    loop {
        let page = match reindex_page(conn, &after, pass) {
            Ok(page) => page,
            Err(error) => {
                tracing::debug!(error = %error, "pending index refreshes could not be read");
                return false;
            }
        };
        let Some(last) = page.last() else {
            return true;
        };
        after.clone_from(&last.key);
        let for_tantivy: Vec<&str> = page
            .iter()
            .filter(|record| !record.tantivy_done())
            .map(Reindex::memory_id)
            .collect();
        let tantivy = store.refresh_derived_tantivy(&for_tantivy, wait);
        let for_hnsw: Vec<&str> = page
            .iter()
            .filter(|record| vector_may_be_gone(&record.value))
            .map(Reindex::memory_id)
            .collect();
        let rebuild_running = !tantivy
            && matches!(
                crate::search::warmup::tantivy_rebuild_state(store.db_path()),
                crate::search::warmup::TantivyRebuildState::Running
            );
        let hnsw = !rebuild_running && store.refresh_derived_hnsw(&for_hnsw, wait);
        let recorded = with_a_short_wait(conn, || {
            in_transaction(conn, || {
                for record in &page {
                    let tantivy_done = tantivy || record.tantivy_done();
                    let hnsw_done = hnsw || !vector_may_be_gone(&record.value);
                    if tantivy_done && hnsw_done {
                        clear_pending(conn, &record.key, &record.value)?;
                    } else if tantivy_done && !record.tantivy_done() {
                        conn.execute(
                            "UPDATE hub_state SET value = ?3 WHERE key = ?1 AND value = ?2",
                            rusqlite::params![
                                record.key,
                                record.value,
                                format!("{}{TANTIVY_DONE}", record.value)
                            ],
                        )?;
                    }
                }
                Ok(())
            })
        });
        if let Err(error) = recorded {
            tracing::debug!(error = %error, "finished index refreshes stay recorded");
        }
        if !tantivy {
            return false;
        }
        if page.len() < pass {
            return true;
        }
    }
}

/// The scrub half of [`settle`], for the record that held `token` when it
/// was read (`None` for a value that is not text). The record is removed
/// when the scrub was done and it still holds that value.
fn settle_scrub(store: &SqliteStore, token: Option<&str>) {
    let conn = store.conn();
    #[cfg(test)]
    {
        let hook = BEFORE_SCRUB
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(store.db_path());
        if let Some(hook) = hook {
            hook();
        }
    }
    if !scrub_after_forget(store) {
        return;
    }
    let cleared = with_a_short_wait(conn, || match token {
        Some(token) => clear_pending(conn, KEY_SCRUB_PENDING, token),
        // A value that is not text: no removal wrote it, and one that
        // was recorded since has replaced it with text.
        None => conn
            .execute(
                "DELETE FROM hub_state WHERE key = ?1 AND typeof(value) != 'text'",
                rusqlite::params![KEY_SCRUB_PENDING],
            )
            .map(|_| ())
            .map_err(Into::into),
    });
    if let Err(error) = cleared {
        tracing::debug!(error = %error, "a finished scrub stays recorded");
        return;
    }
    // Removing the record wrote one page of `hub_state` to the log, which
    // was empty: emptied again, so that it ends empty. That page holds no
    // memory text, so a failure here leaves nothing to scrub.
    if scrub_is_on() {
        let _: rusqlite::Result<i64> = with_a_short_wait(conn, || {
            conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| row.get(0))
        });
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

// Per database file: called once, by the next scrub of a [`settle`],
// before it does anything, for the test that holds a scrub back.
#[cfg(test)]
pub(crate) static BEFORE_SCRUB: std::sync::Mutex<
    BTreeMap<std::path::PathBuf, Box<dyn FnOnce() + Send>>,
> = std::sync::Mutex::new(BTreeMap::new());

// Per database file: called once, by the next [`settle`], between its
// index work and its scrub, for the tests that commit a change at that
// moment.
#[cfg(test)]
pub(crate) static AFTER_INDEX_SETTLE: std::sync::Mutex<
    BTreeMap<std::path::PathBuf, Box<dyn FnOnce() + Send>>,
> = std::sync::Mutex::new(BTreeMap::new());

#[cfg(test)]
fn after_index_settle(store: &SqliteStore) {
    let hook = AFTER_INDEX_SETTLE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .remove(store.db_path());
    if let Some(hook) = hook {
        hook();
    }
}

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

/// Applies a request for `device_id`, brings the side indexes up to date
/// and runs the scrub when one is due ([`settle`]), and returns the
/// response. The whole of the receive path below HTTP.
///
/// The scrub measures of a forget are due when a forget of the request was
/// applied to an upload that held text or had been withdrawn, and not for
/// one that was stale or rejected, of an id the hub has no record of, or
/// of an upload that was forgotten already; and when an earlier request or
/// command left them recorded as still to do.
///
/// A request that stopped because the device is no longer active
/// ([`Stopped::DeviceNotActive`]) fails with [`DEVICE_NOT_ACTIVE`] (kind
/// `Unauthorized`), after the indexes were refreshed for the items applied
/// before that; those stay applied.
pub fn receive(
    store: &SqliteStore,
    config: &ReinConfig,
    device_id: &str,
    request: &PushRequest,
) -> ReinResult<PushResponse> {
    let received = receive_with(store, config, device_id, request, true)?;
    if received.device_not_active {
        return Err(device_not_active());
    }
    Ok(received.response)
}

/// What [`receive_answering_first`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Received {
    pub response: PushResponse,
    /// The request stopped at an item that found the database held by
    /// another connection ([`Stopped::Busy`]): a write right after it
    /// would wait for the same lock.
    pub busy: bool,
    /// The request stopped at an item that found its device revoked or
    /// without a row ([`Stopped::DeviceNotActive`]): the caller answers as
    /// it does a request without a device. The items before it stay
    /// applied.
    pub device_not_active: bool,
    /// What is recorded as still to do when the answer leaves. When it is
    /// anything, the caller has [`settle`] run once the answer is on its
    /// way ([`settle_later`]).
    pub left: Settled,
}

/// [`receive`] for a caller that answers before the scrub runs, and that
/// must not wait long before it answers. The side indexes are brought up
/// to date here unless another thread of the process holds the index gate
/// ([`settle_indexes_unless_held`]); the scrub, which rewrites index
/// segments and can take seconds, is left recorded
/// ([`KEY_SCRUB_PENDING`]). The answer says what is left
/// ([`Received::left`]), also for a request that stopped at a busy
/// database or a revoked device, and the caller starts [`settle_later`]
/// for it. If that never runs, the next request, operator command or
/// server start does the work.
pub fn receive_answering_first(
    store: &SqliteStore,
    config: &ReinConfig,
    device_id: &str,
    request: &PushRequest,
) -> ReinResult<Received> {
    receive_with(store, config, device_id, request, false)
}

fn receive_with(
    store: &SqliteStore,
    config: &ReinConfig,
    device_id: &str,
    request: &PushRequest,
    scrub_now: bool,
) -> ReinResult<Received> {
    let outcome = apply_request(store, config, device_id, request)?;
    let busy = outcome.stopped == Some(Stopped::Busy);
    // After a request that stopped because the database is held by
    // someone else the scrub is not tried: its checkpoint would wait for
    // the same connection. The index work is, and its records stay if
    // they cannot be removed.
    let left = if !scrub_now {
        settle_indexes_unless_held(store)
    } else if busy {
        settle_indexes_only(store)
    } else {
        settle(store)
    };
    Ok(Received {
        response: outcome.response,
        busy,
        device_not_active: outcome.stopped == Some(Stopped::DeviceNotActive),
        left,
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
/// Never fails the answer: the forget is applied and committed. Returns
/// whether both were done. A checkpoint another connection keeps from
/// finishing (it waits a quarter of a second for it) and a rewrite that
/// could not get the index writer leave `false`, and [`settle`] keeps the
/// scrub recorded: the background settle tries it again
/// ([`settle_later`]), and so does every later `settle`. Neither is
/// logged above DEBUG here, since it happens at every try.
///
/// Not removed by this, and not by a forget at all: the vector's bytes in
/// the HNSW file (the entry is gone; the file keeps the bytes until the
/// index is rebuilt), `embed_cache` rows keyed by a hash of the text, what
/// another device uploaded with the same text, and whatever the file
/// system or a backup keeps of blocks that were overwritten or truncated.
pub fn scrub_after_forget(store: &SqliteStore) -> bool {
    #[cfg(test)]
    SCRUBS.with(|count| count.set(count.get() + 1));
    if !scrub_is_on() {
        return true;
    }
    let conn = store.conn();
    // A short wait: this runs before the answer, and what is blocked now
    // stays recorded for a later call.
    let checkpoint: rusqlite::Result<i64> = with_a_short_wait(conn, || {
        conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| row.get(0))
    });
    let emptied = match checkpoint {
        Ok(0) => true,
        // At DEBUG: this is tried again and again while a reader is there.
        // Who tries says once that work is left: the background settle
        // with one WARN line, an operator command in what it prints.
        Ok(_) => {
            tracing::debug!(
                "the write-ahead log could not be emptied after a forget: another connection \
                 is using it; the scrub stays recorded"
            );
            false
        }
        Err(error) => {
            tracing::debug!(
                error = %error,
                "checkpoint after a forget failed; the scrub stays recorded"
            );
            false
        }
    };
    let purged = store.purge_tantivy_deletes();
    emptied && purged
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
/// is not [`HUB_PROTOCOL_VERSION`] ([`UNSUPPORTED_PROTOCOL`]), it holds
/// more than [`MAX_REQUEST_ITEMS`] items ([`TOO_MANY_ITEMS`]), or the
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
    if request.items.len() > MAX_REQUEST_ITEMS {
        return Err(ReinError::Config(TOO_MANY_ITEMS.into()).with_kind(OpsErrorKind::BadRequest));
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
/// Never fails. The records of what was still to do stay ([`settle`]
/// removes them); returns whether both indexes agree with the database
/// for these memories now.
pub fn refresh_indexes(store: &SqliteStore, changed: &BTreeMap<String, bool>) -> bool {
    let all: Vec<&str> = changed.keys().map(String::as_str).collect();
    let unvectored: Vec<&str> = changed
        .iter()
        .filter(|(_, vector_may_be_gone)| **vector_may_be_gone)
        .map(|(id, _)| id.as_str())
        .collect();
    let tantivy = store.refresh_derived_tantivy(&all, IndexWait::Patient);
    let hnsw = store.refresh_derived_hnsw(&unvectored, IndexWait::Patient);
    tantivy && hnsw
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
                    if forgot_text {
                        note_scrub(conn)?;
                    }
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
/// the group). Returns the memory that changed, if one did, and records in
/// the same transaction that its side indexes are still to be brought up
/// to date ([`note_reindex`]).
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
        let changed = ChangedMemory {
            memory_id,
            vector_dropped: true,
        };
        note_reindex(conn, &changed)?;
        return Ok(Some(changed));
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
    let changed = ChangedMemory {
        memory_id,
        vector_dropped: matches!(written, DerivedWrite::Replaced { vector_kept: false }),
    };
    note_reindex(conn, &changed)?;
    Ok(Some(changed))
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
