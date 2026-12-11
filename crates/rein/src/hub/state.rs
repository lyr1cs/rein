//! `hub_state`: the key/value table holding the hub switch, the hub URL and
//! its options, and the `rev` counter.
//!
//! Keys: `enabled` (`'1'` | `'0'`), `ever_enabled`, `hub_url`, `allow_http`,
//! `push_after_gc`, `db_path`, `rev`, `last_push_at`, `last_push_result`,
//! `last_reconcile_at`, `healed_at`, and `role` (written only by
//! `rein hub server enable`, see `crate::hub::server`).
//!
//! Every function that reads or writes the table takes the caller's
//! connection and joins whatever transaction or savepoint the caller holds.
//! Two things here open a transaction of their own, or a savepoint when
//! the caller holds a transaction (both through
//! `outbox::in_transaction`):
//!
//! - a draw (`next_rev_noting_repair`, and the test-only `next_rev` and
//!   `next_rev_at`; all three are `draw_rev_at`), and only when it has to
//!   repair the counter: the repair and what follows from it are one
//!   transaction;
//! - [`with_full_sync`], always: it exists to run its body as one synced
//!   write transaction.
//!
//! [`get`], [`read`], [`set`], [`remove`], [`is_enabled`], [`raise_rev`] and
//! [`raise_rev_at`] open none.
//!
//! A value that is not text reads as missing ([`get`]), with two
//! exceptions: the `rev` counter has its own test for what can be read
//! ([`draw_rev_at`]), and `ever_enabled` is read by [`ever_enabled`], for
//! which a row with any value but the text `0` means enabled (missing is
//! the unsafe side there), and which also takes a switch that is on for
//! enabled.

use crate::store::SqliteStore;
use crate::types::error::{ReinError, ReinResult};
use rusqlite::{Connection, OptionalExtension};

pub const KEY_ENABLED: &str = "enabled";
pub const KEY_REV: &str = "rev";
pub const KEY_HUB_URL: &str = "hub_url";
pub const KEY_ALLOW_HTTP: &str = "allow_http";
pub const KEY_DB_PATH: &str = "db_path";
pub const KEY_PUSH_AFTER_GC: &str = "push_after_gc";
/// `'1'` once `rein hub enable` has run on this database; never cleared.
/// Whether the hub was ever used is asked through [`ever_enabled`] only
/// ([`ever_enabled_is_damaged`] reads the row for `rein doctor`'s report of
/// a damaged value and decides nothing).
pub const KEY_EVER_ENABLED: &str = "ever_enabled";
pub const KEY_LAST_PUSH_AT: &str = "last_push_at";
pub const KEY_LAST_PUSH_RESULT: &str = "last_push_result";
/// The size a request is held to after one got no answer in time:
/// `<bytes>:<items>`, written and read by `crate::hub::push::RequestLimit`.
/// No row means the full size.
pub const KEY_REQUEST_LIMIT: &str = "request_limit";
/// When a request that held a single item last got no answer in time
/// (RFC 3339). Removed by a push that ran through the whole queue.
pub const KEY_SLOW_ITEM_AT: &str = "slow_item_at";
/// Which entry last got no answer in time in a request of its own, and
/// how many pushes leave it out before it is tried again
/// (`push::SlowItem`).
pub const KEY_SLOW_ITEM: &str = "slow_item";
/// When the outbox was last reconciled (RFC 3339):
/// [`crate::hub::outbox::reconcile`] writes it in the transaction of the
/// marking, for `rein hub enable` and for the push that finds it due
/// ([`reconcile_due`]).
pub const KEY_LAST_RECONCILE_AT: &str = "last_reconcile_at";
/// When an open of the database last recreated a hub table that was
/// missing (RFC 3339), written by `heal_hub_tables` in `store/schema.rs` in
/// the transaction that recreated it. While the row exists, what this
/// device knew about the hub may be gone: `rein doctor` says so
/// (`crate::hub::admin::HUB_TABLES_RECREATED`), and `rein hub enable`
/// removes the row.
pub const KEY_HEALED_AT: &str = "healed_at";
/// `'server'` on a database that acts as a hub: written by `rein hub server
/// enable`, removed by `rein hub server disable`. Whether a database is a
/// hub is asked through `crate::hub::server::is_hub` only, for which a row
/// with any value counts.
pub const KEY_ROLE: &str = "role";

/// How long a reconciliation stands before a push runs the next one: 24
/// hours. A constant, not configuration.
pub const RECONCILE_INTERVAL_SECS: i64 = 24 * 60 * 60;

/// Whether a push at `now` has to reconcile the outbox first, given what is
/// stored under [`KEY_LAST_RECONCILE_AT`]: nothing is stored, or the stored
/// time is more than [`RECONCILE_INTERVAL_SECS`] back. A value that is not
/// an RFC 3339 time says nothing and counts as missing (one that is not
/// text at all already reads as missing, [`get`]), and so does a time
/// ahead of `now` (the clock was set back since): the reconciliation that
/// follows stores a time that can be compared again.
pub fn reconcile_due(stored: Option<&str>, now: chrono::DateTime<chrono::Utc>) -> bool {
    let Some(at) = stored.and_then(|at| chrono::DateTime::parse_from_rfc3339(at).ok()) else {
        return true;
    };
    let age = now.signed_duration_since(at).num_milliseconds();
    !(0..=RECONCILE_INTERVAL_SECS * 1000).contains(&age)
}

/// The value stored under `key`. `None` when there is no such row, and
/// also when what is stored is not text (a BLOB, text that is not UTF-8):
/// such a value says nothing and counts as missing, so that no key can make
/// every later read fail. Whoever writes the key next stores text again.
/// ([`read`] tells the two apart; the `rev` counter is not read through
/// here, see [`draw_rev_at`].)
pub fn get(conn: &Connection, key: &str) -> ReinResult<Option<String>> {
    Ok(read(conn, key)?.flatten())
}

/// [`get`] with the difference kept: `None` when there is no row for
/// `key`, `Some(None)` when there is one whose value is not text. The value
/// is taken as SQLite hands it out (`Row::get_ref`), which no stored value
/// can make fail.
pub(crate) fn read(conn: &Connection, key: &str) -> ReinResult<Option<Option<String>>> {
    Ok(conn
        .query_row(
            "SELECT value FROM hub_state WHERE key = ?1",
            rusqlite::params![key],
            |row| {
                Ok(match row.get_ref(0)? {
                    rusqlite::types::ValueRef::Text(bytes) => {
                        std::str::from_utf8(bytes).ok().map(str::to_string)
                    }
                    _ => None,
                })
            },
        )
        .optional()?)
}

/// Store `value` under `key`, replacing any earlier value.
pub fn set(conn: &Connection, key: &str, value: &str) -> ReinResult<()> {
    conn.execute(
        "INSERT INTO hub_state (key, value) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        rusqlite::params![key, value],
    )?;
    Ok(())
}

/// Remove the row for `key`, if there is one.
pub fn remove(conn: &Connection, key: &str) -> ReinResult<()> {
    conn.execute(
        "DELETE FROM hub_state WHERE key = ?1",
        rusqlite::params![key],
    )?;
    Ok(())
}

/// Whether hub sync is or ever was in use on this database, as every
/// reader decides it. Two rows say so, and either is enough:
///
/// - [`KEY_EVER_ENABLED`]: no row means never; a row means enabled,
///   whatever it holds (a BLOB, text that is not UTF-8, any other text),
///   except the text `0`. `rein hub enable` writes `1` and nothing writes
///   `0`, so in practice a row means enabled.
/// - [`KEY_ENABLED`] holding the text `1`: the switch is on, so the hub is
///   in use even when the row above was lost.
///
/// A damaged or lost `ever_enabled` must read as enabled: the notes are
/// gated on this (`crate::hub::outbox`), and a forget whose flag is not
/// written reaches the hub as a plain `withdraw`. One statement, on the
/// table's primary key. An error (a database without the `hub_state` table
/// included) is returned; each caller says what it makes of one.
pub(crate) fn ever_enabled(conn: &Connection) -> rusqlite::Result<bool> {
    let mut stmt = conn.prepare("SELECT key, value FROM hub_state WHERE key IN (?1, ?2)")?;
    let mut rows = stmt.query(rusqlite::params![KEY_EVER_ENABLED, KEY_ENABLED])?;
    let mut used = false;
    while let Some(row) = rows.next()? {
        let is_switch = matches!(
            row.get_ref(0)?,
            rusqlite::types::ValueRef::Text(key) if key == KEY_ENABLED.as_bytes()
        );
        let value = row.get_ref(1)?;
        used |= if is_switch {
            matches!(value, rusqlite::types::ValueRef::Text(b"1"))
        } else {
            !matches!(value, rusqlite::types::ValueRef::Text(b"0"))
        };
    }
    Ok(used)
}

/// Whether [`KEY_EVER_ENABLED`] has a row whose value is not the text `1`
/// that `rein hub enable` writes: a damaged value, which `rein doctor`
/// reports ([`ever_enabled`] says how it is read).
pub(crate) fn ever_enabled_is_damaged(conn: &Connection) -> rusqlite::Result<bool> {
    let stored: Option<bool> = conn
        .query_row(
            "SELECT value FROM hub_state WHERE key = ?1",
            rusqlite::params![KEY_EVER_ENABLED],
            |row| {
                Ok(!matches!(
                    row.get_ref(0)?,
                    rusqlite::types::ValueRef::Text(b"1")
                ))
            },
        )
        .optional()?;
    Ok(stored.unwrap_or(false))
}

/// Whether hub sync is switched on. False on any error, including a
/// database that has no `hub_state` table.
pub fn is_enabled(conn: &Connection) -> bool {
    matches!(get(conn, KEY_ENABLED), Ok(Some(value)) if value == "1")
}

/// Whether the store is an in-memory database: it has no path to record
/// and takes no lock file.
pub fn is_in_memory(store: &SqliteStore) -> bool {
    store.db_path().to_str() == Some(":memory:")
}

/// The canonical path of the store's database file, as `db_path` records
/// it. `None` when the path cannot be resolved or is not valid UTF-8.
pub fn canonical_db_path(store: &SqliteStore) -> Option<String> {
    std::fs::canonicalize(store.db_path())
        .ok()?
        .to_str()
        .map(str::to_string)
}

/// Whether this database is the one hub sync was enabled for: its canonical
/// path equals the recorded `db_path`. An in-memory database always is; a
/// database with no recorded path, or whose path cannot be resolved, is not.
pub fn is_enabled_database(store: &SqliteStore) -> ReinResult<bool> {
    if is_in_memory(store) {
        return Ok(true);
    }
    let recorded = get(store.conn(), KEY_DB_PATH)?;
    let actual = std::fs::canonicalize(store.db_path()).ok();
    Ok(match (recorded, actual) {
        (Some(recorded), Some(actual)) => std::path::Path::new(&recorded) == actual,
        _ => false,
    })
}

/// The largest value the `rev` counter is ever stored with: 18 digits, the
/// most the guards below read, and well inside a signed 64-bit integer.
pub const REV_CEILING: u64 = 999_999_999_999_999_999;

/// How far above the larger of the stored counter and the clock a `rev`
/// reported by a hub is believed: 2^40, about 35 years of milliseconds.
pub const RAISE_HEADROOM: u64 = 1 << 40;

/// Neither [`raise_rev`] nor the clock takes the counter above this. The
/// distance to [`REV_CEILING`] is left for the draws themselves, one each.
pub const RAISE_LIMIT: u64 = REV_CEILING - RAISE_HEADROOM;

/// The SQL test for a stored counter that can be read: as text it is a plain
/// decimal number of at most 18 digits. Every statement that reads the
/// counter uses this one test, on `CAST(value AS TEXT)`, so that no value
/// (a BLOB, a text with a NUL byte in it) is readable for one statement
/// and unreadable for another.
macro_rules! readable_rev {
    ($value:literal) => {
        concat!(
            "(CAST(",
            $value,
            " AS TEXT) <> '' AND CAST(",
            $value,
            " AS TEXT) NOT GLOB '*[^0-9]*' AND length(CAST(",
            $value,
            " AS TEXT)) <= 18)"
        )
    };
}

/// Milliseconds since the Unix epoch; 0 when the clock is before it.
pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// `value` as a statement parameter, at most `limit`.
fn bounded(value: u64, limit: u64) -> i64 {
    i64::try_from(value.min(limit)).unwrap_or(i64::MAX)
}

/// The next value of the `rev` counter, by the system clock, without the
/// word on a repair. Only tests draw this way.
#[cfg(test)]
pub fn next_rev(conn: &Connection) -> ReinResult<u64> {
    next_rev_at(conn, now_ms())
}

/// The next value of the `rev` counter, by the system clock, and whether
/// this draw had to repair the counter: see [`draw_rev_at`]. What every
/// draw of a push calls. The push needs to know of a repair: after one it
/// must not put back a real hash it had replaced by `?` earlier
/// ([`crate::hub::outbox::restore_marks`]).
pub(crate) fn next_rev_noting_repair(conn: &Connection) -> ReinResult<(u64, bool)> {
    draw_rev_at(conn, now_ms())
}

/// [`draw_rev_at`] without the word on a repair. Only tests draw this way.
#[cfg(test)]
pub fn next_rev_at(conn: &Connection, now_ms: u64) -> ReinResult<u64> {
    draw_rev_at(conn, now_ms).map(|(rev, _)| rev)
}

/// The next value of the `rev` counter: the larger of the stored value plus
/// one and `now_ms`. The stored value plus one keeps it strictly increasing
/// whatever the clock does. The clock keeps a database restored from a
/// backup above every value the original went on to use after the backup
/// was taken, but only while the original's counter tracked the clock: not
/// when it drew more than one `rev` per millisecond since, and not after a
/// `stale` answer ([`raise_rev`]) or a clock that stepped back left it
/// ahead of the clock. The counter never resets and does not depend on the
/// outbox.
///
/// Each statement is atomic on its own in autocommit mode and simply part
/// of the caller's transaction or savepoint otherwise. It does not assume
/// the row exists.
///
/// A stored value that is not, as text, a plain decimal number of at most
/// 18 digits (empty, not decimal, too long; `readable_rev!`) repairs
/// itself: the draw treats it as 0, so the result is `now_ms`, and stores
/// that. Nothing else could repair it, and every draw of every push would
/// fail until then. One WARN line, without the value, says that it
/// happened (`hub rev counter could not be read and was set from the
/// clock`); it is logged once the repair's transaction or savepoint has
/// ended without an error.
///
/// The repaired counter can be below values this device has already used,
/// and so below what the hub has applied: for an id itself, and for an id
/// an upsert asks the hub to remove. The device cannot tell for which ids.
/// So the repair, in the same transaction (a savepoint when the caller
/// holds one), records for every id the hub holds that the hub's copy is
/// no longer known and marks the id dirty
/// ([`crate::hub::outbox::mark_held_as_maybe`]): each is examined again
/// like any pending entry. It sends an upsert when its memory is live, a
/// `forget` when its memory is gone and its entry is flagged forgotten,
/// and a `withdraw` when it is not live and no live row lists it; while a
/// live row lists it, it sends nothing of its own and waits for that row's
/// upsert, which names it. Wherever the hub is ahead it answers an item
/// `stale` with its own `rev`, which [`raise_rev`] takes the counter to
/// (an upsert the hub stores although it is behind for an id the upsert
/// names is answered with `not_removed`). Those answers are the only
/// thing that tells the device how far ahead the hub is; without the
/// items nothing would ask. The marks get a fresh `seq`, so a push that is
/// walking the outbox leaves those ids to the next push: an item it had
/// queued for one of them is dropped at its last look. An id that a queued
/// item had already switched to `?` is not among them and keeps its `seq`;
/// its item still goes out, and if it is dropped for another reason the
/// push does not put the id's real hash back
/// ([`crate::hub::outbox::restore_marks`]). Only a repair does this. If
/// the marking fails, the repair stands, the marking is rolled back, and a
/// WARN line of its own (`hub rev counter was repaired, but what the hub
/// holds could not be marked for another upload`; no value, no error
/// text) says so: the draw itself never fails for it.
///
/// The order of the two lines: the one about the marking is logged first,
/// at the moment the marking fails, inside the repair's transaction; the
/// one about the repair follows when that transaction or savepoint has
/// ended. So the first can appear without the second, when ending the
/// repair's own transaction fails (the draw then fails and nothing was
/// repaired). And when the draw runs inside a caller's transaction,
/// either line can have been logged for a repair that the caller's
/// transaction then rolls back; the next draw finds the counter unreadable
/// again, repairs it again and logs again. In a push that is the draw for
/// an upsert, the draw for a withdraw of a memory whose row still exists,
/// and the last look's draw. The draw for a `forget`, and for a withdraw
/// of a memory whose row is gone, runs in no transaction: its repair is a
/// transaction of its own and stays once it is committed.
///
/// The value never gets a nineteenth digit, so a draw cannot fail for the
/// length of what an earlier draw or raise stored: the clock counts up to
/// [`RAISE_LIMIT`] at most, and the result stops at [`REV_CEILING`]. A
/// counter at that ceiling (2^40 draws above anything a hub or the clock
/// can put it at) returns the ceiling again; the hub answers a repeated
/// `rev` with `stale`, so that end is visible, not silent.
///
/// The second value says whether this draw repaired the counter. Inside a
/// caller's transaction that is rolled back later the repair is undone
/// with it, and the value still says true.
fn draw_rev_at(conn: &Connection, now_ms: u64) -> ReinResult<(u64, bool)> {
    let now = bounded(now_ms.max(1), RAISE_LIMIT);
    // Twice at most: between the two statements another connection can
    // repair the counter, and then the first one succeeds.
    for _ in 0..2 {
        let next: Option<String> = conn
            .query_row(
                concat!(
                    "INSERT INTO hub_state (key, value) VALUES (?1, CAST(?2 AS TEXT))
                     ON CONFLICT(key) DO UPDATE
                        SET value = CAST(MIN(MAX(CAST(hub_state.value AS INTEGER) + 1, ?2), ?3) AS TEXT)
                      WHERE ",
                    readable_rev!("hub_state.value"),
                    " RETURNING value"
                ),
                rusqlite::params![KEY_REV, now, bounded(REV_CEILING, REV_CEILING)],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(rev) = next.and_then(|value| value.parse::<u64>().ok()) {
            return Ok((rev, false));
        }
        // The row exists and cannot be read: as if it held 0. The repair
        // and what follows from it are one transaction (a savepoint in the
        // caller's), so a repaired counter is never seen without it.
        let repaired = crate::hub::outbox::in_transaction(conn, || {
            let repaired: Option<String> = conn
                .query_row(
                    concat!(
                        "UPDATE hub_state SET value = CAST(?2 AS TEXT)
                          WHERE key = ?1 AND NOT ",
                        readable_rev!("value"),
                        " RETURNING value"
                    ),
                    rusqlite::params![KEY_REV, now],
                    |row| row.get(0),
                )
                .optional()?;
            let repaired = repaired.and_then(|value| value.parse::<u64>().ok());
            if repaired.is_some() {
                // In a savepoint of its own: a failure in there takes back
                // what it wrote and nothing else, and must not fail the
                // draw. The error is not logged: its text can quote what
                // is stored.
                let marked = crate::hub::outbox::in_transaction(conn, || {
                    Ok(crate::hub::outbox::mark_held_as_maybe(conn)?)
                });
                if marked.is_err() {
                    tracing::warn!(
                        "hub rev counter was repaired, but what the hub holds could not be \
                         marked for another upload"
                    );
                }
            }
            Ok(repaired)
        })?;
        if let Some(rev) = repaired {
            tracing::warn!("hub rev counter could not be read and was set from the clock");
            return Ok((rev, true));
        }
    }
    Err(ReinError::Config("hub rev counter is not a number".into()))
}

/// Raises the `rev` counter towards `at_least` (the `rev` a hub said it
/// already has), by the system clock: see [`raise_rev_at`].
pub fn raise_rev(conn: &Connection, at_least: u64) -> ReinResult<()> {
    raise_rev_at(conn, at_least, now_ms())
}

/// Raises the `rev` counter to at least `at_least`, so the next draw is
/// above it. Never lowers it.
///
/// What a hub reports is believed only as far as this device could have
/// got itself: up to [`RAISE_HEADROOM`] above the larger of the stored
/// counter and `now_ms`, and never above [`RAISE_LIMIT`]. A larger value
/// raises the counter to that bound and no further, so one answer cannot
/// use the counter up; a hub whose `rev` for an id really is further ahead
/// is reached by the following pushes, one bounded step each. A counter
/// that cannot be read is left alone; the next draw repairs it
/// ([`draw_rev_at`]).
pub fn raise_rev_at(conn: &Connection, at_least: u64, now_ms: u64) -> ReinResult<()> {
    conn.execute(
        concat!(
            "INSERT INTO hub_state (key, value) VALUES (?1, CAST(MIN(?2, ?3 + ?4, ?5) AS TEXT))
             ON CONFLICT(key) DO UPDATE
                SET value = CAST(MAX(CAST(hub_state.value AS INTEGER),
                                     MIN(?2,
                                         MAX(CAST(hub_state.value AS INTEGER), ?3) + ?4,
                                         ?5)) AS TEXT)
              WHERE ",
            readable_rev!("hub_state.value")
        ),
        rusqlite::params![
            KEY_REV,
            bounded(at_least, REV_CEILING),
            bounded(now_ms, RAISE_LIMIT),
            bounded(RAISE_HEADROOM, RAISE_HEADROOM),
            bounded(RAISE_LIMIT, RAISE_LIMIT),
        ],
    )?;
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// How many synced transactions this thread has committed.
    pub(crate) static SYNCED_COMMITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// When a test sets it: one entry per synced transaction this thread
    /// committed, holding what `PRAGMA synchronous` read on the connection
    /// once the earlier value was put back. Shared, so that another thread
    /// (a stub answering the request that follows) can see how many syncs
    /// were complete when it was called.
    pub(crate) static SYNC_LOG: std::cell::RefCell<Option<std::sync::Arc<std::sync::Mutex<Vec<i64>>>>> =
        const { std::cell::RefCell::new(None) };
    /// When a test sets it: putting `PRAGMA synchronous` back fails on this
    /// thread, as it would on a connection that cannot run the pragma.
    /// Nothing in SQLite makes it fail once the transaction is closed, so
    /// this is the only way to see what happens then.
    pub(crate) static FAIL_RESTORE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Puts `PRAGMA synchronous` back to what it was: when asked to, or when
/// dropped while still armed (the body panicked).
struct RestoreSynchronous<'a> {
    conn: &'a Connection,
    before: i64,
    armed: bool,
}

impl RestoreSynchronous<'_> {
    fn restore(&mut self) -> rusqlite::Result<()> {
        self.armed = false;
        #[cfg(test)]
        if FAIL_RESTORE.with(std::cell::Cell::get) {
            return Err(rusqlite::Error::InvalidQuery);
        }
        self.conn
            .execute_batch(&format!("PRAGMA synchronous={}", self.before))
    }
}

impl Drop for RestoreSynchronous<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.restore();
        }
    }
}

/// Runs `body` as one write transaction whose commit is synced, so that it
/// and everything this database committed before it is on disk when this
/// returns.
///
/// The store runs in WAL mode with `synchronous=NORMAL`
/// (`store::pool::apply_rein_pragmas`): a commit is appended to the WAL and
/// not synced, so a power failure can lose commits that already returned.
/// Under `synchronous=FULL` a commit syncs the WAL, and the WAL holds every
/// earlier commit that has not been checkpointed. So the pragma is set to
/// FULL before `BEGIN`, `body` runs in a `BEGIN IMMEDIATE` transaction, and
/// the pragma is put back to what it was, whether `body` succeeded, failed
/// or panicked (the transaction is rolled back first in the last two
/// cases, because the pragma cannot be changed inside one).
/// `body` must write something: a transaction that changes nothing appends
/// nothing and syncs nothing.
///
/// When `body` succeeded and its commit is done, that is what is returned,
/// also if the pragma could then not be put back: the write happened and
/// was synced, and reporting a failure would make the caller treat a
/// committed transaction as one that did not happen. The connection then
/// stays at `synchronous=FULL` (every later commit on it is synced, which
/// is slower and loses nothing), and one WARN line says so. When `body`
/// failed and the pragma cannot be put back either, the same holds for the
/// connection, a WARN line of its own is logged, and `body`'s error is
/// returned.
///
/// How far "on disk" goes is the operating system's business: SQLite calls
/// `fsync`, which on macOS does not make the drive empty its own cache
/// (that takes `PRAGMA fullfsync`, which the store does not set).
///
/// Inside a caller's transaction the pragma cannot be changed: `body` then
/// runs in a savepoint and nothing is synced. An in-memory database has
/// nothing to sync.
pub(crate) fn with_full_sync<T>(
    conn: &Connection,
    body: impl FnOnce() -> ReinResult<T>,
) -> ReinResult<T> {
    if !conn.is_autocommit() {
        return crate::hub::outbox::in_transaction(conn, body);
    }
    let before: i64 = conn.query_row("PRAGMA synchronous", [], |row| row.get(0))?;
    conn.execute_batch("PRAGMA synchronous=FULL")?;
    // Declared before the transaction: on a panic the transaction's own
    // guard rolls back first, and only then can the pragma be set.
    let mut synchronous = RestoreSynchronous {
        conn,
        before,
        armed: true,
    };
    // On failure the transaction is rolled back in there, so the pragma
    // can be set again below in either case.
    let result = crate::hub::outbox::in_transaction(conn, body);
    let restored = synchronous.restore();
    let value = match result {
        Ok(value) => value,
        Err(error) => {
            // Said before the body's error is returned: the caller hears
            // only of that one.
            if restored.is_err() {
                tracing::warn!(
                    "hub push could not put the synchronous setting back after a failed write"
                );
            }
            return Err(error);
        }
    };
    if restored.is_err() {
        tracing::warn!("hub push could not put the synchronous setting back after a commit");
    }
    #[cfg(test)]
    {
        SYNCED_COMMITS.with(|count| count.set(count.get() + 1));
        SYNC_LOG.with(|log| {
            if let Some(log) = log.borrow().as_ref() {
                let now = conn
                    .query_row("PRAGMA synchronous", [], |row| row.get(0))
                    .unwrap_or(-1);
                log.lock().unwrap().push(now);
            }
        });
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synchronous(conn: &Connection) -> i64 {
        conn.query_row("PRAGMA synchronous", [], |row| row.get(0))
            .unwrap()
    }

    fn data_version(conn: &Connection) -> i64 {
        conn.query_row("PRAGMA data_version", [], |row| row.get(0))
            .unwrap()
    }

    /// What can be tested of the sync before a request: the write runs
    /// with `synchronous=FULL`, it is committed, and the connection is
    /// left as it was whether the write succeeds or fails. That the bytes
    /// are on the disk afterwards cannot be tested here.
    #[test]
    fn a_synced_write_runs_under_full_and_leaves_the_connection_as_it_was() {
        const NORMAL: i64 = 1;
        const FULL: i64 = 2;
        const EXTRA: i64 = 3;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memories.db");
        let store = SqliteStore::new(&path, "test-model", 3072).unwrap();
        let conn = store.conn();
        let other = crate::store::pool::open_conn(&path).unwrap();
        assert_eq!(synchronous(conn), NORMAL, "what the store sets");

        let seen_before = data_version(&other);
        let synced_before = SYNCED_COMMITS.with(std::cell::Cell::get);
        let inside = with_full_sync(conn, || {
            next_rev(conn)?;
            Ok((synchronous(conn), conn.is_autocommit()))
        })
        .unwrap();
        assert_eq!(inside, (FULL, false), "one write transaction under FULL");
        assert_eq!(synchronous(conn), NORMAL, "restored");
        assert!(conn.is_autocommit());
        assert_ne!(data_version(&other), seen_before, "it was committed");
        assert_eq!(SYNCED_COMMITS.with(std::cell::Cell::get), synced_before + 1);

        // A write that fails: rolled back, and the pragma is restored.
        let rev_before = get(conn, KEY_REV).unwrap();
        let failed = with_full_sync(conn, || -> ReinResult<()> {
            next_rev(conn)?;
            assert_eq!(synchronous(conn), FULL);
            Err(ReinError::Config("refused".into()))
        });
        assert!(failed.is_err());
        assert_eq!(synchronous(conn), NORMAL, "restored after a failure");
        assert!(conn.is_autocommit());
        assert_eq!(get(conn, KEY_REV).unwrap(), rev_before, "rolled back");
        assert_eq!(SYNCED_COMMITS.with(std::cell::Cell::get), synced_before + 1);

        // Whatever the connection was set to is what it gets back.
        conn.execute_batch("PRAGMA synchronous=EXTRA").unwrap();
        with_full_sync(conn, || next_rev(conn)).unwrap();
        assert_eq!(synchronous(conn), EXTRA);
        conn.execute_batch("PRAGMA synchronous=NORMAL").unwrap();

        // Inside a caller's transaction the pragma cannot be changed: the
        // write joins that transaction and nothing is synced.
        conn.execute_batch("BEGIN IMMEDIATE").unwrap();
        let joined = with_full_sync(conn, || {
            next_rev(conn)?;
            Ok(synchronous(conn))
        })
        .unwrap();
        assert_eq!(joined, NORMAL);
        assert!(!conn.is_autocommit(), "the caller's transaction stays open");
        conn.execute_batch("ROLLBACK").unwrap();
        assert_eq!(synchronous(conn), NORMAL);
        assert_eq!(SYNCED_COMMITS.with(std::cell::Cell::get), synced_before + 2);
    }

    /// A body that panics must leave neither its transaction nor
    /// `synchronous=FULL` behind on the connection.
    #[test]
    fn a_synced_write_that_panics_leaves_the_connection_as_it_was() {
        const NORMAL: i64 = 1;
        const FULL: i64 = 2;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memories.db");
        let store = SqliteStore::new(&path, "test-model", 3072).unwrap();
        let conn = store.conn();
        assert_eq!(synchronous(conn), NORMAL, "what the store sets");
        let rev_before = get(conn, KEY_REV).unwrap();
        let synced_before = SYNCED_COMMITS.with(std::cell::Cell::get);

        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_full_sync(conn, || -> ReinResult<()> {
                next_rev(conn)?;
                assert_eq!(synchronous(conn), FULL);
                panic!("the body gives up");
            })
        }));
        assert!(unwound.is_err(), "the panic passes through");
        assert!(conn.is_autocommit(), "the transaction was rolled back");
        assert_eq!(synchronous(conn), NORMAL, "restored");
        assert_eq!(get(conn, KEY_REV).unwrap(), rev_before, "rolled back");
        assert_eq!(SYNCED_COMMITS.with(std::cell::Cell::get), synced_before);

        // The connection works as before.
        with_full_sync(conn, || next_rev(conn)).unwrap();
        assert_eq!(synchronous(conn), NORMAL);
        assert_eq!(SYNCED_COMMITS.with(std::cell::Cell::get), synced_before + 1);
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

    /// The pragma that cannot be put back is reported in both cases: after
    /// a commit (the body's value is returned) and after a body that failed
    /// (the body's error is returned, and the warning is logged before it).
    #[test]
    fn a_pragma_that_cannot_be_put_back_is_logged_whether_the_body_succeeded_or_failed() {
        const WARNING: &str = "hub push could not put the synchronous setting back";
        const FULL: i64 = 2;
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                FAIL_RESTORE.with(|fail| fail.set(false));
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memories.db");
        let store = SqliteStore::new(&path, "test-model", 3072).unwrap();
        let conn = store.conn();
        let _reset = Reset;

        FAIL_RESTORE.with(|fail| fail.set(true));
        let (succeeded, log) = logged(|| with_full_sync(conn, || next_rev(conn)));
        assert!(
            succeeded.is_ok(),
            "the commit happened: its value is returned"
        );
        assert_eq!(log.matches(WARNING).count(), 1, "captured: {log}");
        assert!(log.contains("WARN"), "captured: {log}");
        assert_eq!(synchronous(conn), FULL, "the connection stays at FULL");

        let rev_before = get(conn, KEY_REV).unwrap();
        let (failed, log) = logged(|| {
            with_full_sync(conn, || -> ReinResult<()> {
                next_rev(conn)?;
                Err(ReinError::Config("the body refused".into()))
            })
        });
        let error = failed.expect_err("the body's error is what is returned");
        assert!(error.to_string().contains("the body refused"), "{error}");
        assert_eq!(log.matches(WARNING).count(), 1, "captured: {log}");
        assert!(conn.is_autocommit(), "rolled back");
        assert_eq!(get(conn, KEY_REV).unwrap(), rev_before);

        // Without the failure nothing is logged.
        FAIL_RESTORE.with(|fail| fail.set(false));
        let (_, log) = logged(|| with_full_sync(conn, || next_rev(conn)));
        assert!(!log.contains(WARNING), "captured: {log}");
    }

    /// The two warnings name different situations: which one was logged
    /// says whether the write was committed.
    #[test]
    fn the_two_pragma_warnings_say_whether_the_write_was_committed() {
        const AFTER_COMMIT: &str = "setting back after a commit";
        const AFTER_FAILURE: &str = "setting back after a failed write";
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                FAIL_RESTORE.with(|fail| fail.set(false));
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let store = SqliteStore::new(&dir.path().join("memories.db"), "test-model", 3072).unwrap();
        let conn = store.conn();
        let _reset = Reset;
        FAIL_RESTORE.with(|fail| fail.set(true));

        let (succeeded, log) = logged(|| with_full_sync(conn, || next_rev(conn)));
        assert!(succeeded.is_ok());
        assert_eq!(log.matches(AFTER_COMMIT).count(), 1, "captured: {log}");
        assert!(!log.contains(AFTER_FAILURE), "captured: {log}");

        let (failed, log) = logged(|| {
            with_full_sync(conn, || -> ReinResult<()> {
                next_rev(conn)?;
                Err(ReinError::Config("the body refused".into()))
            })
        });
        assert!(failed.is_err());
        assert_eq!(log.matches(AFTER_FAILURE).count(), 1, "captured: {log}");
        assert!(!log.contains(AFTER_COMMIT), "captured: {log}");
    }

    fn held_hashes(conn: &Connection) -> Vec<(String, String)> {
        conn.prepare("SELECT memory_id, content_hash FROM hub_sent ORDER BY memory_id")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    fn pending_ids(conn: &Connection) -> Vec<String> {
        conn.prepare("SELECT memory_id FROM hub_outbox ORDER BY memory_id")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    fn seed_sent(conn: &Connection) {
        conn.execute_batch(
            "DELETE FROM hub_sent; DELETE FROM hub_outbox;
             INSERT INTO hub_sent (memory_id, content_hash, sent_at) VALUES
                ('held-a', 'aaaa', 't'), ('held-b', 'bbbb', 't'), ('held-c', 'cccc', 't'),
                ('maybe', '?', 't'), ('tombstone', '', 't');
             INSERT INTO hub_outbox (memory_id, seq, forgotten, supersedes, enqueued_at)
                VALUES ('held-b', 4, 1, '[\"x\"]', 't');",
        )
        .unwrap();
    }

    /// After a repair the device no longer knows whether its `rev`s are
    /// above what the hub applied. Everything the hub holds is therefore
    /// marked maybe held and pending, so that it is sent again and the
    /// hub's `stale` answers bring the counter back above its past.
    #[test]
    fn a_repaired_counter_marks_everything_held_as_maybe_held_and_pending() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        seed_sent(conn);
        set(conn, KEY_REV, "abc").unwrap();
        assert_eq!(next_rev_at(conn, 7_000).unwrap(), 7_000);
        let q = |hash: &str| hash.to_string();
        assert_eq!(
            held_hashes(conn),
            [
                (q("held-a"), q("?")),
                (q("held-b"), q("?")),
                (q("held-c"), q("?")),
                (q("maybe"), q("?")),
                (q("tombstone"), q("")),
            ]
        );
        assert_eq!(pending_ids(conn), ["held-a", "held-b", "held-c"]);
        // An entry that was there keeps what it said and gets a fresh seq.
        let (seq, forgotten, supersedes): (i64, i64, String) = conn
            .query_row(
                "SELECT seq, forgotten, supersedes FROM hub_outbox WHERE memory_id = 'held-b'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert!(seq > 4, "{seq}");
        assert_eq!((forgotten, supersedes.as_str()), (1, "[\"x\"]"));

        // Only a repair does this: a draw from a readable counter leaves
        // `hub_sent` and the outbox alone.
        seed_sent(conn);
        assert_eq!(next_rev_at(conn, 0).unwrap(), 7_001);
        assert_eq!(held_hashes(conn)[0], (q("held-a"), q("aaaa")));
        assert_eq!(pending_ids(conn), ["held-b"]);

        // Inside a caller's transaction all of it is part of that one.
        set(conn, KEY_REV, "abc").unwrap();
        conn.execute_batch("BEGIN IMMEDIATE").unwrap();
        assert_eq!(next_rev_at(conn, 9_000).unwrap(), 9_000);
        assert_eq!(held_hashes(conn)[0], (q("held-a"), q("?")));
        assert!(!conn.is_autocommit(), "the caller's transaction stays open");
        conn.execute_batch("ROLLBACK").unwrap();
        assert_eq!(get(conn, KEY_REV).unwrap().as_deref(), Some("abc"));
        assert_eq!(held_hashes(conn)[0], (q("held-a"), q("aaaa")));
        assert_eq!(pending_ids(conn), ["held-b"]);
    }

    /// The marking after a repair must not be able to fail the draw: when
    /// it fails, the repair stands, nothing of the marking stays, and one
    /// warning without any value says so.
    #[test]
    fn a_repair_whose_marking_fails_still_repairs_the_counter() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        seed_sent(conn);
        // The marking writes to the outbox; without the table it fails.
        conn.execute_batch("ALTER TABLE hub_outbox RENAME TO hub_outbox_gone")
            .unwrap();
        set(conn, KEY_REV, "abc").unwrap();
        let (drawn, log) = logged(|| next_rev_at(conn, 9_000));
        assert_eq!(drawn.unwrap(), 9_000, "the draw succeeds");
        assert_eq!(get(conn, KEY_REV).unwrap().as_deref(), Some("9000"));
        assert!(conn.is_autocommit(), "nothing is left open");
        assert_eq!(
            held_hashes(conn)[0],
            ("held-a".to_string(), "aaaa".to_string()),
            "the half-done marking was rolled back"
        );
        assert!(
            log.contains("hub rev counter could not be read and was set from the clock"),
            "captured: {log}"
        );
        assert_eq!(
            log.matches("could not be marked for another upload")
                .count(),
            1,
            "captured: {log}"
        );
        for value in ["abc", "held-a", "aaaa", "hub_outbox"] {
            assert!(!log.contains(value), "{value:?} in a log line: {log}");
        }
        assert_eq!(next_rev_at(conn, 0).unwrap(), 9_001, "and goes on");
    }

    /// The test for "unreadable" and the repair must agree on every value,
    /// or a draw finds the counter unreadable and the repair finds nothing
    /// to repair. A BLOB with a NUL byte is where they could differ: as a
    /// BLOB it is 22 bytes long, as text it ends at the NUL.
    #[test]
    fn a_counter_that_is_a_blob_with_a_nul_byte_does_not_fail_the_draw() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        let mut blob = vec![b'1', 0];
        blob.extend_from_slice(b"12345678901234567890");
        for value in [blob, vec![0, b'7'], vec![b'x', 0, b'1'], Vec::new()] {
            conn.execute(
                "INSERT INTO hub_state (key, value) VALUES (?1, ?2)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                rusqlite::params![KEY_REV, value],
            )
            .unwrap();
            let stored_as: String = conn
                .query_row(
                    "SELECT typeof(value) FROM hub_state WHERE key = ?1",
                    rusqlite::params![KEY_REV],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(stored_as, "blob");
            let drawn = next_rev_at(conn, 5_000);
            assert!(drawn.is_ok(), "value {value:?}: {:?}", drawn.err());
            let stored = get(conn, KEY_REV).expect("readable as text afterwards");
            assert_eq!(stored, Some(drawn.unwrap().to_string()), "value {value:?}");
            // `raise_rev` reads it the same way from then on.
            raise_rev_at(conn, 6_000, 5_000).unwrap();
            assert_eq!(next_rev_at(conn, 0).unwrap(), 6_001, "value {value:?}");
            raise_rev_at(conn, 1, 1).unwrap();
        }
    }

    #[test]
    fn get_and_set_round_trip_and_overwrite() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        assert_eq!(get(conn, "hub_url").unwrap(), None);
        set(conn, "hub_url", "https://hub.example").unwrap();
        assert_eq!(
            get(conn, "hub_url").unwrap().as_deref(),
            Some("https://hub.example")
        );
        set(conn, "hub_url", "https://other.example").unwrap();
        assert_eq!(
            get(conn, "hub_url").unwrap().as_deref(),
            Some("https://other.example")
        );
        let rows: i64 = conn
            .query_row("SELECT COUNT(*) FROM hub_state", [], |r| r.get(0))
            .unwrap();
        assert_eq!(rows, 1);
    }

    #[test]
    fn is_enabled_is_false_without_the_table_without_the_row_and_when_off() {
        // A database that never ran the migration.
        let bare = Connection::open_in_memory().unwrap();
        assert!(!is_enabled(&bare));

        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        assert!(!is_enabled(conn), "no row");
        set(conn, KEY_ENABLED, "0").unwrap();
        assert!(!is_enabled(conn), "switched off");
        set(conn, KEY_ENABLED, "1").unwrap();
        assert!(is_enabled(conn), "switched on");
        set(conn, KEY_ENABLED, "yes").unwrap();
        assert!(!is_enabled(conn), "only '1' means on");
    }

    #[test]
    fn next_rev_counts_from_one_and_survives_an_emptied_outbox() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        assert_eq!(get(conn, KEY_REV).unwrap(), None, "no row to start with");
        assert_eq!(next_rev_at(conn, 0).unwrap(), 1);
        assert_eq!(next_rev_at(conn, 0).unwrap(), 2);
        assert_eq!(next_rev_at(conn, 0).unwrap(), 3);

        conn.execute(
            "INSERT INTO hub_outbox (memory_id, seq, enqueued_at) VALUES ('m', 1, 't')",
            [],
        )
        .unwrap();
        conn.execute("DELETE FROM hub_outbox", []).unwrap();
        conn.execute("DELETE FROM hub_sent", []).unwrap();
        assert_eq!(next_rev_at(conn, 0).unwrap(), 4);
        assert_eq!(get(conn, KEY_REV).unwrap().as_deref(), Some("4"));
    }

    /// Two connections to one database file draw at the same time, one
    /// with a statement of its own per draw, one inside a transaction per
    /// draw as a push does: no value is handed out twice, and each
    /// connection sees its own values rise.
    #[test]
    fn two_connections_drawing_at_once_never_get_the_same_rev() {
        const DRAWS: usize = 300;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memories.db");
        drop(SqliteStore::new(&path, "test-model", 3072).unwrap());
        let start = std::sync::Arc::new(std::sync::Barrier::new(2));
        let workers: Vec<_> = [false, true]
            .into_iter()
            .map(|in_transaction| {
                let path = path.clone();
                let start = std::sync::Arc::clone(&start);
                std::thread::spawn(move || {
                    let conn = crate::store::pool::open_conn(&path).unwrap();
                    start.wait();
                    (0..DRAWS)
                        .map(|_| {
                            if in_transaction {
                                crate::hub::outbox::in_transaction(&conn, || next_rev(&conn))
                            } else {
                                next_rev(&conn)
                            }
                            .unwrap()
                        })
                        .collect::<Vec<u64>>()
                })
            })
            .collect();
        let drawn: Vec<Vec<u64>> = workers.into_iter().map(|w| w.join().unwrap()).collect();
        for own in &drawn {
            assert_eq!(own.len(), DRAWS);
            assert!(own.windows(2).all(|pair| pair[0] < pair[1]), "rising");
        }
        let all: std::collections::BTreeSet<u64> = drawn.iter().flatten().copied().collect();
        assert_eq!(all.len(), 2 * DRAWS, "every value was drawn once");
    }

    #[test]
    fn next_rev_joins_the_callers_transaction() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        assert_eq!(next_rev_at(conn, 0).unwrap(), 1);

        conn.execute_batch("BEGIN IMMEDIATE").unwrap();
        assert_eq!(next_rev_at(conn, 0).unwrap(), 2);
        assert!(!conn.is_autocommit(), "the caller's transaction stays open");
        conn.execute_batch("ROLLBACK").unwrap();
        assert_eq!(
            next_rev_at(conn, 0).unwrap(),
            2,
            "the rolled-back step is gone"
        );

        conn.execute_batch("SAVEPOINT s").unwrap();
        assert_eq!(next_rev_at(conn, 0).unwrap(), 3);
        conn.execute_batch("RELEASE s").unwrap();
        assert_eq!(next_rev_at(conn, 0).unwrap(), 4);
    }

    /// A counter that cannot be read would make every draw fail on every
    /// push, with nothing to repair it. A draw treats it as 0 and stores
    /// the value it hands out.
    #[test]
    fn next_rev_repairs_a_counter_it_cannot_read() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        let thirty_digits = "9".repeat(30);
        for bad in [
            "",
            "abc",
            "-3",
            "1.5",
            "99999999999999999999",
            thirty_digits.as_str(),
        ] {
            set(conn, KEY_REV, bad).unwrap();
            let before = now_ms();
            let drawn = next_rev(conn).expect("a draw repairs the counter");
            assert!(drawn >= before, "value {bad:?}: {drawn} is below the clock");
            assert!(drawn <= REV_CEILING, "value {bad:?}");
            let stored = get(conn, KEY_REV).unwrap().unwrap();
            assert!(
                !stored.is_empty() && stored.bytes().all(|b| b.is_ascii_digit()),
                "value {bad:?}: stored {stored:?} is not decimal"
            );
            assert_eq!(stored, drawn.to_string(), "value {bad:?}");
            assert!(next_rev(conn).unwrap() > drawn, "and goes on from there");
        }

        // By a given clock: as if the counter had been 0.
        for bad in ["", "abc", thirty_digits.as_str()] {
            set(conn, KEY_REV, bad).unwrap();
            assert_eq!(next_rev_at(conn, 7_000).unwrap(), 7_000, "value {bad:?}");
            assert_eq!(get(conn, KEY_REV).unwrap().as_deref(), Some("7000"));
            set(conn, KEY_REV, bad).unwrap();
            assert_eq!(next_rev_at(conn, 0).unwrap(), 1, "value {bad:?}");
        }

        // Inside a caller's transaction the repair is part of it.
        set(conn, KEY_REV, "abc").unwrap();
        conn.execute_batch("BEGIN IMMEDIATE").unwrap();
        assert_eq!(next_rev_at(conn, 9_000).unwrap(), 9_000);
        conn.execute_batch("ROLLBACK").unwrap();
        assert_eq!(get(conn, KEY_REV).unwrap().as_deref(), Some("abc"));

        // A readable counter is never taken for a broken one.
        set(conn, KEY_REV, "41").unwrap();
        assert_eq!(next_rev_at(conn, 0).unwrap(), 42);
        set(conn, KEY_REV, &REV_CEILING.to_string()).unwrap();
        assert_eq!(
            next_rev_at(conn, 0).unwrap(),
            REV_CEILING,
            "the ceiling stays"
        );
    }

    #[test]
    fn next_rev_follows_the_clock_and_never_goes_back() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        assert_eq!(next_rev_at(conn, 1_000).unwrap(), 1_000, "first use");
        assert_eq!(next_rev_at(conn, 1_000).unwrap(), 1_001, "same millisecond");
        assert_eq!(next_rev_at(conn, 500).unwrap(), 1_002, "clock went back");
        assert_eq!(next_rev_at(conn, 5_000).unwrap(), 5_000, "clock went on");
        assert_eq!(next_rev_at(conn, 5_000).unwrap(), 5_001);

        // The real clock: at or above the time before the draw.
        let before = now_ms();
        assert!(before > 1_600_000_000_000, "milliseconds, not seconds");
        assert!(next_rev(conn).unwrap() >= before);
    }

    #[test]
    fn a_restored_counter_draws_above_what_the_original_went_on_to_use() {
        let original = SqliteStore::in_memory().unwrap();
        let backup_time = 1_000_000;
        let at_backup = next_rev_at(original.conn(), backup_time).unwrap();
        // The backup holds the counter as it was.
        let restored = SqliteStore::in_memory().unwrap();
        set(restored.conn(), KEY_REV, &at_backup.to_string()).unwrap();
        // The original goes on, faster than the clock for a while.
        let mut used = at_backup;
        for n in 0..50 {
            used = next_rev_at(original.conn(), backup_time + n / 10).unwrap();
        }
        assert_eq!(used, at_backup + 50);
        // Restored a minute later.
        let next = next_rev_at(restored.conn(), backup_time + 60_000).unwrap();
        assert!(next > used, "{next} must be above {used}");
        // Without the clock it would have been `at_backup + 1`.
        assert!(at_backup < used);
    }

    #[test]
    fn raise_rev_only_raises_and_leaves_an_unreadable_counter_alone() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        raise_rev(conn, 10_000).unwrap();
        assert_eq!(get(conn, KEY_REV).unwrap().as_deref(), Some("10000"));
        assert_eq!(next_rev_at(conn, 0).unwrap(), 10_001);
        raise_rev(conn, 7).unwrap();
        assert_eq!(get(conn, KEY_REV).unwrap().as_deref(), Some("10001"));
        // A counter that cannot be read is left alone.
        set(conn, KEY_REV, "abc").unwrap();
        raise_rev(conn, 5).unwrap();
        assert_eq!(get(conn, KEY_REV).unwrap().as_deref(), Some("abc"));
    }

    fn stored_rev(conn: &Connection) -> u64 {
        get(conn, KEY_REV).unwrap().unwrap().parse().unwrap()
    }

    #[test]
    fn a_hostile_stale_rev_raises_the_counter_by_a_bounded_step_only() {
        const NOW: u64 = 1_800_000_000_000;
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        // No counter yet: bounded by the clock.
        raise_rev_at(conn, u64::MAX, NOW).unwrap();
        assert_eq!(stored_rev(conn), NOW + RAISE_HEADROOM);
        // A counter behind the clock: still bounded by the clock.
        set(conn, KEY_REV, "5").unwrap();
        raise_rev_at(conn, u64::MAX, NOW).unwrap();
        assert_eq!(stored_rev(conn), NOW + RAISE_HEADROOM);
        // A counter ahead of the clock: bounded by itself.
        raise_rev_at(conn, u64::MAX, NOW).unwrap();
        assert_eq!(stored_rev(conn), NOW + 2 * RAISE_HEADROOM);
        assert_eq!(
            next_rev_at(conn, NOW).unwrap(),
            NOW + 2 * RAISE_HEADROOM + 1
        );

        // However often it is repeated, the counter stays one the parser
        // reads, and a draw never fails for its length.
        set(conn, KEY_REV, &(RAISE_LIMIT - 5).to_string()).unwrap();
        for _ in 0..3 {
            raise_rev_at(conn, u64::MAX, NOW).unwrap();
            assert_eq!(stored_rev(conn), RAISE_LIMIT);
        }
        assert_eq!(next_rev_at(conn, NOW).unwrap(), RAISE_LIMIT + 1);
        assert_eq!(next_rev_at(conn, u64::MAX).unwrap(), RAISE_LIMIT + 2);
        raise_rev_at(conn, u64::MAX, u64::MAX).unwrap();
        assert_eq!(stored_rev(conn), RAISE_LIMIT + 2, "never lowered");

        // The very end of the counter: no error, and no nineteenth digit.
        set(conn, KEY_REV, &(REV_CEILING - 1).to_string()).unwrap();
        assert_eq!(next_rev_at(conn, NOW).unwrap(), REV_CEILING);
        assert_eq!(next_rev_at(conn, NOW).unwrap(), REV_CEILING);
        raise_rev_at(conn, u64::MAX, NOW).unwrap();
        assert_eq!(get(conn, KEY_REV).unwrap().unwrap().len(), 18);
        assert!(next_rev(conn).is_ok());
    }

    #[test]
    fn an_honest_hub_slightly_ahead_raises_the_counter_to_its_rev() {
        const NOW: u64 = 1_800_000_000_000;
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        assert_eq!(next_rev_at(conn, NOW).unwrap(), NOW);
        // Another copy of this database drew ahead of this one's clock.
        raise_rev_at(conn, NOW + 90_000, NOW + 1).unwrap();
        assert_eq!(stored_rev(conn), NOW + 90_000);
        assert_eq!(next_rev_at(conn, NOW + 2).unwrap(), NOW + 90_001);
        // Exactly at the bound, and one past it.
        raise_rev_at(conn, NOW + 90_001 + RAISE_HEADROOM, NOW).unwrap();
        assert_eq!(stored_rev(conn), NOW + 90_001 + RAISE_HEADROOM);
        let at = stored_rev(conn);
        raise_rev_at(conn, at + RAISE_HEADROOM + 1, NOW).unwrap();
        assert_eq!(stored_rev(conn), at + RAISE_HEADROOM);
    }

    #[test]
    fn a_counter_above_ten_to_the_seventeen_still_follows_the_hub() {
        const HIGH: u64 = 500_000_000_000_000_000;
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        set(conn, KEY_REV, &HIGH.to_string()).unwrap();
        raise_rev_at(conn, HIGH + 10, 1_800_000_000_000).unwrap();
        assert_eq!(stored_rev(conn), HIGH + 10);
        assert_eq!(next_rev_at(conn, 1_800_000_000_000).unwrap(), HIGH + 11);
    }

    /// A push reconciles when no time is stored, when the stored time is
    /// more than the interval back, when it cannot be read, and when it is
    /// ahead of the clock (the clock was set back: the stored time says
    /// nothing then).
    #[test]
    fn a_reconciliation_is_due_after_a_day_or_without_a_readable_time() {
        let now = chrono::DateTime::parse_from_rfc3339("2026-12-10T12:00:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        let ago = |secs: i64| (now - chrono::Duration::seconds(secs)).to_rfc3339();
        assert_eq!(RECONCILE_INTERVAL_SECS, 86_400);
        assert!(reconcile_due(None, now), "never reconciled");
        assert!(!reconcile_due(Some(&ago(0)), now));
        assert!(!reconcile_due(Some(&ago(3_600)), now));
        assert!(!reconcile_due(Some(&ago(RECONCILE_INTERVAL_SECS)), now));
        assert!(reconcile_due(Some(&ago(RECONCILE_INTERVAL_SECS + 1)), now));
        assert!(reconcile_due(Some(&ago(30 * 86_400)), now));
        // Another offset is the same instant.
        assert!(!reconcile_due(Some("2026-12-10T13:30:00+02:00"), now));
        assert!(reconcile_due(Some("2026-12-09T13:30:00+02:00"), now));
        for unreadable in ["", "yesterday", "1765368000", "2026-12-10"] {
            assert!(reconcile_due(Some(unreadable), now), "{unreadable:?}");
        }
        assert!(reconcile_due(Some(&ago(-1)), now), "ahead of the clock");
    }

    /// A stored value that is not text (a BLOB, text that is not UTF-8)
    /// reads as missing: no key can make every later read fail. `read`
    /// still tells the two apart.
    #[test]
    fn a_value_that_is_not_text_reads_as_missing() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        assert_eq!(read(conn, KEY_HUB_URL).unwrap(), None);
        for damaged in ["x'ff00'", "x'68747470'", "CAST(x'ff' AS TEXT)"] {
            for key in [
                KEY_HUB_URL,
                KEY_ALLOW_HTTP,
                KEY_DB_PATH,
                KEY_PUSH_AFTER_GC,
                KEY_LAST_PUSH_AT,
                KEY_LAST_PUSH_RESULT,
                KEY_LAST_RECONCILE_AT,
                KEY_ENABLED,
                KEY_EVER_ENABLED,
            ] {
                conn.execute(
                    &format!(
                        "INSERT INTO hub_state (key, value) VALUES (?1, {damaged})
                         ON CONFLICT(key) DO UPDATE SET value = excluded.value"
                    ),
                    rusqlite::params![key],
                )
                .unwrap();
                assert_eq!(get(conn, key).unwrap(), None, "{key} {damaged}");
                assert_eq!(read(conn, key).unwrap(), Some(None), "{key} {damaged}");
                set(conn, key, "1").unwrap();
                assert_eq!(get(conn, key).unwrap().as_deref(), Some("1"));
                assert_eq!(read(conn, key).unwrap(), Some(Some("1".to_string())));
            }
        }
    }
}
