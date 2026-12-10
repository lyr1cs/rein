//! `hub_state`: the key/value table holding the hub switch, the hub URL and
//! its options, and the `rev` counter.
//!
//! Keys: `enabled` (`'1'` | `'0'`), `ever_enabled`, `hub_url`, `allow_http`,
//! `push_after_gc`, `db_path`, `rev`, `last_push_at`, `last_push_result`.
//!
//! Every function that reads or writes the table takes the caller's
//! connection and opens no transaction, so it joins whatever transaction or
//! savepoint the caller holds.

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
pub const KEY_EVER_ENABLED: &str = "ever_enabled";
pub const KEY_LAST_PUSH_AT: &str = "last_push_at";
pub const KEY_LAST_PUSH_RESULT: &str = "last_push_result";

/// The value stored under `key`, or `None` when there is no such row.
pub fn get(conn: &Connection, key: &str) -> ReinResult<Option<String>> {
    Ok(conn
        .query_row(
            "SELECT value FROM hub_state WHERE key = ?1",
            rusqlite::params![key],
            |row| row.get(0),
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

/// The next value of the `rev` counter, by the system clock: see
/// [`next_rev_at`].
pub fn next_rev(conn: &Connection) -> ReinResult<u64> {
    next_rev_at(conn, now_ms())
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
/// A stored value that is not a plain decimal number of at most 18 digits
/// (empty, not decimal, too long) repairs itself: the draw treats it as 0,
/// so the result is `now_ms`, and stores that. Nothing else could repair
/// it, and every draw of every push would fail until then. The repaired
/// counter can be below what the hub has already applied; the hub's `stale`
/// answer raises it then, as for a restored backup. One WARN line, without
/// the value, says that it happened.
///
/// The value never gets a nineteenth digit, so a draw cannot fail for the
/// length of what an earlier draw or raise stored: the clock counts up to
/// [`RAISE_LIMIT`] at most, and the result stops at [`REV_CEILING`]. A
/// counter at that ceiling (2^40 draws above anything a hub or the clock
/// can put it at) returns the ceiling again; the hub answers a repeated
/// `rev` with `stale`, so that end is visible, not silent.
pub fn next_rev_at(conn: &Connection, now_ms: u64) -> ReinResult<u64> {
    let now = bounded(now_ms.max(1), RAISE_LIMIT);
    // Twice at most: between the two statements another connection can
    // repair the counter, and then the first one succeeds.
    for _ in 0..2 {
        let next: Option<String> = conn
            .query_row(
                "INSERT INTO hub_state (key, value) VALUES (?1, CAST(?2 AS TEXT))
                 ON CONFLICT(key) DO UPDATE
                    SET value = CAST(MIN(MAX(CAST(hub_state.value AS INTEGER) + 1, ?2), ?3) AS TEXT)
                  WHERE hub_state.value <> ''
                    AND hub_state.value NOT GLOB '*[^0-9]*'
                    AND length(hub_state.value) <= 18
                 RETURNING value",
                rusqlite::params![KEY_REV, now, bounded(REV_CEILING, REV_CEILING)],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(rev) = next.and_then(|value| value.parse::<u64>().ok()) {
            return Ok(rev);
        }
        // The row exists and cannot be read: as if it held 0.
        let repaired: Option<String> = conn
            .query_row(
                "UPDATE hub_state SET value = CAST(?2 AS TEXT)
                  WHERE key = ?1
                    AND NOT (CAST(value AS TEXT) <> ''
                             AND CAST(value AS TEXT) NOT GLOB '*[^0-9]*'
                             AND length(CAST(value AS TEXT)) <= 18)
                 RETURNING value",
                rusqlite::params![KEY_REV, now],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(rev) = repaired.and_then(|value| value.parse::<u64>().ok()) {
            tracing::warn!("hub rev counter could not be read and was set from the clock");
            return Ok(rev);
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
/// ([`next_rev_at`]).
pub fn raise_rev_at(conn: &Connection, at_least: u64, now_ms: u64) -> ReinResult<()> {
    conn.execute(
        "INSERT INTO hub_state (key, value) VALUES (?1, CAST(MIN(?2, ?3 + ?4, ?5) AS TEXT))
         ON CONFLICT(key) DO UPDATE
            SET value = CAST(MAX(CAST(hub_state.value AS INTEGER),
                                 MIN(?2,
                                     MAX(CAST(hub_state.value AS INTEGER), ?3) + ?4,
                                     ?5)) AS TEXT)
          WHERE hub_state.value <> ''
            AND hub_state.value NOT GLOB '*[^0-9]*'
            AND length(hub_state.value) <= 18",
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
/// is slower and loses nothing), and one WARN line says so.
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
    let value = result?;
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
}
