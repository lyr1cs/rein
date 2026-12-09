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

/// The next value of the `rev` counter: 1 on first use, then 2, 3, …
/// The counter never resets and does not depend on the outbox.
///
/// One statement, so it is atomic on its own in autocommit mode and simply
/// part of the caller's transaction or savepoint otherwise. It does not
/// assume the row exists. A stored value that is not a plain decimal number
/// is left as it is and reported as an error: restarting from 1 would let
/// the hub discard everything this device sends afterwards.
pub fn next_rev(conn: &Connection) -> ReinResult<u64> {
    let next: Option<String> = conn
        .query_row(
            "INSERT INTO hub_state (key, value) VALUES (?1, '1')
             ON CONFLICT(key) DO UPDATE
                SET value = CAST(CAST(hub_state.value AS INTEGER) + 1 AS TEXT)
              WHERE hub_state.value <> ''
                AND hub_state.value NOT GLOB '*[^0-9]*'
                AND length(hub_state.value) <= 18
             RETURNING value",
            rusqlite::params![KEY_REV],
            |row| row.get(0),
        )
        .optional()?;
    next.and_then(|value| value.parse::<u64>().ok())
        .ok_or_else(|| ReinError::Config("hub rev counter is not a number".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(next_rev(conn).unwrap(), 1);
        assert_eq!(next_rev(conn).unwrap(), 2);
        assert_eq!(next_rev(conn).unwrap(), 3);

        conn.execute(
            "INSERT INTO hub_outbox (memory_id, seq, enqueued_at) VALUES ('m', 1, 't')",
            [],
        )
        .unwrap();
        conn.execute("DELETE FROM hub_outbox", []).unwrap();
        conn.execute("DELETE FROM hub_sent", []).unwrap();
        assert_eq!(next_rev(conn).unwrap(), 4);
        assert_eq!(get(conn, KEY_REV).unwrap().as_deref(), Some("4"));
    }

    #[test]
    fn next_rev_joins_the_callers_transaction() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        assert_eq!(next_rev(conn).unwrap(), 1);

        conn.execute_batch("BEGIN IMMEDIATE").unwrap();
        assert_eq!(next_rev(conn).unwrap(), 2);
        assert!(!conn.is_autocommit(), "the caller's transaction stays open");
        conn.execute_batch("ROLLBACK").unwrap();
        assert_eq!(next_rev(conn).unwrap(), 2, "the rolled-back step is gone");

        conn.execute_batch("SAVEPOINT s").unwrap();
        assert_eq!(next_rev(conn).unwrap(), 3);
        conn.execute_batch("RELEASE s").unwrap();
        assert_eq!(next_rev(conn).unwrap(), 4);
    }

    #[test]
    fn next_rev_refuses_a_counter_it_cannot_read() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        for bad in ["", "abc", "-3", "1.5", "99999999999999999999"] {
            set(conn, KEY_REV, bad).unwrap();
            assert!(next_rev(conn).is_err(), "value {bad:?}");
            assert_eq!(
                get(conn, KEY_REV).unwrap().as_deref(),
                Some(bad),
                "a counter that cannot be read is left as it is"
            );
        }
        set(conn, KEY_REV, "41").unwrap();
        assert_eq!(next_rev(conn).unwrap(), 42);
    }
}
