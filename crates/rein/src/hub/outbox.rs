//! The hub outbox: facts recorded from code, and what to send for each
//! pending entry.
//!
//! The triggers of schema version 6 only mark a memory id as dirty. Three
//! facts cannot be reconstructed later from the tables, so the code paths
//! that create them record them here: which ids a surviving memory replaces
//! ([`note_superseded`], [`note_resurrected`]) and that the user forgot a
//! memory ([`note_forgotten`]). These notes are not gated on the switch: a
//! later `rein hub enable` could not recover them.
//!
//! Everything else is decided when a push runs: [`resolve_to_send`] (for a
//! dry run [`resolve_listed`]) compares a pending entry with the memory's
//! current state and with `hub_sent` (what the hub holds from this
//! device), and [`settle_with`] records the outcome once the hub has
//! answered.

use crate::hub::protocol::{PushItem, PushStatus, WireContributor};
use crate::hub::state;
use crate::store::SqliteStore;
use crate::types::error::ReinResult;
use rusqlite::{Connection, OptionalExtension};

/// `hub_sent.content_hash` of an id the hub may hold: the device cannot say
/// whether the hub holds it, or with what content. No real hash has this
/// value (a real one is 64 hex digits). An id gets it in four ways:
///
/// - an item for the id itself was drawn for a request (an upsert, or a
///   withdraw of a memory whose row still exists) and no acknowledgement
///   of an item for the id has been recorded since;
/// - a survivor's upsert that names the id in `supersedes` was drawn for a
///   request, and was then rejected, answered `stale` or not answered. No
///   item of the id's own need ever have been sent. The id stays deferred
///   while the survivor is live and its row pending, the survivor's next
///   upsert names it again (as `unsettled`), and once that is acknowledged
///   the id sends a `withdraw` of its own; if the survivor stops being live
///   first, the id sends that `withdraw` at once, or its own upsert when it
///   is live again itself;
/// - the hub acknowledged a survivor's upsert and named the id in
///   `not_removed` ([`settle_with`]): the id sends its own `withdraw` in
///   that same push, whether or not a live row lists it
///   ([`resolve_undeferred`]), or in a later one when that push stopped or
///   reached its item limit first;
/// - the `rev` counter was repaired ([`mark_held_as_maybe`]): the id is
///   marked dirty and examined again like any pending entry. It sends an
///   upsert when its memory is live, a `forget` when its memory is gone
///   and its entry is flagged forgotten, and a `withdraw` when it is not
///   live and no live row lists it; while a live row lists it, it sends
///   nothing and waits for that row's upsert (deferred).
///
/// A draw's mark is taken back when its item is never sent
/// ([`restore_marks`]), except that a real hash is not put back once the
/// counter was repaired during that push: the id then keeps this value.
pub const MAYBE_HASH: &str = "?";

/// One `hub_outbox` row as read by [`pending_after`] and [`pending_entry`],
/// when its values are of the types they are written with
/// ([`PendingRow::Entry`]).
pub struct Pending {
    pub memory_id: String,
    pub seq: i64,
    pub forgotten: bool,
    pub supersedes: Vec<String>,
    /// The stored `supersedes` could not be read ([`read_supersedes`]).
    /// `supersedes` is empty then and the entry is resolved with that: the
    /// value lists nothing for the question which ids live rows list
    /// either, so the ids it was meant to name resolve on their own. A
    /// push writes `[]` over such a value when it resolves the entry
    /// ([`repair_supersedes`]); a dry run leaves it.
    pub supersedes_unreadable: bool,
}

/// What a push does for one pending entry.
pub enum Resolution {
    /// Send the memory. `hash` is what `hub_sent` holds afterwards;
    /// `replaced` are the ids listed in the item's `supersedes`. Those of
    /// them the hub only may have held when this was resolved (they were
    /// [`MAYBE_HASH`] already: an item of their own, or an earlier upsert
    /// naming them, had been sent and not acknowledged) are in `unsettled`:
    /// they need an item of their own after this one is acknowledged.
    Upsert {
        item: Box<PushItem>,
        hash: String,
        replaced: Vec<String>,
        unsettled: Vec<String>,
    },
    /// Tell the hub the memory is no longer offered by this device.
    Withdraw { rev: u64 },
    /// Tell the hub the user forgot the memory.
    Forget { rev: u64 },
    /// Send nothing; the entry is done.
    Nothing,
    /// Send nothing and leave the entry: a pending successor's upsert names
    /// this id and removes it at the hub.
    Defer,
}

/// What `hub_sent` said about one id before a draw changed it to
/// [`MAYBE_HASH`]: its hash (empty for a tombstone), or `None` for no row.
/// Kept with the item the draw was for, so the change can be taken back if
/// the item is never sent ([`restore_marks`], which also says when a hash
/// is not put back).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mark {
    pub memory_id: String,
    pub previous: Option<String>,
}

/// What a push does for one pending entry, and what drawing its `rev`
/// changed in `hub_sent`.
pub struct Drawn {
    pub resolution: Resolution,
    pub marks: Vec<Mark>,
    /// The draw had to repair the `rev` counter ([`state::next_rev_noting_repair`]).
    pub repaired: bool,
}

/// What the draws of one resolution left behind, apart from the `rev`.
#[derive(Default)]
struct Draws {
    marks: Vec<Mark>,
    repaired: bool,
}

impl Draws {
    /// The next `rev`, noting a repair of the counter.
    fn next_rev(&mut self, conn: &Connection) -> ReinResult<u64> {
        let (rev, repaired) = state::next_rev_noting_repair(conn)?;
        self.repaired |= repaired;
        Ok(rev)
    }
}

/// What `hub_sent` says about one id. `Held` carries the hash of the last
/// acknowledged upsert, or [`MAYBE_HASH`] when the hub may hold the id,
/// with content this device cannot name (see there for how an id gets
/// that). Every decision treats that as held with a hash that equals no
/// computed one.
enum Sent {
    Held(String),
    Tombstone,
    Unknown,
}

impl Sent {
    fn is_held(&self) -> bool {
        matches!(self, Sent::Held(_))
    }

    fn is_maybe(&self) -> bool {
        matches!(self, Sent::Held(hash) if hash == MAYBE_HASH)
    }
}

/// The columns of one `memories` row that decisions and items are built
/// from, as stored.
struct Row {
    topic: String,
    summary: String,
    content: String,
    keywords: String,
    importance: String,
    layer: String,
    source: String,
    superseded_by: Option<String>,
    status: String,
    created_at: String,
    updated_at: String,
}

impl Row {
    fn is_live(&self) -> bool {
        self.superseded_by.is_none() && self.status != "deprecated"
    }
}

/// Ids in a stored JSON array of strings; anything else reads as empty, so
/// one odd row cannot block the queue.
fn parse_ids(json: &str) -> Vec<String> {
    serde_json::from_str::<Vec<String>>(json).unwrap_or_default()
}

#[cfg(test)]
thread_local! {
    /// How many statements this thread ran to mark ids dirty: those of
    /// [`mark_dirty`] and of [`mark_held_as_maybe`].
    pub(crate) static MARK_STATEMENTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The ids a stored `supersedes` value lists: the string elements of a
/// JSON array, in order. Elements that are not strings are ignored. `None`
/// when the value cannot be read as such an array: it is not text (a BLOB,
/// a number, NULL), the text is not UTF-8, it is not JSON, it is JSON of
/// another type, or it is an array `serde_json` refuses as a whole (a lone
/// surrogate escape in a string, nesting deeper than its limit, a number
/// out of range); the string elements of such an array are not read
/// either.
///
/// The one place the column is read. Every reader goes through it: a
/// pending entry ([`read_pending`]), a note ([`listed_on`]) and the set of
/// ids live rows list ([`listed_by_live_rows`]), so they cannot disagree
/// about a value. It takes the value as SQLite hands it out
/// (`Row::get_ref`), which no stored value can make fail.
fn read_supersedes(stored: rusqlite::types::ValueRef<'_>) -> Option<Vec<String>> {
    read_supersedes_noting_loss(stored).map(|(ids, _)| ids)
}

/// [`read_supersedes`], and whether the array held elements that are not
/// strings, which the list leaves out. The one parser of the column: the
/// reconciliation marking asks this form, because it has to say when a
/// list it writes over held more than the ids it keeps.
fn read_supersedes_noting_loss(
    stored: rusqlite::types::ValueRef<'_>,
) -> Option<(Vec<String>, bool)> {
    let rusqlite::types::ValueRef::Text(bytes) = stored else {
        return None;
    };
    let json = std::str::from_utf8(bytes).ok()?;
    match serde_json::from_str::<serde_json::Value>(json).ok()? {
        serde_json::Value::Array(elements) => {
            let all = elements.len();
            let ids: Vec<String> = elements
                .into_iter()
                .filter_map(|element| match element {
                    serde_json::Value::String(id) => Some(id),
                    _ => None,
                })
                .collect();
            let dropped = ids.len() != all;
            Some((ids, dropped))
        }
        _ => None,
    }
}

/// Mark dirty: insert the row when missing, then give it a fresh `seq`.
/// Never clears `forgotten` or `supersedes`.
fn mark_dirty(conn: &Connection, memory_id: &str) -> rusqlite::Result<()> {
    #[cfg(test)]
    MARK_STATEMENTS.with(|count| count.set(count.get() + 2));
    conn.execute(
        "INSERT INTO hub_outbox (memory_id, seq, enqueued_at)
         SELECT ?1, 0, strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
          WHERE NOT EXISTS (SELECT 1 FROM hub_outbox WHERE memory_id = ?1)",
        rusqlite::params![memory_id],
    )?;
    conn.execute(
        "UPDATE hub_outbox
            SET seq = COALESCE((SELECT MAX(seq) FROM hub_outbox), 0) + 1
          WHERE memory_id = ?1",
        rusqlite::params![memory_id],
    )?;
    Ok(())
}

/// Records that the hub's copy of every id it holds is no longer known
/// ([`MAYBE_HASH`] in place of the hash of an acknowledged upsert) and
/// marks each of those ids dirty; returns how many. Ids that are already
/// maybe held, and tombstones, are left as they are. What a repaired `rev`
/// counter calls for ([`state::next_rev_noting_repair`]): each id is examined again
/// by a later push (an upsert when live, a `forget` when gone and flagged
/// forgotten, a `withdraw` when not live and listed by no live row,
/// nothing while a live row lists it), and the hub's `stale` answers to
/// what is sent show where it is ahead. Runs on the caller's connection;
/// the caller wraps it in a transaction.
///
/// Four statements, however many ids there are. The outbox comes first:
/// once `hub_sent` is changed, the ids of this sweep can no longer be told
/// from those that were maybe held before. All of them get the same `seq`,
/// one above the largest there was. Nothing needs two rows to differ in
/// `seq`: the walk orders and pages by `(seq, memory_id)`, and settling,
/// moving to the tail and the last look compare one row's `seq` with what
/// was read for that row.
pub(crate) fn mark_held_as_maybe(conn: &Connection) -> rusqlite::Result<usize> {
    #[cfg(test)]
    MARK_STATEMENTS.with(|count| count.set(count.get() + 4));
    let next: i64 = conn.query_row(
        "SELECT COALESCE(MAX(seq), 0) + 1 FROM hub_outbox",
        [],
        |row| row.get(0),
    )?;
    conn.execute(
        "INSERT INTO hub_outbox (memory_id, seq, enqueued_at)
         SELECT s.memory_id, ?2, strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
           FROM hub_sent s
          WHERE s.content_hash NOT IN ('', ?1)
            AND NOT EXISTS (SELECT 1 FROM hub_outbox o WHERE o.memory_id = s.memory_id)",
        rusqlite::params![MAYBE_HASH, next],
    )?;
    conn.execute(
        "UPDATE hub_outbox SET seq = ?2
          WHERE memory_id IN (SELECT memory_id FROM hub_sent
                               WHERE content_hash NOT IN ('', ?1))",
        rusqlite::params![MAYBE_HASH, next],
    )?;
    conn.execute(
        "UPDATE hub_sent SET content_hash = ?1 WHERE content_hash NOT IN ('', ?1)",
        rusqlite::params![MAYBE_HASH],
    )
}

fn sent_state(conn: &Connection, memory_id: &str) -> rusqlite::Result<Sent> {
    let hash: Option<String> = conn
        .query_row(
            "SELECT content_hash FROM hub_sent WHERE memory_id = ?1",
            rusqlite::params![memory_id],
            |row| row.get(0),
        )
        .optional()?;
    Ok(match hash {
        Some(hash) if hash.is_empty() => Sent::Tombstone,
        Some(hash) => Sent::Held(hash),
        None => Sent::Unknown,
    })
}

/// The `supersedes` list on `memory_id`'s own outbox row; empty without one.
/// Read like [`read_pending`] reads it ([`read_supersedes`]): the string
/// elements of a JSON array, and an empty list for a value that cannot be
/// read, so that a note on such a row is still recorded
/// ([`append_supersedes`] then replaces the value with a valid array that
/// keeps the ids that could be read).
fn listed_on(conn: &Connection, memory_id: &str) -> rusqlite::Result<Vec<String>> {
    let stored: Option<Option<Vec<String>>> = conn
        .query_row(
            "SELECT supersedes FROM hub_outbox WHERE memory_id = ?1",
            rusqlite::params![memory_id],
            |row| Ok(read_supersedes(row.get_ref(0)?)),
        )
        .optional()?;
    Ok(stored.flatten().unwrap_or_default())
}

/// Carries(id): `hub_sent` has a row for it (the hub holds it, may hold
/// it, or held it until it was withdrawn: a tombstone), or its outbox row
/// says it replaces something, or it is a long-term memory. Decides whether
/// a note is recorded. The same three things make a live memory eligible
/// ([`resolve_listed`]), so whatever stood for a fact at the hub hands its
/// place on when it is superseded or deleted, also while it is itself a
/// tombstone: a memory that was withdrawn, is live again and is superseded
/// before it was sent again, and a withdrawn tip that is deleted.
fn carries(conn: &Connection, memory_id: &str) -> rusqlite::Result<bool> {
    if !matches!(sent_state(conn, memory_id)?, Sent::Unknown)
        || !listed_on(conn, memory_id)?.is_empty()
    {
        return Ok(true);
    }
    let layer: Option<String> = conn
        .query_row(
            "SELECT layer FROM memories WHERE id = ?1",
            rusqlite::params![memory_id],
            |row| row.get(0),
        )
        .optional()?;
    Ok(layer.as_deref() == Some("LTM"))
}

/// Add `ids` to the `supersedes` list of `target`'s outbox row, creating the
/// row, and give it a fresh `seq` in every case: without one, a push that
/// read the row earlier would delete it on settling and lose the addition.
fn append_supersedes(conn: &Connection, target: &str, ids: &[String]) -> rusqlite::Result<()> {
    let mut list = listed_on(conn, target)?;
    for id in ids {
        if id != target && !list.contains(id) {
            list.push(id.clone());
        }
    }
    let json = serde_json::to_string(&list).unwrap_or_else(|_| "[]".to_string());
    mark_dirty(conn, target)?;
    conn.execute(
        "UPDATE hub_outbox SET supersedes = ?2 WHERE memory_id = ?1",
        rusqlite::params![target, json],
    )?;
    Ok(())
}

/// Whether hub sync is or ever was in use on this database
/// ([`state::ever_enabled`]: a row under `ever_enabled` with any value but
/// the text `0`, so a damaged value reads as enabled, or a switch that is
/// on, so a lost row does too). The notes below
/// keep what a later enable could not reconstruct, which only matters once
/// the hub has been used; before that they record nothing, so a database
/// that never uses the hub gets no outbox rows. False on any error,
/// including a database without the hub tables.
fn hub_ever_enabled(conn: &Connection) -> bool {
    state::ever_enabled(conn).unwrap_or(false)
}

/// A note other than the forget note must never fail the write it rides on.
/// The error names no memory.
fn note_failed(what: &'static str, error: &rusqlite::Error) {
    tracing::debug!(note = what, error = %error, "hub outbox note skipped");
}

/// `old` was superseded and `survivor` is the live memory that now stands
/// for it. When `old` carries something the hub should hear about, record on
/// `survivor`'s outbox row that it replaces `old` and whatever `old` itself
/// replaced.
///
/// Runs on the caller's connection inside the caller's transaction or
/// savepoint and opens none of its own. Not gated on the switch, only on
/// the hub having ever been enabled ([`hub_ever_enabled`]). Never
/// fails: any error, including missing hub tables, leaves the caller's write
/// as it was.
pub fn note_superseded(conn: &Connection, old: &str, survivor: &str) {
    if old == survivor || !hub_ever_enabled(conn) {
        return;
    }
    let noted = (|| -> rusqlite::Result<()> {
        if !carries(conn, old)? {
            return Ok(());
        }
        let mut ids = vec![old.to_string()];
        ids.extend(listed_on(conn, old)?);
        append_supersedes(conn, survivor, &ids)
    })();
    if let Err(error) = noted {
        note_failed("superseded", &error);
    }
}

/// `victim` is about to be deleted and `predecessor`, which it had
/// superseded, becomes live again. When `victim` carries something, record
/// on `predecessor`'s outbox row that it replaces `victim`, so the
/// resurrected memory is sent whatever its layer. Call while the victim's
/// row still exists.
///
/// Same contract as [`note_superseded`].
pub fn note_resurrected(conn: &Connection, victim: &str, predecessor: &str) {
    if victim == predecessor || !hub_ever_enabled(conn) {
        return;
    }
    let noted = (|| -> rusqlite::Result<()> {
        if !carries(conn, victim)? {
            return Ok(());
        }
        append_supersedes(conn, predecessor, &[victim.to_string()])
    })();
    if let Err(error) = noted {
        note_failed("resurrected", &error);
    }
}

/// `victim`, the live end of a supersede chain, is about to be deleted:
/// every memory it had superseded becomes live again, and each is noted
/// with [`note_resurrected`]. Call while the victim's row still exists.
///
/// On a database where the hub was never enabled this runs one statement on
/// `hub_state` and nothing else. Never fails: an error while looking for the
/// predecessors is dropped like any other note's, so the delete this rides
/// on goes through.
pub fn note_resurrections(conn: &Connection, victim: &str) {
    if !hub_ever_enabled(conn) {
        return;
    }
    let predecessors = (|| -> rusqlite::Result<Vec<String>> {
        let mut stmt = conn.prepare("SELECT id FROM memories WHERE superseded_by = ?1")?;
        let rows = stmt
            .query_map(rusqlite::params![victim], |row| row.get(0))?
            .collect();
        rows
    })();
    match predecessors {
        Ok(predecessors) => {
            for predecessor in &predecessors {
                note_resurrected(conn, victim, predecessor);
            }
        }
        Err(error) => note_failed("resurrections", &error),
    }
}

/// [`hub_ever_enabled`] for the forget note, which must not be lost to an
/// error: a database without the `hub_state` table was never enabled, and
/// any other failure to read the row is returned. The row is read like
/// everywhere ([`state::ever_enabled`]): a damaged value is enabled, and so
/// is a missing one while the switch is on, and the flag is written. Two
/// reads on a database that never enabled the hub (the schema, then one
/// statement for the two rows).
fn hub_ever_enabled_or_error(conn: &Connection) -> rusqlite::Result<bool> {
    let has_table: bool = conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM sqlite_master
                         WHERE type = 'table' AND name = 'hub_state')",
        [],
        |row| row.get(0),
    )?;
    if !has_table {
        return Ok(false);
    }
    state::ever_enabled(conn)
}

/// What a forget returns when its note could not be written
/// (`SqliteStore::delete_forgetting`). It names the hub outbox as the cause
/// and nothing else: no memory id, no path, no text of the database error.
pub const FORGET_NOTE_FAILED: &str = "nothing was forgotten: the forget could not be recorded in the hub outbox, and a memory deleted without that record would only be withdrawn at the hub, not forgotten there. The memory was kept. Hub sync was enabled on this database; `rein doctor` checks its tables";

/// The user is forgetting `memory_id`. When the hub holds or may hold it,
/// or held it before it was withdrawn, or the id merely has an outbox row,
/// flag its outbox row so the push sends `forget` if the hub turns out to
/// have it. The `forget` op calls this through
/// `SqliteStore::delete_forgetting`, inside the transaction that deletes the
/// row, so the flag and the delete are seen together or not at all. The
/// write itself is one statement: the row never exists without its flag or
/// with a placeholder `seq`. A flag on a memory whose row exists (set
/// outside that transaction) is ignored while the memory is live and goes
/// when the row settles; while the memory is not live it only keeps the
/// id from waiting for a live row that lists it, and what is sent is a
/// `withdraw` ([`resolve_listed`]).
///
/// Unlike the other notes this one can fail, and its caller must fail with
/// it: a forget whose flag is lost would reach the hub as a plain
/// `withdraw`. It runs on the caller's connection inside the caller's
/// transaction and opens none of its own, and it is gated like the others
/// on the hub having ever been enabled, not on the switch. On a database
/// that never enabled the hub, or that has no `hub_state` table, it writes
/// nothing and returns `Ok` ([`hub_ever_enabled_or_error`]). Once the hub
/// was enabled every error is returned, a missing `hub_sent` or
/// `hub_outbox` table included.
pub fn note_forgotten(conn: &Connection, memory_id: &str) -> rusqlite::Result<()> {
    if !hub_ever_enabled_or_error(conn)? {
        return Ok(());
    }
    if matches!(sent_state(conn, memory_id)?, Sent::Unknown) {
        let queued: bool = conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM hub_outbox WHERE memory_id = ?1)",
            rusqlite::params![memory_id],
            |row| row.get(0),
        )?;
        if !queued {
            return Ok(());
        }
    }
    conn.execute(
        "INSERT INTO hub_outbox (memory_id, seq, forgotten, enqueued_at)
         VALUES (?1, COALESCE((SELECT MAX(seq) FROM hub_outbox), 0) + 1, 1,
                 strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
         ON CONFLICT(memory_id) DO UPDATE SET seq = excluded.seq, forgotten = 1",
        rusqlite::params![memory_id],
    )?;
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// How many write transactions of their own (`BEGIN IMMEDIATE`, not a
    /// savepoint) this thread began through [`in_transaction`].
    pub(crate) static IMMEDIATE_BEGINS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Rolls a transaction back when it is dropped while still armed, which is
/// what happens when the body it was opened for panics.
struct RollbackOnUnwind<'a> {
    conn: &'a Connection,
    rollback: &'static str,
    armed: bool,
}

impl Drop for RollbackOnUnwind<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.conn.execute_batch(self.rollback);
        }
    }
}

/// Runs `body` as one transaction: its own when the connection has none
/// open, a savepoint inside the caller's otherwise. An error from `body`
/// or from the commit rolls it back and is returned. A panic in `body`
/// rolls it back too, on the way out: no transaction or savepoint of this
/// function is left open on the connection.
pub(crate) fn in_transaction<T>(
    conn: &Connection,
    body: impl FnOnce() -> ReinResult<T>,
) -> ReinResult<T> {
    let (begin, commit, rollback) = if conn.is_autocommit() {
        ("BEGIN IMMEDIATE", "COMMIT", "ROLLBACK")
    } else {
        (
            "SAVEPOINT hub_outbox",
            "RELEASE hub_outbox",
            "ROLLBACK TO hub_outbox; RELEASE hub_outbox",
        )
    };
    #[cfg(test)]
    if conn.is_autocommit() {
        IMMEDIATE_BEGINS.with(|count| count.set(count.get() + 1));
    }
    conn.execute_batch(begin)?;
    let mut unwinding = RollbackOnUnwind {
        conn,
        rollback,
        armed: true,
    };
    let returned = body();
    // `body` returned: from here on it is the code below that ends the
    // transaction, exactly once.
    unwinding.armed = false;
    let result = returned.and_then(|value| {
        conn.execute_batch(commit)?;
        Ok(value)
    });
    if result.is_err() {
        let _ = conn.execute_batch(rollback);
    }
    result
}

/// The WARN line for a stored `supersedes` that was read as less than it
/// held and written over: by a push that resolves such an entry
/// ([`repair_supersedes`]) and by a reconciliation that appends to one
/// ([`mark_for_reconciliation`]). Neither the value nor the id: the value
/// can be anything.
fn warn_supersedes_reset() {
    tracing::warn!("hub outbox entry held an unreadable supersedes list; read as empty and reset");
}

/// Marks what a reconciliation must look at, and returns how many outbox
/// rows it added or changed: the rows it inserted, plus the rows whose
/// list it wrote. Safe to repeat: a second run adds nothing. Called through
/// [`reconcile`], by `rein hub enable` and by the push that finds a
/// reconciliation due.
///
/// What it looks at:
///
/// - Every live long-term memory.
/// - Every id in `hub_sent`, held, maybe held or tombstone. This catches
///   deletes, supersedes and edits made while the switch was off, and a
///   restored backup whose `hub_sent` is stale.
/// - For every long-term memory that was superseded and whose
///   `superseded_by` chain ends in a live memory: that live memory, with
///   the superseded id in its `supersedes` list. Supersedes from before the
///   hub was ever enabled left no note, and a note can be lost later (its
///   row settled while the successor was not live, a list that could not
///   be read): a short-term successor would otherwise never be sent.
///
/// A live short-term memory is therefore found in two ways only: it has a
/// `hub_sent` row itself, or it is the live end of the chain of a
/// superseded long-term memory whose row still exists. No chain is followed
/// from a short-term id, and none from an id that is only in `hub_sent`.
///
/// Not recoverable here: the sources of a consolidation done before the hub
/// was ever enabled. Their rows are gone, and nothing says which memory
/// replaced them.
///
/// What it does to the outbox, which is as little as that takes:
///
/// - An id that has an outbox row keeps it exactly as it is: the same
///   `seq`, `forgotten` and `supersedes`. What is pending stays in the
///   order it was in, so a forget, a withdraw and a row that was moved to
///   the tail (rejected, unanswered, stale) are where they were. The row is
///   walked by the next push in any case.
/// - An id without a row gets one at the tail. All rows of one run share
///   one `seq`, one above the largest there was; nothing needs two rows to
///   differ in `seq` (see [`mark_held_as_maybe`]).
/// - A live end of a chain whose list lacks a superseded id gets the id
///   appended, when that changes anything. A list is read for two things
///   only: the ids in it that the hub holds or may hold are named in the
///   row's upsert (and wait for it), and a list that is not empty makes a
///   live memory eligible and makes it hand its place on. So the id is
///   appended when the hub holds or may hold it, or when the live end is
///   short-term and has no `hub_sent` row (the list is then all that makes
///   it eligible); not otherwise. The row keeps its `seq` when it had one;
///   otherwise it is created at the tail with the list.
///
/// The condition is what keeps the daily run constant: once a push has
/// uploaded a live end and settled its row, list and all, the superseded
/// ids are tombstones or unknown and the live end has a `hub_sent` row, so
/// the next run has nothing to write for that chain.
///
/// Appending to a list without a new `seq` is safe only because no push is
/// in flight: a push that had read the row before would delete it by that
/// `seq` when it settles and lose the addition (which is why a note,
/// [`append_supersedes`], always takes a fresh `seq`). Both callers hold
/// the push lock for the whole marking: the push takes it before it
/// reconciles and keeps it to its end, and `rein hub enable` takes it
/// before its transaction and keeps it until it returns. (An in-memory
/// database takes no lock and has one connection.) Do not call this from
/// anywhere that does not hold that lock.
///
/// Statements, inside one transaction (a savepoint in the caller's): three
/// whatever the number of memories (the tail `seq`; one `INSERT … SELECT`
/// for the ids without a row; one recursive query that resolves every
/// superseded long-term memory to the live end of its chain and reads that
/// row's list), plus one for each live end whose list has to be written.
/// When no list has to be written that is three statements, of which only
/// the `INSERT … SELECT` writes: the rows that pushes settled since the
/// last run are added again. The
/// lists are read in Rust by [`read_supersedes_noting_loss`], like
/// everywhere: no JSON function runs in SQL.
///
/// A list that is written over although it could not be read, or held
/// elements that are not strings (they are not kept), is reported with the
/// WARN line the repair of such a list logs ([`warn_supersedes_reset`]),
/// once for each such row, after the marking's transaction has ended
/// without an error. A list that needs no id appended is not touched and
/// not reported.
pub fn mark_for_reconciliation(store: &SqliteStore) -> ReinResult<usize> {
    let conn = store.conn();
    // Every statement of the marking is counted here, in tests.
    let counted = || {
        #[cfg(test)]
        RECONCILE_STATEMENTS.with(|count| count.set(count.get() + 1));
    };
    let (changed, resets) = in_transaction(conn, || {
        counted();
        let tail: i64 = conn.query_row(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM hub_outbox",
            [],
            |row| row.get(0),
        )?;
        counted();
        let mut changed = conn.execute(
            "INSERT INTO hub_outbox (memory_id, seq, enqueued_at)
             SELECT c.id, ?1, strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
               FROM (SELECT id FROM memories
                      WHERE layer = 'LTM' AND superseded_by IS NULL AND status != 'deprecated'
                     UNION
                     SELECT memory_id FROM hub_sent) c
              WHERE NOT EXISTS (SELECT 1 FROM hub_outbox o WHERE o.memory_id = c.id)",
            rusqlite::params![tail],
        )?;

        // Each superseded long-term memory with the live end of its chain,
        // and that row's list as stored. `UNION` keeps a chain that runs in
        // a circle from going on for ever: it yields no pair twice. A chain
        // that ends in a missing or deprecated row, or in a circle, joins
        // no live row and yields nothing. Only the pairs for which the list
        // matters are returned (see the function's comment).
        struct Tip {
            id: String,
            has_row: bool,
            list: Vec<String>,
            /// The stored list could not be read, or held more than ids.
            lossy: bool,
            grew: bool,
        }
        counted();
        let mut tips: Vec<Tip> = Vec::new();
        {
            let mut stmt = conn.prepare(
                "WITH RECURSIVE chain(old, cur) AS (
                     SELECT id, superseded_by FROM memories
                      WHERE layer = 'LTM' AND superseded_by IS NOT NULL
                     UNION
                     SELECT c.old, m.superseded_by
                       FROM chain c JOIN memories m ON m.id = c.cur
                      WHERE m.superseded_by IS NOT NULL
                 )
                 SELECT c.old, t.id, o.memory_id IS NOT NULL, o.supersedes
                   FROM chain c
                   JOIN memories t
                     ON t.id = c.cur AND t.superseded_by IS NULL AND t.status != 'deprecated'
                   LEFT JOIN hub_outbox o ON o.memory_id = t.id
                  WHERE c.old != t.id
                    AND (EXISTS (SELECT 1 FROM hub_sent s
                                  WHERE s.memory_id = c.old AND s.content_hash <> '')
                         OR (t.layer != 'LTM'
                             AND NOT EXISTS (SELECT 1 FROM hub_sent s
                                              WHERE s.memory_id = t.id)))
                  ORDER BY t.id, c.old",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let old: String = row.get(0)?;
                let tip: String = row.get(1)?;
                if tips.last().is_none_or(|last| last.id != tip) {
                    let has_row: bool = row.get(2)?;
                    let read = if has_row {
                        read_supersedes_noting_loss(row.get_ref(3)?)
                    } else {
                        Some((Vec::new(), false))
                    };
                    let lossy = !matches!(read, Some((_, false)));
                    tips.push(Tip {
                        id: tip,
                        has_row,
                        list: read.map(|(list, _)| list).unwrap_or_default(),
                        lossy,
                        grew: false,
                    });
                }
                if let Some(last) = tips.last_mut() {
                    if !last.list.contains(&old) {
                        last.list.push(old);
                        last.grew = true;
                    }
                }
            }
        }
        let mut resets = 0usize;
        for tip in tips.iter().filter(|tip| tip.grew) {
            let json = serde_json::to_string(&tip.list).unwrap_or_else(|_| "[]".to_string());
            counted();
            // An existing row keeps its `seq` and its flag.
            conn.execute(
                "INSERT INTO hub_outbox (memory_id, seq, supersedes, enqueued_at)
                 VALUES (?1, ?2, ?3, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                 ON CONFLICT(memory_id) DO UPDATE SET supersedes = excluded.supersedes",
                rusqlite::params![tip.id, tail, json],
            )?;
            changed += 1;
            if tip.has_row && tip.lossy {
                resets += 1;
            }
        }
        Ok((changed, resets))
    })?;
    for _ in 0..resets {
        warn_supersedes_reset();
    }
    Ok(changed)
}

#[cfg(test)]
thread_local! {
    /// How many statements this thread ran inside the reconciliation
    /// marking ([`mark_for_reconciliation`]), without the two that open
    /// and close its transaction or savepoint.
    pub(crate) static RECONCILE_STATEMENTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// How often this thread started a reconciliation ([`reconcile`]).
    pub(crate) static RECONCILES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// When a test sets it: a reconciliation on this thread fails after its
    /// marking, before the time is stored.
    pub(crate) static FAIL_RECONCILE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The reconciliation, as `rein hub enable` runs it and as a push runs it
/// when the last one is more than a day back
/// ([`state::reconcile_due`]): [`mark_for_reconciliation`], and `at` (an
/// RFC 3339 time) stored as `hub_state.last_reconcile_at`. One transaction,
/// a savepoint in the caller's when there is one: the marks and the time
/// are written together or not at all. Returns what the marking returned.
/// The caller holds the push lock (see [`mark_for_reconciliation`]).
///
/// It only adds rows and ids to lists (a list it appends to is written
/// anew as the ids that could be read: one that could not be read, or held
/// things that are not ids, loses those). Nothing is reset, no pending row
/// is moved, `hub_sent` is not written, and nothing is sent: the walk of a
/// push then resolves each row like any other, and a row whose memory the
/// hub holds with its current hash, and that replaces nothing the hub
/// holds, resolves to nothing and is settled without a request. What it
/// costs: the marking's few statements in one short write transaction
/// (three and the time when no list has to be written; the second of them
/// inserts a row for every live long-term memory and `hub_sent` id that
/// has none, which on the daily run is all of them), and then, in the
/// push, one resolution for each row it added and one settling transaction
/// for each page of them ([`settle_nothing`]).
pub fn reconcile(store: &SqliteStore, at: &str) -> ReinResult<usize> {
    #[cfg(test)]
    RECONCILES.with(|count| count.set(count.get() + 1));
    let conn = store.conn();
    in_transaction(conn, || {
        let marked = mark_for_reconciliation(store)?;
        #[cfg(test)]
        if FAIL_RECONCILE.with(std::cell::Cell::get) {
            return Err(crate::types::error::ReinError::Config(
                "reconciliation made to fail".into(),
            ));
        }
        state::set(conn, state::KEY_LAST_RECONCILE_AT, at)?;
        Ok(marked)
    })
}

/// Up to `limit` outbox rows in `seq, memory_id` order, without the rows
/// that cannot be read ([`PendingRow::Damaged`]). Only tests read the
/// outbox this way; a push pages through it ([`pending_after`]).
#[cfg(test)]
pub fn pending(store: &SqliteStore, limit: usize) -> ReinResult<Vec<Pending>> {
    let limit = i64::try_from(limit).unwrap_or(i64::MAX);
    let mut stmt = store.conn().prepare(
        "SELECT memory_id, seq, forgotten, supersedes, rowid FROM hub_outbox
         ORDER BY seq, memory_id LIMIT ?1",
    )?;
    let rows = stmt
        .query_map(rusqlite::params![limit], read_pending)?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows.into_iter().filter_map(PendingRow::entry).collect())
}

/// A stored value kept exactly as SQLite handed it out, to be bound to a
/// statement again: text keeps its bytes also when they are not UTF-8, so
/// it still compares as the text it is.
#[derive(Debug, Clone, PartialEq)]
pub enum Cell {
    Null,
    Integer(i64),
    Real(f64),
    Text(Vec<u8>),
    Blob(Vec<u8>),
}

impl From<rusqlite::types::ValueRef<'_>> for Cell {
    fn from(value: rusqlite::types::ValueRef<'_>) -> Self {
        use rusqlite::types::ValueRef;
        match value {
            ValueRef::Null => Self::Null,
            ValueRef::Integer(n) => Self::Integer(n),
            ValueRef::Real(n) => Self::Real(n),
            ValueRef::Text(bytes) => Self::Text(bytes.to_vec()),
            ValueRef::Blob(bytes) => Self::Blob(bytes.to_vec()),
        }
    }
}

impl rusqlite::ToSql for Cell {
    fn to_sql(&self) -> rusqlite::Result<rusqlite::types::ToSqlOutput<'_>> {
        use rusqlite::types::{ToSqlOutput, ValueRef};
        Ok(ToSqlOutput::Borrowed(match self {
            Self::Null => ValueRef::Null,
            Self::Integer(n) => ValueRef::Integer(*n),
            Self::Real(n) => ValueRef::Real(*n),
            Self::Text(bytes) => ValueRef::Text(bytes),
            Self::Blob(bytes) => ValueRef::Blob(bytes),
        }))
    }
}

/// Where a page of the outbox ended: the `seq` and the `memory_id` of its
/// last row, as stored, whatever their types.
pub type Cursor = (Cell, Cell);

/// The largest `seq` a row is read with. A `seq` counts marks and comes
/// nowhere near this; one above it is damage like a `seq` of the wrong
/// type ([`PendingRow::Damaged`]), and for the same reason: `MAX(seq) +
/// 1`, which the triggers and every mark take for a fresh `seq`, leaves
/// the integers at the top of them, and every `seq` drawn after that is a
/// real number no page reads. Half the range, so that no sum of a `seq`
/// that is read and a small number overflows.
pub const SEQ_CEILING: i64 = i64::MAX / 2;

/// An outbox row whose `memory_id`, `seq` or `forgotten` is not of the
/// type the column is written with, or whose `seq` is above
/// [`SEQ_CEILING`], so that no [`Pending`] can be made of
/// it. A push sets it aside ([`set_aside`]); it is never resolved.
pub struct Damaged {
    /// The row is addressed by this: its `memory_id` or `seq` may be a
    /// value no comparison in a statement finds.
    rowid: i64,
    /// The `memory_id` is not text (or not UTF-8): the row identifies no
    /// memory.
    pub nameless: bool,
    cursor: Cursor,
}

/// One outbox row as a page hands it out.
pub enum PendingRow {
    Entry(Pending),
    Damaged(Damaged),
}

impl PendingRow {
    /// The row when it could be read.
    pub fn entry(self) -> Option<Pending> {
        match self {
            Self::Entry(pending) => Some(pending),
            Self::Damaged(_) => None,
        }
    }

    /// What [`pending_after`] takes to go on behind this row.
    pub fn cursor(&self) -> Cursor {
        match self {
            Self::Entry(pending) => (
                Cell::Integer(pending.seq),
                Cell::Text(pending.memory_id.clone().into_bytes()),
            ),
            Self::Damaged(damaged) => damaged.cursor.clone(),
        }
    }
}

/// Reads the columns `memory_id, seq, forgotten, supersedes, rowid`. Every
/// value is taken as SQLite hands it out (`Row::get_ref`): one damaged
/// value must not make the whole page unreadable. A `memory_id` that is
/// not UTF-8 text, a `seq` that is not an integer or is above
/// [`SEQ_CEILING`], or a `forgotten` that is not an integer makes the row
/// [`PendingRow::Damaged`]; an unreadable
/// `supersedes` reads as empty ([`read_supersedes`]). Only a `rowid` that
/// is not an integer fails, and SQLite stores no such thing.
fn read_pending(row: &rusqlite::Row<'_>) -> rusqlite::Result<PendingRow> {
    use rusqlite::types::ValueRef;
    let memory_id = match row.get_ref(0)? {
        ValueRef::Text(bytes) => std::str::from_utf8(bytes).ok().map(str::to_string),
        _ => None,
    };
    let seq = match row.get_ref(1)? {
        ValueRef::Integer(seq) if seq <= SEQ_CEILING => Some(seq),
        _ => None,
    };
    let forgotten = match row.get_ref(2)? {
        ValueRef::Integer(flag) => Some(flag != 0),
        _ => None,
    };
    let (Some(memory_id), Some(seq), Some(forgotten)) = (&memory_id, seq, forgotten) else {
        return Ok(PendingRow::Damaged(Damaged {
            rowid: row.get(4)?,
            nameless: memory_id.is_none(),
            cursor: (row.get_ref(1)?.into(), row.get_ref(0)?.into()),
        }));
    };
    let listed = read_supersedes(row.get_ref(3)?);
    Ok(PendingRow::Entry(Pending {
        memory_id: memory_id.clone(),
        seq,
        forgotten,
        supersedes_unreadable: listed.is_none(),
        supersedes: listed.unwrap_or_default(),
    }))
}

/// The statement behind [`pending_after`]. Its order is the order of the
/// index `idx_hub_outbox_seq_id` on `(seq, memory_id)`, so a page is read
/// off the index without a sort; after a reconciliation thousands of rows
/// share one `seq`, and an index on `seq` alone would sort that tail again
/// for every page. `?2` and `?3` are the cursor, of whatever types the
/// last row held. A `memory_id` that is NULL sorts first in its `seq` and
/// compares with nothing, so the rows behind such a cursor are those of
/// that `seq` with an id.
const PENDING_AFTER_SQL: &str =
    "SELECT memory_id, seq, forgotten, supersedes, rowid FROM hub_outbox
          WHERE seq <= ?1
            AND (?2 IS NULL OR seq > ?2
                 OR (seq = ?2 AND (memory_id > ?3 OR (?3 IS NULL AND memory_id IS NOT NULL))))
          ORDER BY seq, memory_id LIMIT ?4";

/// One page of a walk over the outbox: up to `limit` rows in `seq,
/// memory_id` order that come after `after` and whose `seq` is at most
/// `max_seq`. A push reads `max_seq` once before it starts, so an entry
/// marked again or moved to the tail while it runs is not met twice.
///
/// No stored value fails a page: a row that cannot be read comes back as
/// [`PendingRow::Damaged`]. A row whose `seq` is text or a BLOB, or a
/// number above [`SEQ_CEILING`], is on no page, because such a value is
/// above every bound; [`unpaged`] finds those.
pub fn pending_after(
    store: &SqliteStore,
    after: Option<&Cursor>,
    max_seq: i64,
    limit: usize,
) -> ReinResult<Vec<PendingRow>> {
    let limit = i64::try_from(limit).unwrap_or(i64::MAX);
    let none = (Cell::Null, Cell::Null);
    let (after_seq, after_id) = after.unwrap_or(&none);
    let mut stmt = store.conn().prepare(PENDING_AFTER_SQL)?;
    let rows = stmt
        .query_map(
            rusqlite::params![max_seq, after_seq, after_id, limit],
            read_pending,
        )?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

/// The rows no page reaches: those whose `seq` is above [`SEQ_CEILING`],
/// which in SQLite's order is also every text and every BLOB (and a real
/// number beyond the integers). All of them are [`PendingRow::Damaged`].
/// Read off the index, so it costs one probe while there is none.
///
/// Such a row does more than sit there: `MAX(seq)` is that value, and
/// `MAX(seq) + 1`, which the triggers and every mark use for a fresh
/// `seq`, is then the same small number each time. A push therefore sets
/// these rows aside before anything else ([`set_aside`]).
pub fn unpaged(store: &SqliteStore) -> ReinResult<Vec<Damaged>> {
    let mut stmt = store.conn().prepare(
        "SELECT memory_id, seq, forgotten, supersedes, rowid FROM hub_outbox
          WHERE seq > ?1 ORDER BY seq, memory_id",
    )?;
    let rows = stmt
        .query_map(rusqlite::params![SEQ_CEILING], read_pending)?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows
        .into_iter()
        .filter_map(|row| match row {
            PendingRow::Damaged(damaged) => Some(damaged),
            PendingRow::Entry(_) => None,
        })
        .collect())
}

/// Takes a row that cannot be read out of the way of the walk. One without
/// a usable `memory_id` is deleted: it identifies nothing, and nothing
/// could ever be sent for it. Any other is moved to the tail with a fresh
/// integer `seq`, which is also what repairs a `seq` of the wrong type or
/// above [`SEQ_CEILING`], and a `forgotten` that is not an integer is
/// written again: 0 while the memory has a row, 1 once it has none. A
/// memory that is still there was not forgotten; for one that is gone the
/// flag chooses between a withdraw and a forget, and the forget is the
/// one that removes at least what the other does. So a set-aside row can
/// be read by the next push, and no row is set aside by every push.
///
/// Addressed by `rowid`, since a damaged `memory_id` or `seq` is not a
/// value a statement finds a row by, and only while the row still holds
/// the `seq` and the `memory_id` it was read with (`IS`, which also
/// compares NULL and values of any type): a row that has taken the place
/// of the one that was read is left alone.
pub fn set_aside(store: &SqliteStore, damaged: &Damaged) -> ReinResult<()> {
    let conn = store.conn();
    let (seq, memory_id) = &damaged.cursor;
    if damaged.nameless {
        conn.execute(
            "DELETE FROM hub_outbox WHERE rowid = ?1 AND seq IS ?2 AND memory_id IS ?3",
            rusqlite::params![damaged.rowid, seq, memory_id],
        )?;
    } else {
        conn.execute(
            "UPDATE hub_outbox
                SET seq = (SELECT CAST(COALESCE(MAX(seq), 0) AS INTEGER) + 1
                             FROM hub_outbox WHERE seq <= ?4),
                    forgotten = CASE
                        WHEN typeof(forgotten) = 'integer' THEN forgotten
                        WHEN EXISTS (SELECT 1 FROM memories
                                      WHERE memories.id = hub_outbox.memory_id) THEN 0
                        ELSE 1 END
              WHERE rowid = ?1 AND seq IS ?2 AND memory_id IS ?3",
            rusqlite::params![damaged.rowid, seq, memory_id, SEQ_CEILING],
        )?;
    }
    Ok(())
}

/// The outbox row of one memory id, if it has one that can be read. A row
/// whose `seq` or `forgotten` is damaged reads as none here: no caller
/// could do anything with it, and the walk of the next push sets it aside
/// and repairs both.
pub fn pending_entry(store: &SqliteStore, memory_id: &str) -> ReinResult<Option<Pending>> {
    Ok(store
        .conn()
        .query_row(
            "SELECT memory_id, seq, forgotten, supersedes, rowid FROM hub_outbox
              WHERE memory_id = ?1",
            rusqlite::params![memory_id],
            read_pending,
        )
        .optional()?
        .and_then(PendingRow::entry))
}

/// The largest `seq` a page can reach, 0 when there is none: the largest
/// number in the column up to [`SEQ_CEILING`], rounded up when it is not
/// an integer. Text, BLOBs and numbers above the ceiling are left out
/// ([`unpaged`]). Read off the index, from its end.
pub fn max_seq(store: &SqliteStore) -> ReinResult<i64> {
    let top: Option<i64> = store
        .conn()
        .query_row(
            "SELECT seq FROM hub_outbox WHERE seq <= ?1 ORDER BY seq DESC LIMIT 1",
            rusqlite::params![SEQ_CEILING],
            |row| {
                Ok(match row.get_ref(0)? {
                    rusqlite::types::ValueRef::Integer(seq) => seq,
                    // Saturates; a row behind it is read as damaged.
                    rusqlite::types::ValueRef::Real(seq) => seq.ceil() as i64,
                    _ => 0,
                })
            },
        )
        .optional()?;
    Ok(top.unwrap_or(0))
}

/// How many rows the outbox holds.
pub fn pending_count(store: &SqliteStore) -> ReinResult<usize> {
    let rows: i64 = store
        .conn()
        .query_row("SELECT COUNT(*) FROM hub_outbox", [], |row| row.get(0))?;
    Ok(usize::try_from(rows).unwrap_or(0))
}

fn load_row(conn: &Connection, memory_id: &str) -> rusqlite::Result<Option<Row>> {
    conn.query_row(
        "SELECT topic, summary, content, keywords, importance, layer, source,
                superseded_by, status, created_at, updated_at
           FROM memories WHERE id = ?1",
        rusqlite::params![memory_id],
        |row| {
            Ok(Row {
                topic: row.get(0)?,
                summary: row.get(1)?,
                content: row.get(2)?,
                keywords: row.get(3)?,
                importance: row.get(4)?,
                layer: row.get(5)?,
                source: row.get(6)?,
                superseded_by: row.get(7)?,
                status: row.get(8)?,
                created_at: row.get(9)?,
                updated_at: row.get(10)?,
            })
        },
    )
    .optional()
}

#[cfg(test)]
thread_local! {
    /// How often this thread worked out which ids live rows list.
    pub(crate) static LISTINGS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The ids that outbox rows list in `supersedes`, counting only rows whose
/// own memory is live (exists, not superseded, not deprecated) and never a
/// row's own id. Exact ids, as [`read_supersedes`] reads them.
///
/// Only a live memory is ever upserted, and only an upsert removes the ids
/// it names. A listing row whose memory is not live sends a withdraw or
/// nothing, so it must not keep anything waiting: in a chain A, B, C the
/// row of B still lists A, and A waits for C alone.
///
/// Worked out once, when it is first asked, and kept: reading every row's
/// list for every row examined is quadratic right after `rein hub enable`.
/// One value serves one walk over the outbox (a push's walk, its second
/// look, a dry run), so what it says is the state when that walk first
/// needed it. What changes afterwards, by this push settling a row or by
/// another connection, is not in it:
///
/// - An id that comes to be listed afterwards (a live row was noted as
///   replacing it) can resolve to a `withdraw` from this value. The push's
///   last look catches that: for a request that carries a withdraw it
///   works the set out again ([`listed_by_live_rows`]) and drops a
///   withdraw whose id a live row lists (unless the id's entry is flagged
///   forgotten, as here). A dry run has no last look and
///   counts such an id as a withdrawal.
/// - An id that stops being listed afterwards (its lister was settled,
///   deprecated, superseded or deleted) stays deferred, which is the safe
///   side, until the next value is worked out: the second look of the
///   same push, which a push takes only when it settled a row, or the
///   next push.
#[derive(Default)]
pub struct Listed {
    ids: std::cell::OnceCell<std::collections::HashSet<String>>,
}

impl Listed {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether a live row other than `memory_id`'s own lists it.
    fn lists(&self, conn: &Connection, memory_id: &str) -> rusqlite::Result<bool> {
        if self.ids.get().is_none() {
            // Cannot be set already: this is the only place that sets it.
            let _ = self.ids.set(listed_by_live_rows(conn)?);
        }
        Ok(self.ids.get().is_some_and(|ids| ids.contains(memory_id)))
    }
}

/// What [`Listed`] holds: the ids that the `supersedes` of outbox rows
/// with a live memory list, without a row's own id. Each value is read by
/// [`read_supersedes`], the reader a pending entry is read with, so a
/// value lists here exactly what the entry's own resolution replaces; one
/// that cannot be read lists nothing. No stored value can fail this: the
/// column is taken as SQLite hands it out and never passed to a JSON
/// function in SQL.
///
/// One statement over the outbox rows whose memory is live and whose value
/// is not exactly `[]` (a comparison of bytes, which leaves out the rows
/// that replace nothing), and one parse for each row it returns.
///
/// Called by [`Listed`] once per walk, and by the push's last look once
/// for each request that carries a withdraw it could hold back.
pub(crate) fn listed_by_live_rows(
    conn: &Connection,
) -> rusqlite::Result<std::collections::HashSet<String>> {
    #[cfg(test)]
    LISTINGS.with(|count| count.set(count.get() + 1));
    let mut stmt = conn.prepare(
        "SELECT o.memory_id, o.supersedes
           FROM hub_outbox o
           JOIN memories m
             ON m.id = o.memory_id AND m.superseded_by IS NULL AND m.status != 'deprecated'
          WHERE o.supersedes IS NOT '[]'",
    )?;
    let mut ids = std::collections::HashSet::new();
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let Some(listed) = read_supersedes(row.get_ref(1)?) else {
            continue;
        };
        let own = row.get_ref(0)?.as_str().ok();
        for id in listed {
            if own != Some(id.as_str()) {
                ids.insert(id);
            }
        }
    }
    Ok(ids)
}

/// The text the hub should hold. A row the cold strip cut down to its
/// summary still stands for the full text kept in `cold_archive`.
fn effective_content(conn: &Connection, memory_id: &str, row: &Row) -> rusqlite::Result<String> {
    if row.content == row.summary {
        let archived: Option<String> = conn
            .query_row(
                "SELECT content FROM cold_archive WHERE memory_id = ?1",
                rusqlite::params![memory_id],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(full) = archived {
            return Ok(full);
        }
    }
    Ok(row.content.clone())
}

/// Whether `memory_id`'s own outbox row says the user forgot it.
fn flagged_forgotten(conn: &Connection, memory_id: &str) -> rusqlite::Result<bool> {
    conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM hub_outbox WHERE memory_id = ?1 AND forgotten != 0)",
        rusqlite::params![memory_id],
        |row| row.get(0),
    )
}

fn draw(conn: &Connection, draw_rev: bool, draws: &mut Draws) -> ReinResult<u64> {
    if draw_rev {
        draws.next_rev(conn)
    } else {
        Ok(0)
    }
}

/// Records, for an item about to be put on the wire, that the hub's copy of
/// `memory_id` is no longer known ([`MAYBE_HASH`]). Only a row that says
/// held is changed, unless `create` is set. What the row said before is
/// added to `marks` when this changes it.
fn mark_maybe(
    conn: &Connection,
    memory_id: &str,
    create: bool,
    marks: &mut Vec<Mark>,
) -> rusqlite::Result<()> {
    let previous: Option<String> = conn
        .query_row(
            "SELECT content_hash FROM hub_sent WHERE memory_id = ?1",
            rusqlite::params![memory_id],
            |row| row.get(0),
        )
        .optional()?;
    let changes = match previous.as_deref() {
        Some(MAYBE_HASH) => false,
        Some("") | None => create,
        Some(_) => true,
    };
    if changes {
        marks.push(Mark {
            memory_id: memory_id.to_string(),
            previous,
        });
    }
    if create {
        conn.execute(
            "INSERT INTO hub_sent (memory_id, content_hash, sent_at)
             VALUES (?1, ?2, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
             ON CONFLICT(memory_id) DO UPDATE SET content_hash = excluded.content_hash",
            rusqlite::params![memory_id, MAYBE_HASH],
        )?;
    } else {
        conn.execute(
            "UPDATE hub_sent SET content_hash = ?2 WHERE memory_id = ?1 AND content_hash <> ''",
            rusqlite::params![memory_id, MAYBE_HASH],
        )?;
    }
    Ok(())
}

/// The `rev` for an upsert of `memory_id` that names `replaced` in its
/// `supersedes`, and in the same transaction the record of what the request
/// may do at the hub without the device ever learning it ([`MAYBE_HASH`]):
/// the hub may hold `memory_id` from now on, with this version or an older
/// one, and it may have dropped each replaced id. A hash recorded earlier is
/// replaced. Settling the acknowledged upsert puts the real hash back and
/// takes the replaced ids out.
fn draw_for_upsert(
    conn: &Connection,
    memory_id: &str,
    replaced: &[String],
    draw_rev: bool,
    draws: &mut Draws,
) -> ReinResult<u64> {
    if !draw_rev {
        return Ok(0);
    }
    let mut made = Draws::default();
    let rev = in_transaction(conn, || {
        let rev = made.next_rev(conn)?;
        mark_maybe(conn, memory_id, true, &mut made.marks)?;
        for old in replaced {
            mark_maybe(conn, old, false, &mut made.marks)?;
        }
        Ok(rev)
    })?;
    draws.marks.extend(made.marks);
    draws.repaired |= made.repaired;
    Ok(rev)
}

/// The `rev` for a withdraw of a memory whose row still exists, and in the
/// same transaction the record that the hub may have dropped it: the row
/// can become live again, and must then be sent whatever hash was recorded.
fn draw_for_withdraw_of_row(
    conn: &Connection,
    memory_id: &str,
    draw_rev: bool,
    draws: &mut Draws,
) -> ReinResult<u64> {
    if !draw_rev {
        return Ok(0);
    }
    let mut made = Draws::default();
    let rev = in_transaction(conn, || {
        let rev = made.next_rev(conn)?;
        mark_maybe(conn, memory_id, false, &mut made.marks)?;
        Ok(rev)
    })?;
    draws.marks.extend(made.marks);
    draws.repaired |= made.repaired;
    Ok(rev)
}

/// Takes back what draws wrote for items that were not sent: every id in
/// `marks` whose `hub_sent` row still says [`MAYBE_HASH`] gets back what it
/// said before the draw (a hash, a tombstone, or no row), except the ids in
/// `keep`, which an item that is being sent touches too. Runs on the
/// caller's connection; the caller wraps it in a transaction. A draw's
/// `rev` is not given back: the counter only goes up.
///
/// With `repaired` the `rev` counter was repaired since the push began
/// ([`state::next_rev_noting_repair`]): a real hash is then not put back. The repair
/// set every id recorded with a real hash to [`MAYBE_HASH`] and could not
/// see that this one had had one; putting it back would exempt the id from
/// the repair. It keeps [`MAYBE_HASH`] (saying too much is the safe side)
/// and is marked dirty, so that a later push looks at it again as it does
/// at the ids the repair marked. A tombstone and a missing row are put
/// back as always: the repair leaves those alone too.
pub fn restore_marks(
    conn: &Connection,
    marks: &[Mark],
    keep: &std::collections::HashSet<&str>,
    repaired: bool,
) -> ReinResult<()> {
    for mark in marks {
        if keep.contains(mark.memory_id.as_str()) {
            continue;
        }
        match &mark.previous {
            Some(hash) if repaired && !hash.is_empty() => {
                let maybe: bool = conn.query_row(
                    "SELECT EXISTS (SELECT 1 FROM hub_sent
                                     WHERE memory_id = ?1 AND content_hash = ?2)",
                    rusqlite::params![mark.memory_id, MAYBE_HASH],
                    |row| row.get(0),
                )?;
                if maybe {
                    mark_dirty(conn, &mark.memory_id)?;
                }
                0
            }
            Some(hash) => conn.execute(
                "UPDATE hub_sent SET content_hash = ?2 WHERE memory_id = ?1 AND content_hash = ?3",
                rusqlite::params![mark.memory_id, hash, MAYBE_HASH],
            )?,
            None => conn.execute(
                "DELETE FROM hub_sent WHERE memory_id = ?1 AND content_hash = ?2",
                rusqlite::params![mark.memory_id, MAYBE_HASH],
            )?,
        };
    }
    Ok(())
}

/// Whether a queued item may still be sent: its outbox row still has the
/// `seq` that was read, and, with `needs_live` (an upsert), its memory row
/// is still live. Reads only, on the caller's connection.
pub fn still_current(conn: &Connection, p: &Pending, needs_live: bool) -> ReinResult<bool> {
    // A `seq` that is no longer an integer is not the one that was read.
    let seq: Option<i64> = conn
        .query_row(
            "SELECT seq FROM hub_outbox WHERE memory_id = ?1",
            rusqlite::params![p.memory_id],
            |row| Ok(row.get_ref(0)?.as_i64().ok()),
        )
        .optional()?
        .flatten();
    if seq != Some(p.seq) {
        return Ok(false);
    }
    if !needs_live {
        return Ok(true);
    }
    Ok(conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM memories
                         WHERE id = ?1 AND superseded_by IS NULL AND status != 'deprecated')",
        rusqlite::params![p.memory_id],
        |row| row.get(0),
    )?)
}

/// [`resolve_listed`] for one entry on its own: which ids live rows list is
/// worked out for this entry alone. Only tests resolve an entry this way;
/// a push and a dry run resolve the entries of a walk
/// ([`resolve_to_send`], [`resolve_listed`]).
#[cfg(test)]
pub fn resolve(store: &SqliteStore, p: &Pending, draw_rev: bool) -> ReinResult<Resolution> {
    resolve_listed(store, p, draw_rev, &Listed::new())
}

/// The decision table for one pending entry of a walk over the outbox:
/// `listed` is the walk's record of which ids live rows list ([`Listed`]),
/// worked out at most once for all its entries.
///
/// Reads only, except that with `draw_rev` an item to be sent takes the
/// next value of the `rev` counter, and an upsert, or a withdraw of a row
/// that still exists, also records in the same short transaction what the
/// request may change at the hub ([`draw_for_upsert`],
/// [`draw_for_withdraw_of_row`]). Do not call with `draw_rev` inside a
/// transaction that may roll back. Without `draw_rev` nothing is written
/// and `rev` is 0, for a dry run.
pub fn resolve_listed(
    store: &SqliteStore,
    p: &Pending,
    draw_rev: bool,
    listed: &Listed,
) -> ReinResult<Resolution> {
    resolve_marking(store, p, draw_rev, Some(listed), &mut Draws::default())
}

/// [`resolve_listed`] for an item that is to be sent: draws its `rev`, and
/// returns with the resolution what the draw changed in `hub_sent`, so that
/// it can be taken back if the item is not sent after all
/// ([`restore_marks`]), and whether the draw repaired the `rev` counter.
pub fn resolve_to_send(store: &SqliteStore, p: &Pending, listed: &Listed) -> ReinResult<Drawn> {
    resolve_drawing(store, p, Some(listed))
}

/// [`resolve_to_send`] without the defer rule: the entry is resolved as if
/// no live row listed its id, so an id the hub holds or may hold and whose
/// memory is not live sends its own `withdraw` (a `forget` when its entry
/// is flagged forgotten, its own upsert when the memory is live), also
/// while a live row lists it.
///
/// The one place a held id is resolved without deferring, and for one kind
/// of id only: one the hub has just named in `not_removed`
/// ([`settle_with`]). The hub stored the survivor's upsert and said that it
/// did not remove this id, so the wait is over without what it was for,
/// and waiting for the survivor's next upsert can go on for ever: that
/// upsert draws a `rev` that is still not above the one the hub has for
/// the id, and nothing but an item for the id itself gets the `stale`
/// answer that raises the counter. The hub holds the survivor's text, so
/// the withdraw cannot leave it with neither.
pub fn resolve_undeferred(store: &SqliteStore, p: &Pending) -> ReinResult<Drawn> {
    resolve_drawing(store, p, None)
}

fn resolve_drawing(store: &SqliteStore, p: &Pending, listed: Option<&Listed>) -> ReinResult<Drawn> {
    let mut draws = Draws::default();
    let resolution = resolve_marking(store, p, true, listed, &mut draws)?;
    Ok(Drawn {
        resolution,
        marks: draws.marks,
        repaired: draws.repaired,
    })
}

/// `listed` is the walk's record of which ids live rows list; `None`
/// resolves without the defer rule ([`resolve_undeferred`]).
fn resolve_marking(
    store: &SqliteStore,
    p: &Pending,
    draw_rev: bool,
    listed: Option<&Listed>,
    draws: &mut Draws,
) -> ReinResult<Resolution> {
    let conn = store.conn();
    let id = p.memory_id.as_str();
    // A list that could not be read was read as empty, here and by
    // everything that asks which ids live rows list. A push says so in the
    // column.
    if p.supersedes_unreadable && draw_rev {
        repair_supersedes(conn, p)?;
    }
    let sent = sent_state(conn, id)?;
    let row = load_row(conn, id)?;
    let live = row.as_ref().is_some_and(Row::is_live);

    // A replaced id the hub holds waits for the live memory that lists it,
    // whose upsert removes it at the hub in the same step as the new text
    // arrives. It waits for as long as that row is pending and its memory
    // live, whatever happens to the upsert meanwhile: the hub keeping the
    // older text is better than the hub holding neither. It stops waiting
    // as soon as no live row lists it: the listing row settled, or the
    // lister's memory stopped being live. That includes an id whose own
    // row is gone (a consolidation's source, a deleted tip listed by its
    // resurrected predecessor): deleted and held does not mean withdrawn
    // while a live row lists it. `listed` is the walk's view of this
    // ([`Listed`]). A forgotten id is never deferred: its `forget` must
    // reach the hub, and a survivor's upsert leaves it out (see `replaced`
    // below). The one exception is an id the hub named in `not_removed`,
    // which the push resolves without this rule ([`resolve_undeferred`]).
    if let Some(listed) = listed {
        if !live && !p.forgotten && sent.is_held() && listed.lists(conn, id)? {
            return Ok(Resolution::Defer);
        }
    }
    let Some(row) = row else {
        return Ok(match (&sent, p.forgotten) {
            (Sent::Held(_) | Sent::Tombstone, true) => Resolution::Forget {
                rev: draw(conn, draw_rev, draws)?,
            },
            (Sent::Held(_), false) => Resolution::Withdraw {
                rev: draw(conn, draw_rev, draws)?,
            },
            _ => Resolution::Nothing,
        });
    };
    if !live {
        return Ok(if sent.is_held() {
            Resolution::Withdraw {
                rev: draw_for_withdraw_of_row(conn, id, draw_rev, draws)?,
            }
        } else {
            Resolution::Nothing
        });
    }
    // From here on the entry's list decides what is sent. (A removal,
    // above, does not read it.)
    //
    // Any `hub_sent` row makes a live memory eligible, a tombstone
    // included: the hub held this id once and the device took it out
    // because the memory was not live. It is live again (a successor was
    // deleted and `clean_memory_refs` set `superseded_by` back to NULL, or
    // its status left `deprecated`), so it goes back. A tombstone equals no
    // hash, so it is sent whatever its text.
    let eligible = row.layer == "LTM" || !matches!(sent, Sent::Unknown) || !p.supersedes.is_empty();
    if !eligible {
        return Ok(Resolution::Nothing);
    }

    let content = effective_content(conn, id, &row)?;
    let keywords = wire_keywords(&row.keywords);
    let mut contributors: Vec<WireContributor> = store
        .provenance_for(id)?
        .into_iter()
        .map(|c| WireContributor {
            agent: c.agent,
            project: c.project,
            origin: c.origin,
            first_seen: c.first_seen,
            last_seen: c.last_seen,
        })
        .collect();
    contributors
        .sort_by(|a, b| (&a.agent, &a.project, &a.origin).cmp(&(&b.agent, &b.project, &b.origin)));
    let hash = item_hash(&row, &content, &keywords, &contributors);

    // The listed ids the hub still holds. One whose own entry is flagged
    // forgotten is left out: that entry sends `forget` for it.
    let mut replaced: Vec<String> = Vec::new();
    let mut unsettled: Vec<String> = Vec::new();
    for listed in &p.supersedes {
        if listed == id || replaced.contains(listed) || flagged_forgotten(conn, listed)? {
            continue;
        }
        let state = sent_state(conn, listed)?;
        if state.is_held() {
            if state.is_maybe() {
                unsettled.push(listed.clone());
            }
            replaced.push(listed.clone());
        }
    }
    // Unchanged and replacing nothing the hub holds: nothing to say. With a
    // held id to replace, the memory is sent again so the hub drops that id
    // in the same step.
    if replaced.is_empty() && matches!(&sent, Sent::Held(held) if *held == hash) {
        return Ok(Resolution::Nothing);
    }

    let item = PushItem::Upsert {
        origin_id: p.memory_id.clone(),
        rev: draw_for_upsert(conn, id, &replaced, draw_rev, draws)?,
        content_hash: hash.clone(),
        supersedes: replaced.clone(),
        topic: row.topic,
        summary: row.summary,
        content,
        keywords,
        importance: row.importance,
        layer: row.layer,
        source: row.source,
        created_at: row.created_at,
        updated_at: row.updated_at,
        contributors,
    };
    Ok(Resolution::Upsert {
        item: Box::new(item),
        hash,
        replaced,
        unsettled,
    })
}

/// Writes `[]` over the `supersedes` of `p`'s outbox row when the value is
/// still one that cannot be read and the row still has the `seq` that was
/// read, in one transaction with the check; logs one WARN line when it
/// did. A value that became readable since (a note replaces an unreadable
/// value with a valid array and gives the row a new `seq`) is left alone.
/// The `seq` is not changed: the item built from the entry must still pass
/// the last look.
fn repair_supersedes(conn: &Connection, p: &Pending) -> ReinResult<()> {
    let repaired = in_transaction(conn, || {
        let unreadable: Option<bool> = conn
            .query_row(
                "SELECT supersedes FROM hub_outbox WHERE memory_id = ?1 AND seq = ?2",
                rusqlite::params![p.memory_id, p.seq],
                |row| Ok(read_supersedes(row.get_ref(0)?).is_none()),
            )
            .optional()?;
        if unreadable != Some(true) {
            return Ok(false);
        }
        conn.execute(
            "UPDATE hub_outbox SET supersedes = '[]' WHERE memory_id = ?1 AND seq = ?2",
            rusqlite::params![p.memory_id, p.seq],
        )?;
        Ok(true)
    })?;
    if repaired {
        warn_supersedes_reset();
    }
    Ok(())
}

/// After the hub took an id out: keep a tombstone while a later forget may
/// still have to reach the hub, which is while the memory row exists, or
/// when the id's outbox row is flagged forgotten right now (the forget
/// arrived while this removal was in flight; that entry sends `forget` and
/// then deletes the row). Otherwise drop the `hub_sent` row.
fn mark_removed(conn: &Connection, memory_id: &str) -> rusqlite::Result<()> {
    let exists: bool = conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM memories WHERE id = ?1)",
        rusqlite::params![memory_id],
        |row| row.get(0),
    )?;
    if exists || flagged_forgotten(conn, memory_id)? {
        conn.execute(
            "UPDATE hub_sent
                SET content_hash = '', sent_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
              WHERE memory_id = ?1",
            rusqlite::params![memory_id],
        )?;
    } else {
        conn.execute(
            "DELETE FROM hub_sent WHERE memory_id = ?1",
            rusqlite::params![memory_id],
        )?;
    }
    Ok(())
}

/// Makes sure `memory_id` has an outbox row, without moving one it has.
fn keep_entry(conn: &Connection, memory_id: &str) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT INTO hub_outbox (memory_id, seq, enqueued_at)
         SELECT ?1, COALESCE((SELECT MAX(seq) FROM hub_outbox), 0) + 1,
                strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
          WHERE NOT EXISTS (SELECT 1 FROM hub_outbox WHERE memory_id = ?1)",
        rusqlite::params![memory_id],
    )?;
    Ok(())
}

/// Records the outcome of one entry in one transaction.
///
/// For an entry that was sent, `answer` is the hub's status for it: `None`
/// (missing from the response), `Rejected` and `Stale` leave everything as
/// it is (`stale` means the hub did not apply the item); `stored`,
/// `unchanged` and `removed` apply the outcome. `Nothing` is applied whatever
/// `answer` is, `Defer` never. The outbox row is deleted only while it still
/// has the `seq` that was read, so an entry marked again meanwhile stays.
///
/// This form takes every id an acknowledged upsert listed for removed (or
/// kept for an item of its own, when it was `unsettled`). The push uses
/// [`settle_with`], which also hears which of them the hub did not remove.
pub fn settle(
    store: &SqliteStore,
    p: &Pending,
    r: &Resolution,
    answer: Option<PushStatus>,
) -> ReinResult<()> {
    settle_with(store, p, r, answer, &[]).map(|_| ())
}

/// [`settle`] with what the hub said about the ids an upsert asked it to
/// remove: `not_removed` are the ids its answer named as not removed
/// (`PushResult::not_removed`). The hub stored the upsert and kept such an
/// id, because the upsert's `rev` was not above the last one the hub
/// applied for the id. A replaced id named there is not taken for removed:
/// its `hub_sent` row says [`MAYBE_HASH`] (it stays that, or becomes it),
/// and its outbox row is marked dirty with a fresh `seq`, created when
/// missing. Ids in `not_removed` that the upsert did not list are ignored,
/// and so is all of it for anything but an acknowledged upsert.
///
/// Returns the ids it re-marked in this way, each once. The push sends
/// each of them a `withdraw` of its own before it ends, without the defer
/// rule ([`resolve_undeferred`]): the hub's `stale` answer to that raises
/// the counter to the `rev` the hub has for the id, which no upsert of the
/// survivor would ever learn.
pub fn settle_with(
    store: &SqliteStore,
    p: &Pending,
    r: &Resolution,
    answer: Option<PushStatus>,
    not_removed: &[String],
) -> ReinResult<Vec<String>> {
    let accepted = matches!(
        answer,
        Some(PushStatus::Stored | PushStatus::Unchanged | PushStatus::Removed)
    );
    match r {
        Resolution::Defer => return Ok(Vec::new()),
        Resolution::Nothing => {}
        Resolution::Upsert { .. } | Resolution::Withdraw { .. } | Resolution::Forget { .. } => {
            if !accepted {
                return Ok(Vec::new());
            }
        }
    }
    let conn = store.conn();
    let id = p.memory_id.as_str();
    in_transaction(conn, || {
        let mut kept: Vec<String> = Vec::new();
        match r {
            Resolution::Upsert {
                hash,
                replaced,
                unsettled,
                ..
            } => {
                conn.execute(
                    "INSERT INTO hub_sent (memory_id, content_hash, sent_at)
                     VALUES (?1, ?2, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                     ON CONFLICT(memory_id) DO UPDATE SET
                         content_hash = excluded.content_hash, sent_at = excluded.sent_at",
                    rusqlite::params![id, hash],
                )?;
                for old in replaced {
                    if not_removed.contains(old) {
                        // The hub kept it. Whatever the row says by now,
                        // the hub may hold the id.
                        conn.execute(
                            "INSERT INTO hub_sent (memory_id, content_hash, sent_at)
                             VALUES (?1, ?2, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                             ON CONFLICT(memory_id) DO UPDATE
                                SET content_hash = excluded.content_hash",
                            rusqlite::params![old, MAYBE_HASH],
                        )?;
                        mark_dirty(conn, old)?;
                        if !kept.contains(old) {
                            kept.push(old.clone());
                        }
                    } else if unsettled.contains(old) {
                        // An item for `old` itself went unanswered before
                        // and may still be on its way. The hub dropped the
                        // id through this item's `supersedes`, but only an
                        // item for `old` itself carries a `rev` the late
                        // one cannot pass: keep the record and let its own
                        // entry send that.
                        keep_entry(conn, old)?;
                    } else {
                        mark_removed(conn, old)?;
                    }
                }
            }
            Resolution::Withdraw { .. } => mark_removed(conn, id)?,
            Resolution::Forget { .. } => {
                conn.execute(
                    "DELETE FROM hub_sent WHERE memory_id = ?1",
                    rusqlite::params![id],
                )?;
            }
            Resolution::Nothing | Resolution::Defer => {}
        }
        delete_settled(conn, p, matches!(r, Resolution::Nothing))?;
        Ok(kept)
    })
}

#[cfg(test)]
thread_local! {
    /// When a test sets it: settling the outbox row of this memory id
    /// fails on this thread ([`delete_settled`]), every time. Nothing in
    /// SQLite makes one row's delete fail and the next one's succeed, so
    /// this is the only way to see what a push does then.
    pub(crate) static FAIL_SETTLE_OF: std::cell::RefCell<Option<String>> =
        const { std::cell::RefCell::new(None) };
}

/// Deletes `p`'s outbox row if it still has the `seq` that was read. With
/// `needed_nothing` (the entry resolved to [`Resolution::Nothing`]) a
/// tombstone whose memory row is gone goes with it: it has no use any
/// more. It is kept when the entry was marked again meanwhile: that mark
/// may be a forget, which needs the tombstone to be sent. Runs on the
/// caller's connection, inside the caller's transaction.
fn delete_settled(conn: &Connection, p: &Pending, needed_nothing: bool) -> rusqlite::Result<()> {
    #[cfg(test)]
    if FAIL_SETTLE_OF.with(|id| id.borrow().as_deref() == Some(p.memory_id.as_str())) {
        return Err(rusqlite::Error::InvalidQuery);
    }
    let deleted = conn.execute(
        "DELETE FROM hub_outbox WHERE memory_id = ?1 AND seq = ?2",
        rusqlite::params![p.memory_id, p.seq],
    )?;
    if deleted > 0 && needed_nothing {
        conn.execute(
            "DELETE FROM hub_sent
              WHERE memory_id = ?1 AND content_hash = ''
                AND NOT EXISTS (SELECT 1 FROM memories WHERE id = ?1)",
            rusqlite::params![p.memory_id],
        )?;
    }
    Ok(())
}

/// Settles entries that resolved to [`Resolution::Nothing`], all of them in
/// one transaction: what [`settle`] does for each, without a write
/// transaction per row. Each row is still deleted by the `(memory_id,
/// seq)` that was read, so one marked again since stays. The push settles
/// the rows of one page this way: after a reconciliation nearly every row
/// is one of these. No rows, no transaction.
///
/// Returns the rows that could not be settled; normally none. When the one
/// transaction fails, it is rolled back and each row is settled in a
/// transaction of its own, so that a row whose settling fails every time
/// cannot keep the rows of its page, and with them every page behind it,
/// in the queue for good. The rows that fail then are returned, and the
/// caller moves them to the tail. Their errors are dropped: the text can
/// quote what is stored.
///
/// A failure that says the database is held by another connection
/// ([`is_contention`]) is returned as the error it is, at once: it is not
/// about any row, and trying each row would wait out the busy timeout for
/// every one of them.
pub fn settle_nothing<'a>(
    store: &SqliteStore,
    rows: &'a [Pending],
) -> ReinResult<Vec<&'a Pending>> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let conn = store.conn();
    let together = in_transaction(conn, || {
        for p in rows {
            delete_settled(conn, p, true)?;
        }
        Ok(())
    });
    match together {
        Ok(()) => return Ok(Vec::new()),
        Err(error) if is_contention(&error) => return Err(error),
        Err(_) => {}
    }
    let mut failed = Vec::new();
    for p in rows {
        match in_transaction(conn, || Ok(delete_settled(conn, p, true)?)) {
            Ok(()) => {}
            Err(error) if is_contention(&error) => return Err(error),
            Err(_) => failed.push(p),
        }
    }
    Ok(failed)
}

/// Whether a write failed because another connection holds the database:
/// SQLite's `BUSY` or `LOCKED`. That says nothing about the rows.
fn is_contention(error: &crate::types::error::ReinError) -> bool {
    matches!(
        error,
        crate::types::error::ReinError::Database(rusqlite::Error::SqliteFailure(failure, _))
            if matches!(
                failure.code,
                rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked
            )
    )
}

/// Moves an entry that could not be settled (rejected, stale, unanswered,
/// or not resolvable because a read or a draw failed) to the tail: a fresh `seq`, if it still has the one
/// that was read.
pub fn reseq(store: &SqliteStore, p: &Pending) -> ReinResult<()> {
    store.conn().execute(
        "UPDATE hub_outbox
            SET seq = COALESCE((SELECT MAX(seq) FROM hub_outbox), 0) + 1
          WHERE memory_id = ?1 AND seq = ?2",
        rusqlite::params![p.memory_id, p.seq],
    )?;
    Ok(())
}

/// Keywords as sent and hashed: sorted, without the `agent:` ones (the
/// contributors carry that information).
fn wire_keywords(stored: &str) -> Vec<String> {
    let mut keywords = parse_ids(stored);
    keywords.retain(|keyword| !keyword.starts_with("agent:"));
    keywords.sort();
    keywords
}

/// SHA-256 hex over the canonical JSON array `[topic, summary, content,
/// keywords, importance, layer, contributors as [agent, project, origin]]`.
/// The caller passes keywords and contributors already sorted.
fn item_hash(
    row: &Row,
    content: &str,
    keywords: &[String],
    contributors: &[WireContributor],
) -> String {
    let people: Vec<[&str; 3]> = contributors
        .iter()
        .map(|c| [c.agent.as_str(), c.project.as_str(), c.origin.as_str()])
        .collect();
    let canonical = serde_json::json!([
        row.topic,
        row.summary,
        content,
        keywords,
        row.importance,
        row.layer,
        people
    ]);
    crate::extract::triples::content_hash_hex(&canonical.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub::tests::{memory, who};
    use crate::store::provenance::{Provenance, ProvenanceOrigin};
    use crate::types::traits::MemoryStore;
    use crate::types::*;
    use rusqlite::Connection;
    use serde_json::{json, Value};

    fn enabled_store() -> SqliteStore {
        let store = SqliteStore::in_memory().unwrap();
        state::set(store.conn(), state::KEY_ENABLED, "1").unwrap();
        state::set(store.conn(), state::KEY_EVER_ENABLED, "1").unwrap();
        store
    }

    /// A body that panics must not leave its transaction open on the
    /// connection: the next statement would run inside it, and nothing
    /// would ever commit.
    #[test]
    fn a_body_that_panics_leaves_no_transaction_behind() {
        let store = enabled_store();
        let conn = store.conn();
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            in_transaction(conn, || -> ReinResult<()> {
                state::set(conn, "panic_probe", "written")?;
                panic!("the body gives up");
            })
        }));
        assert!(unwound.is_err(), "the panic passes through");
        assert!(conn.is_autocommit(), "the transaction was rolled back");
        assert_eq!(state::get(conn, "panic_probe").unwrap(), None);

        // As a savepoint in the caller's transaction: only the savepoint
        // goes, the caller's transaction and its earlier writes stay.
        conn.execute_batch("BEGIN IMMEDIATE").unwrap();
        state::set(conn, "outer_probe", "kept").unwrap();
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            in_transaction(conn, || -> ReinResult<()> {
                state::set(conn, "panic_probe", "written")?;
                panic!("the body gives up");
            })
        }));
        assert!(unwound.is_err());
        assert!(!conn.is_autocommit(), "the caller's transaction stays open");
        assert_eq!(state::get(conn, "panic_probe").unwrap(), None);
        conn.execute_batch("COMMIT").expect("no savepoint is left");
        assert_eq!(
            state::get(conn, "outer_probe").unwrap().as_deref(),
            Some("kept")
        );

        // An error still rolls back and is returned, as before.
        let failed = in_transaction(conn, || -> ReinResult<()> {
            state::set(conn, "panic_probe", "written")?;
            Err(crate::types::error::ReinError::Config("refused".into()))
        });
        assert!(failed.is_err());
        assert!(conn.is_autocommit());
        assert_eq!(state::get(conn, "panic_probe").unwrap(), None);
        // And the connection is usable.
        in_transaction(conn, || state::set(conn, "panic_probe", "now")).unwrap();
        assert_eq!(
            state::get(conn, "panic_probe").unwrap().as_deref(),
            Some("now")
        );
    }

    /// A `supersedes` value that is not text must not make a note vanish:
    /// it reads as an empty list, and the note overwrites it with a valid
    /// array naming the replaced id.
    #[test]
    fn a_note_on_a_row_whose_supersedes_is_not_text_is_still_recorded() {
        for damaged in [
            rusqlite::types::Value::Blob(vec![0x5b, 0x00, 0xff, 0x5d]),
            rusqlite::types::Value::Integer(7),
            rusqlite::types::Value::Real(1.5),
            rusqlite::types::Value::Text("not json".into()),
            rusqlite::types::Value::Text("{\"a\":1}".into()),
        ] {
            let store = enabled_store();
            let conn = store.conn();
            let old = ltm(&store, "old");
            set_sent(&store, &old, "h");
            let survivor = stm(&store, "new");
            mark_dirty(conn, &survivor).unwrap();
            conn.execute(
                "UPDATE hub_outbox SET supersedes = ?2 WHERE memory_id = ?1",
                rusqlite::params![survivor, damaged],
            )
            .unwrap();
            // What the supersede paths do: the note, then the write.
            note_superseded(conn, &old, &survivor);
            let row = entry(&store, &survivor);
            assert!(!row.supersedes_unreadable, "{damaged:?}");
            assert_eq!(row.supersedes, [old.clone()], "{damaged:?}");

            // The same for a resurrection note.
            let victim = ltm(&store, "victim");
            set_sent(&store, &victim, "h");
            conn.execute(
                "UPDATE hub_outbox SET supersedes = ?2 WHERE memory_id = ?1",
                rusqlite::params![survivor, damaged],
            )
            .unwrap();
            note_resurrected(conn, &victim, &survivor);
            assert_eq!(entry(&store, &survivor).supersedes, [victim], "{damaged:?}");
        }
    }

    // ── one reading of `supersedes` ─────────────────────────────────────

    /// A note on a row whose list holds something that is not a string
    /// keeps the ids that are there.
    #[test]
    fn a_note_on_a_mixed_array_keeps_the_ids_it_holds() {
        let store = enabled_store();
        let conn = store.conn();
        let old = ltm(&store, "old");
        set_sent(&store, &old, "h");
        let survivor = stm(&store, "new");
        mark_dirty(conn, &survivor).unwrap();
        conn.execute(
            "UPDATE hub_outbox SET supersedes = '[\"a\", 7, null, {\"b\": 1}]' WHERE memory_id = ?1",
            rusqlite::params![survivor],
        )
        .unwrap();
        note_superseded(conn, &old, &survivor);
        let row = entry(&store, &survivor);
        assert!(!row.supersedes_unreadable);
        assert_eq!(row.supersedes, ["a".to_string(), old]);
    }

    #[test]
    fn supersedes_is_read_element_by_element() {
        use rusqlite::types::ValueRef as Stored;
        let text = |json: &'static str| Stored::Text(json.as_bytes());
        let ids = |list: &[&str]| Some(list.iter().map(|id| id.to_string()).collect::<Vec<_>>());
        assert_eq!(read_supersedes(text("[]")), ids(&[]));
        assert_eq!(read_supersedes(text("[\"a\", \"b\"]")), ids(&["a", "b"]));
        assert_eq!(read_supersedes(text("[\"a\", 7]")), ids(&["a"]));
        assert_eq!(
            read_supersedes(text(
                "[null, \"a\", [\"n\"], {\"k\": \"v\"}, \"b\", 1.5, true]"
            )),
            ids(&["a", "b"])
        );
        assert_eq!(read_supersedes(text("[1, 2]")), ids(&[]));
        for no_array in ["\"x\"", "null", "7", "{\"a\": 1}", "not json", "", "[\"a\""] {
            assert_eq!(read_supersedes(text(no_array)), None, "{no_array:?}");
        }
        // An array the parser refuses as a whole lists nothing, not even
        // the strings it holds.
        for refused in ["[\"a\", \"\\ud800\"]", "[\"a\", 1e999]"] {
            assert_eq!(read_supersedes(text(refused)), None, "{refused:?}");
        }
        assert_eq!(read_supersedes(Stored::Text(b"[\"\xff\"]")), None);
        assert_eq!(read_supersedes(Stored::Blob(b"[\"a\"]")), None);
        assert_eq!(read_supersedes(Stored::Integer(7)), None);
        assert_eq!(read_supersedes(Stored::Real(1.5)), None);
        assert_eq!(read_supersedes(Stored::Null), None);
    }

    // ── the repair sweep ────────────────────────────────────────────────

    /// Seeds `rows` held ids, every other one with an outbox row, sweeps,
    /// and returns how many statements the marking ran.
    fn statements_of_a_sweep(rows: usize) -> usize {
        let store = enabled_store();
        let conn = store.conn();
        conn.execute(
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < ?1)
             INSERT INTO hub_sent (memory_id, content_hash, sent_at)
             SELECT printf('held-%05d', i), 'h', 't' FROM n",
            rusqlite::params![rows as i64],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO hub_outbox (memory_id, seq, forgotten, enqueued_at)
             SELECT memory_id, rowid, 1, 't' FROM hub_sent WHERE rowid % 2 = 0",
            [],
        )
        .unwrap();
        set_sent(&store, "maybe", MAYBE_HASH);
        set_sent(&store, "tombstone", "");
        let top = max_seq(&store).unwrap();

        let before = MARK_STATEMENTS.with(std::cell::Cell::get);
        let swept = in_transaction(conn, || Ok(mark_held_as_maybe(conn)?)).unwrap();
        let statements = MARK_STATEMENTS.with(std::cell::Cell::get) - before;

        assert_eq!(swept, rows);
        let count = |sql: &str| -> i64 { conn.query_row(sql, [], |row| row.get(0)).unwrap() };
        assert_eq!(
            count("SELECT COUNT(*) FROM hub_sent WHERE content_hash = '?'"),
            rows as i64 + 1,
            "every held id, and the one that was maybe held already"
        );
        assert_eq!(
            count("SELECT COUNT(*) FROM hub_sent WHERE content_hash = ''"),
            1
        );
        assert_eq!(outbox_len(&store), rows as i64, "the swept ids, no other");
        assert_eq!(
            count(
                "SELECT COUNT(*) FROM hub_outbox o JOIN hub_sent s USING (memory_id)
                  WHERE s.memory_id LIKE 'held-%'"
            ),
            rows as i64
        );
        let lowest: i64 = conn
            .query_row("SELECT MIN(seq) FROM hub_outbox", [], |row| row.get(0))
            .unwrap();
        assert!(lowest > top, "every swept id is above what was there");
        assert_eq!(
            count("SELECT COUNT(*) FROM hub_outbox WHERE forgotten = 1"),
            rows as i64 / 2,
            "a row that was there keeps what it said"
        );
        statements
    }

    #[test]
    fn the_repair_sweep_runs_a_fixed_number_of_statements() {
        let few = statements_of_a_sweep(20);
        let many = statements_of_a_sweep(5_000);
        assert_eq!(few, many, "not proportional to the ids held");
        assert!(many <= 4, "{many}");
    }

    /// Whatever other rows hold in `supersedes`, the question whether a
    /// live row lists an id is answered and never fails; only JSON arrays
    /// are looked into, and only their text elements count.
    #[test]
    fn rows_with_a_damaged_supersedes_never_fail_the_listing() {
        let store = enabled_store();
        let conn = store.conn();
        let old = ltm(&store, "old");
        set_sent(&store, &old, "h");
        let tip = stm(&store, "tip");
        store.mark_superseded(&old, &tip).unwrap();
        let waiting = entry(&store, &old);
        assert_eq!(kind(&resolve(&store, &waiting, false).unwrap()), "defer");

        let damaged: Vec<rusqlite::types::Value> = vec![
            rusqlite::types::Value::Blob(vec![0x5b, 0x00, 0xff, 0x5d]),
            rusqlite::types::Value::Blob(b"[\"x\"]".to_vec()),
            rusqlite::types::Value::Integer(7),
            rusqlite::types::Value::Real(1.5),
            rusqlite::types::Value::Text(String::new()),
            rusqlite::types::Value::Text("not json".into()),
            rusqlite::types::Value::Text("{\"a\":1}".into()),
            rusqlite::types::Value::Text("\"a string\"".into()),
            rusqlite::types::Value::Text("[1, null, [\"nested\"], {\"k\":\"v\"}]".into()),
        ];
        for (n, value) in damaged.iter().enumerate() {
            let other = ltm(&store, &format!("another live memory {n}"));
            conn.execute(
                "UPDATE hub_outbox SET supersedes = ?2 WHERE memory_id = ?1",
                rusqlite::params![other, value],
            )
            .unwrap();
            let resolved = resolve(&store, &waiting, false);
            assert!(resolved.is_ok(), "{value:?}");
            assert_eq!(kind(&resolved.unwrap()), "defer", "{value:?}");
        }
        // With the one readable listing gone, nothing lists the id.
        conn.execute(
            "UPDATE hub_outbox SET supersedes = ?2 WHERE memory_id = ?1",
            rusqlite::params![tip, damaged[0]],
        )
        .unwrap();
        assert_eq!(kind(&resolve(&store, &waiting, false).unwrap()), "withdraw");
        // A list with one odd element still names its text elements.
        conn.execute(
            "UPDATE hub_outbox SET supersedes = ?2 WHERE memory_id = ?1",
            rusqlite::params![tip, format!("[7, \"{old}\"]")],
        )
        .unwrap();
        assert_eq!(kind(&resolve(&store, &waiting, false).unwrap()), "defer");
    }

    fn ltm(store: &SqliteStore, text: &str) -> String {
        store.store(memory("t", text, MemoryLayer::LTM)).unwrap()
    }

    fn stm(store: &SqliteStore, text: &str) -> String {
        store.store(memory("t", text, MemoryLayer::STM)).unwrap()
    }

    /// `hub_sent.content_hash` for an id: `None` = unknown, `Some("")` =
    /// tombstone.
    fn sent(store: &SqliteStore, id: &str) -> Option<String> {
        store
            .conn()
            .query_row(
                "SELECT content_hash FROM hub_sent WHERE memory_id = ?1",
                rusqlite::params![id],
                |r| r.get(0),
            )
            .optional()
            .unwrap()
    }

    /// The value the `rev` counter holds: the last one drawn.
    fn current_rev(store: &SqliteStore) -> u64 {
        state::get(store.conn(), state::KEY_REV)
            .unwrap()
            .expect("a rev was drawn")
            .parse()
            .unwrap()
    }

    fn sent_rows(store: &SqliteStore) -> i64 {
        store
            .conn()
            .query_row("SELECT COUNT(*) FROM hub_sent", [], |r| r.get(0))
            .unwrap()
    }

    fn set_sent(store: &SqliteStore, id: &str, hash: &str) {
        store
            .conn()
            .execute(
                "INSERT INTO hub_sent (memory_id, content_hash, sent_at) VALUES (?1, ?2, 't')
                 ON CONFLICT(memory_id) DO UPDATE SET content_hash = excluded.content_hash",
                rusqlite::params![id, hash],
            )
            .unwrap();
    }

    /// `(memory_id, forgotten, supersedes)` of every outbox row, by id.
    fn outbox(store: &SqliteStore) -> Vec<(String, bool, Vec<String>)> {
        let mut rows: Vec<_> = pending(store, 10_000)
            .unwrap()
            .into_iter()
            .map(|p| (p.memory_id, p.forgotten, p.supersedes))
            .collect();
        rows.sort();
        rows
    }

    fn outbox_len(store: &SqliteStore) -> i64 {
        store
            .conn()
            .query_row("SELECT COUNT(*) FROM hub_outbox", [], |r| r.get(0))
            .unwrap()
    }

    fn seq_of(store: &SqliteStore, id: &str) -> Option<i64> {
        store
            .conn()
            .query_row(
                "SELECT seq FROM hub_outbox WHERE memory_id = ?1",
                rusqlite::params![id],
                |r| r.get(0),
            )
            .optional()
            .unwrap()
    }

    /// Put a row straight into the outbox, replacing any there.
    fn queue(store: &SqliteStore, id: &str, forgotten: bool, supersedes: &[&str]) -> Pending {
        let conn = store.conn();
        conn.execute(
            "DELETE FROM hub_outbox WHERE memory_id = ?1",
            rusqlite::params![id],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO hub_outbox (memory_id, seq, forgotten, supersedes, enqueued_at)
             VALUES (?1, COALESCE((SELECT MAX(seq) FROM hub_outbox), 0) + 1, ?2, ?3, 't')",
            rusqlite::params![id, forgotten, serde_json::to_string(supersedes).unwrap()],
        )
        .unwrap();
        entry(store, id)
    }

    fn entry(store: &SqliteStore, id: &str) -> Pending {
        pending(store, 10_000)
            .unwrap()
            .into_iter()
            .find(|p| p.memory_id == id)
            .unwrap_or_else(|| panic!("no outbox row for {id}"))
    }

    /// The item a resolution sends, as JSON; `None` when it sends nothing.
    fn item_json(id: &str, r: &Resolution) -> Option<Value> {
        match r {
            Resolution::Upsert { item, .. } => Some(serde_json::to_value(&**item).unwrap()),
            Resolution::Withdraw { rev } => {
                Some(json!({"op": "withdraw", "origin_id": id, "rev": rev}))
            }
            Resolution::Forget { rev } => {
                Some(json!({"op": "forget", "origin_id": id, "rev": rev}))
            }
            Resolution::Nothing | Resolution::Defer => None,
        }
    }

    fn kind(r: &Resolution) -> &'static str {
        match r {
            Resolution::Upsert { .. } => "upsert",
            Resolution::Withdraw { .. } => "withdraw",
            Resolution::Forget { .. } => "forget",
            Resolution::Nothing => "nothing",
            Resolution::Defer => "defer",
        }
    }

    /// One push pass the way the push loop runs it: resolve everything that
    /// is pending, then settle each as if the hub accepted it.
    fn pass(store: &SqliteStore) -> Vec<Value> {
        let entries = pending(store, 10_000).unwrap();
        let resolved: Vec<Resolution> = entries
            .iter()
            .map(|p| resolve(store, p, true).unwrap())
            .collect();
        let mut items = Vec::new();
        for (p, r) in entries.iter().zip(&resolved) {
            let answer = match r {
                Resolution::Upsert { .. } => Some(PushStatus::Stored),
                Resolution::Withdraw { .. } | Resolution::Forget { .. } => {
                    Some(PushStatus::Removed)
                }
                Resolution::Nothing | Resolution::Defer => None,
            };
            items.extend(item_json(&p.memory_id, r));
            settle(store, p, r, answer).unwrap();
        }
        items
    }

    /// Push passes until the outbox is empty. A row that never leaves fails
    /// the test instead of hanging it.
    fn drain(store: &SqliteStore) -> Vec<Value> {
        let mut items = Vec::new();
        for _ in 0..6 {
            if outbox_len(store) == 0 {
                return items;
            }
            items.extend(pass(store));
        }
        assert_eq!(outbox_len(store), 0, "outbox did not drain: {items:?}");
        items
    }

    fn op(item: &Value) -> &str {
        item["op"].as_str().unwrap()
    }

    fn ids(item: &Value, field: &str) -> Vec<String> {
        item[field]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect()
    }

    fn set_content(store: &SqliteStore, id: &str, text: &str) {
        let mut m = store.get(id).unwrap();
        m.content = text.to_string();
        store.update(&m).unwrap();
    }

    /// The state the adaptive pipeline's cold strip leaves: the full text in
    /// `cold_archive`, `memories.content` cut down to the summary.
    fn cold_strip(store: &SqliteStore, id: &str) {
        let conn = store.conn();
        conn.execute(
            "INSERT OR IGNORE INTO cold_archive (memory_id, content, archived_at)
             SELECT id, content, strftime('%Y-%m-%dT%H:%M:%fZ','now') FROM memories WHERE id = ?1",
            rusqlite::params![id],
        )
        .unwrap();
        conn.execute(
            "UPDATE memories SET content = summary WHERE id = ?1",
            rusqlite::params![id],
        )
        .unwrap();
    }

    const LONG: &str = "a long body that is well past the fifty characters kept as the summary";

    /// [`pending_after`] behind an entry, as its readable rows.
    fn entries_after(
        store: &SqliteStore,
        after: Option<(i64, &str)>,
        max_seq: i64,
        limit: usize,
    ) -> ReinResult<Vec<Pending>> {
        let cursor: Option<Cursor> =
            after.map(|(seq, id)| (Cell::Integer(seq), Cell::Text(id.as_bytes().to_vec())));
        Ok(pending_after(store, cursor.as_ref(), max_seq, limit)?
            .into_iter()
            .filter_map(PendingRow::entry)
            .collect())
    }

    #[test]
    fn the_outbox_is_read_in_pages_up_to_a_bound() {
        let store = enabled_store();
        let conn = store.conn();
        assert_eq!(max_seq(&store).unwrap(), 0);
        assert_eq!(pending_count(&store).unwrap(), 0);
        // Two rows share a seq so that the id breaks the tie.
        for (id, seq) in [("a", 1), ("c", 2), ("b", 2), ("d", 5), ("e", 9)] {
            conn.execute(
                "INSERT INTO hub_outbox (memory_id, seq, forgotten, supersedes, enqueued_at)
                 VALUES (?1, ?2, ?3, '[\"x\"]', 't')",
                rusqlite::params![id, seq, id == "d"],
            )
            .unwrap();
        }
        assert_eq!(max_seq(&store).unwrap(), 9);
        assert_eq!(pending_count(&store).unwrap(), 5);
        let ids =
            |rows: Vec<Pending>| -> Vec<String> { rows.into_iter().map(|p| p.memory_id).collect() };
        let pending_after = entries_after;
        assert_eq!(
            ids(pending_after(&store, None, 9, 10).unwrap()),
            ["a", "b", "c", "d", "e"]
        );
        assert_eq!(
            ids(pending_after(&store, None, 5, 10).unwrap()),
            ["a", "b", "c", "d"],
            "rows above the bound are left out"
        );
        let first = pending_after(&store, None, 9, 2).unwrap();
        assert_eq!(first.len(), 2);
        let last = first.last().unwrap();
        assert_eq!((last.memory_id.as_str(), last.seq), ("b", 2));
        assert_eq!(
            ids(pending_after(&store, Some((2, "b")), 9, 2).unwrap()),
            ["c", "d"]
        );
        assert_eq!(
            ids(pending_after(&store, Some((5, "d")), 9, 2).unwrap()),
            ["e"]
        );
        assert!(pending_after(&store, Some((9, "e")), 9, 2)
            .unwrap()
            .is_empty());

        let d = pending_entry(&store, "d").unwrap().expect("row d");
        assert_eq!(d.seq, 5);
        assert!(d.forgotten);
        assert_eq!(d.supersedes, ["x"]);
        assert!(pending_entry(&store, "zz").unwrap().is_none());
    }

    // ── decision table, one test per row ────────────────────────────────

    #[test]
    fn row_not_live_held_and_listed_by_another_entry_defers() {
        let store = enabled_store();
        let old = ltm(&store, "old");
        let new = stm(&store, "new");
        store
            .conn()
            .execute(
                "UPDATE memories SET superseded_by = ?2 WHERE id = ?1",
                rusqlite::params![old, new],
            )
            .unwrap();
        set_sent(&store, &old, "h");
        queue(&store, &new, false, &[&old]);
        let p = queue(&store, &old, false, &[]);
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "defer");
        settle(&store, &p, &r, None).unwrap();
        assert_eq!(sent(&store, &old).as_deref(), Some("h"));
        assert_eq!(seq_of(&store, &old), Some(p.seq), "a deferred row stays");
        assert_eq!(state::get(store.conn(), state::KEY_REV).unwrap(), None);

        // A missing memory is not live either.
        set_sent(&store, "gone", "h");
        queue(&store, &new, false, &["gone"]);
        let p = queue(&store, "gone", false, &[]);
        assert_eq!(kind(&resolve(&store, &p, true).unwrap()), "defer");
        // A forgotten id is never deferred.
        let p = queue(&store, "gone", true, &[]);
        assert_eq!(kind(&resolve(&store, &p, false).unwrap()), "forget");
        set_sent(&store, "gone", "");
        assert_eq!(kind(&resolve(&store, &p, false).unwrap()), "forget");

        // Its own list does not count, nor does an id that merely contains it.
        set_sent(&store, "id-1", "h");
        queue(&store, &new, false, &["id-10", "xid-1"]);
        let p = queue(&store, "id-1", false, &["id-1"]);
        assert_eq!(kind(&resolve(&store, &p, true).unwrap()), "withdraw");
        // A list that is not JSON lists nothing.
        store
            .conn()
            .execute(
                "UPDATE hub_outbox SET supersedes = 'id-1' WHERE memory_id = ?1",
                rusqlite::params![new],
            )
            .unwrap();
        assert_eq!(kind(&resolve(&store, &p, true).unwrap()), "withdraw");
    }

    #[test]
    fn row_missing_held_and_forgotten_sends_forget() {
        let store = enabled_store();
        set_sent(&store, "gone", "h");
        let p = queue(&store, "gone", true, &[]);
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(
            item_json("gone", &r).unwrap(),
            json!({"op": "forget", "origin_id": "gone", "rev": current_rev(&store)})
        );
        settle(&store, &p, &r, Some(PushStatus::Removed)).unwrap();
        assert_eq!((sent_rows(&store), outbox_len(&store)), (0, 0));
    }

    #[test]
    fn row_missing_tombstone_and_forgotten_sends_forget() {
        let store = enabled_store();
        set_sent(&store, "gone", "");
        let p = queue(&store, "gone", true, &[]);
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "forget");
        settle(&store, &p, &r, Some(PushStatus::Removed)).unwrap();
        assert_eq!((sent_rows(&store), outbox_len(&store)), (0, 0));
    }

    #[test]
    fn row_missing_and_held_sends_withdraw() {
        let store = enabled_store();
        set_sent(&store, "gone", "h");
        let p = queue(&store, "gone", false, &[]);
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(
            item_json("gone", &r).unwrap(),
            json!({"op": "withdraw", "origin_id": "gone", "rev": current_rev(&store)})
        );
        settle(&store, &p, &r, Some(PushStatus::Removed)).unwrap();
        assert_eq!((sent_rows(&store), outbox_len(&store)), (0, 0));
    }

    #[test]
    fn row_missing_tombstone_not_forgotten_sends_nothing_and_drops_the_tombstone() {
        let store = enabled_store();
        set_sent(&store, "gone", "");
        let p = queue(&store, "gone", false, &[]);
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "nothing");
        settle(&store, &p, &r, None).unwrap();
        assert_eq!((sent_rows(&store), outbox_len(&store)), (0, 0));
        assert_eq!(state::get(store.conn(), state::KEY_REV).unwrap(), None);
    }

    #[test]
    fn row_missing_and_unknown_sends_nothing() {
        let store = enabled_store();
        // Forgotten or not: the hub never had it.
        for forgotten in [false, true] {
            let p = queue(&store, "gone", forgotten, &[]);
            let r = resolve(&store, &p, true).unwrap();
            assert_eq!(kind(&r), "nothing");
            settle(&store, &p, &r, None).unwrap();
            assert_eq!((sent_rows(&store), outbox_len(&store)), (0, 0));
        }
    }

    #[test]
    fn row_not_live_and_held_sends_withdraw_and_leaves_a_tombstone() {
        for sql in [
            "UPDATE memories SET superseded_by = 'other' WHERE id = ?1",
            "UPDATE memories SET status = 'deprecated' WHERE id = ?1",
        ] {
            let store = enabled_store();
            let id = ltm(&store, "text");
            store.conn().execute(sql, rusqlite::params![id]).unwrap();
            set_sent(&store, &id, "h");
            // Forgotten is only acted on once the row is gone.
            let p = queue(&store, &id, true, &[]);
            let r = resolve(&store, &p, true).unwrap();
            assert_eq!(kind(&r), "withdraw", "{sql}");
            settle(&store, &p, &r, Some(PushStatus::Removed)).unwrap();
            assert_eq!(sent(&store, &id).as_deref(), Some(""));
            assert_eq!(outbox_len(&store), 0);
        }
    }

    #[test]
    fn row_not_live_tombstone_or_unknown_sends_nothing() {
        for held in [Some(""), None] {
            let store = enabled_store();
            let id = ltm(&store, "text");
            store
                .conn()
                .execute(
                    "UPDATE memories SET superseded_by = 'other' WHERE id = ?1",
                    rusqlite::params![id],
                )
                .unwrap();
            if let Some(hash) = held {
                set_sent(&store, &id, hash);
            }
            let p = queue(&store, &id, false, &["x"]);
            let r = resolve(&store, &p, true).unwrap();
            assert_eq!(kind(&r), "nothing");
            settle(&store, &p, &r, None).unwrap();
            assert_eq!(sent(&store, &id).as_deref(), held, "hub_sent is left alone");
            assert_eq!(outbox_len(&store), 0);
        }
    }

    #[test]
    fn row_eligible_and_new_or_changed_sends_upsert_with_the_held_listed_ids() {
        let store = enabled_store();
        let id = stm(&store, "text");
        let held_here = ltm(&store, "replaced, row still here");
        let never_sent = stm(&store, "replaced, never sent");
        set_sent(&store, &held_here, "h1");
        set_sent(&store, "held-gone", "h2");
        set_sent(&store, "tomb-gone", "");
        let listed = [
            held_here.as_str(),
            "held-gone",
            never_sent.as_str(),
            "tomb-gone",
            id.as_str(),
        ];
        // Not held, short-term: eligible only through its list.
        let p = queue(&store, &id, false, &listed);
        let r = resolve(&store, &p, true).unwrap();
        let item = item_json(&id, &r).unwrap();
        assert_eq!(op(&item), "upsert");
        assert_eq!(item["origin_id"], json!(id));
        assert_eq!(item["rev"], json!(current_rev(&store)));
        assert_eq!(
            ids(&item, "supersedes"),
            vec![held_here.clone(), "held-gone".to_string()]
        );
        assert_eq!(item["layer"], json!("STM"));
        assert_eq!(item["importance"], json!("medium"));
        assert_eq!(item["source"], json!("manual"));
        assert_eq!(item["content"], json!("text"));
        let hash = item["content_hash"].as_str().unwrap().to_string();
        assert_eq!(hash.len(), 64);
        let Resolution::Upsert {
            hash: kept,
            replaced,
            ..
        } = &r
        else {
            panic!("upsert expected");
        };
        assert_eq!(kept, &hash);
        assert_eq!(replaced, &ids(&item, "supersedes"));

        settle(&store, &p, &r, Some(PushStatus::Stored)).unwrap();
        assert_eq!(sent(&store, &id), Some(hash));
        assert_eq!(sent(&store, &held_here).as_deref(), Some(""), "row exists");
        assert_eq!(sent(&store, "held-gone"), None, "row missing");
        assert_eq!(sent(&store, &never_sent), None, "never sent stays unknown");
        assert_eq!(sent(&store, "tomb-gone").as_deref(), Some(""));
        assert_eq!(seq_of(&store, &id), None);

        // Held with another hash: sent again.
        set_sent(&store, &id, "stale");
        let p = queue(&store, &id, false, &[]);
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "upsert");
        // A tombstoned long-term memory that is live again: sent again.
        let back = ltm(&store, "back");
        set_sent(&store, &back, "");
        let p = queue(&store, &back, false, &[]);
        assert_eq!(kind(&resolve(&store, &p, true).unwrap()), "upsert");
    }

    #[test]
    fn row_eligible_with_the_held_hash_sends_nothing() {
        let store = enabled_store();
        let id = ltm(&store, "text");
        assert_eq!(drain(&store).len(), 1);
        let hash = sent(&store, &id).unwrap();
        // Marked again without a hashed change (a first `update()` moves
        // `status` from active to updated).
        let m = store.get(&id).unwrap();
        store.update(&m).unwrap();
        let p = entry(&store, &id);
        let rev_before = state::get(store.conn(), state::KEY_REV).unwrap();
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "nothing");
        settle(&store, &p, &r, None).unwrap();
        assert_eq!(sent(&store, &id), Some(hash));
        assert_eq!(outbox_len(&store), 0);
        assert_eq!(
            state::get(store.conn(), state::KEY_REV).unwrap(),
            rev_before
        );
    }

    #[test]
    fn row_eligible_with_the_held_hash_and_a_held_listed_id_sends_upsert() {
        let store = enabled_store();
        let id = ltm(&store, "text");
        let old = ltm(&store, "old");
        assert_eq!(drain(&store).len(), 2);
        let hash = sent(&store, &id).unwrap();
        store
            .conn()
            .execute(
                "UPDATE memories SET superseded_by = ?2 WHERE id = ?1",
                rusqlite::params![old, id],
            )
            .unwrap();
        store.conn().execute("DELETE FROM hub_outbox", []).unwrap();

        // Listed ids the hub does not hold change nothing.
        set_sent(&store, "tomb", "");
        let p = queue(&store, &id, false, &["tomb", "never-sent"]);
        assert_eq!(kind(&resolve(&store, &p, true).unwrap()), "nothing");

        let p = queue(&store, &id, false, &["tomb", &old]);
        let r = resolve(&store, &p, true).unwrap();
        let item = item_json(&id, &r).unwrap();
        assert_eq!(op(&item), "upsert");
        assert_eq!(item["content_hash"], json!(hash));
        assert_eq!(ids(&item, "supersedes"), vec![old.clone()]);
        // The hub applies `supersedes` even when it answers `unchanged`.
        settle(&store, &p, &r, Some(PushStatus::Unchanged)).unwrap();
        assert_eq!(sent(&store, &id), Some(hash));
        assert_eq!(sent(&store, &old).as_deref(), Some(""));
        assert_eq!(outbox_len(&store), 0);
    }

    #[test]
    fn row_live_but_not_eligible_sends_nothing() {
        // Short-term, no `hub_sent` row, an empty list. (With a tombstone
        // it is eligible: see "live again" below.)
        let store = enabled_store();
        let id = stm(&store, "text");
        let p = entry(&store, &id);
        assert!(p.supersedes.is_empty());
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "nothing");
        settle(&store, &p, &r, None).unwrap();
        assert_eq!(sent(&store, &id), None);
        assert_eq!(outbox_len(&store), 0);
    }

    // ── live again ──────────────────────────────────────────────────────

    fn set_status(store: &SqliteStore, id: &str, status: MemoryStatus) {
        let mut m = store.get(id).unwrap();
        m.status = status;
        store.update(&m).unwrap();
    }

    /// X (long-term), replaced by P (short-term), replaced by T
    /// (short-term), each uploaded in turn; then T is deprecated and
    /// withdrawn. All three end as tombstones and nothing is pending.
    fn chain_with_a_withdrawn_tip(store: &SqliteStore) -> (String, String, String) {
        let x = ltm(store, "x");
        drain(store);
        let p = stm(store, "p");
        store.mark_superseded(&x, &p).unwrap();
        drain(store);
        let t = stm(store, "t");
        store.mark_superseded(&p, &t).unwrap();
        let items = drain(store);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["origin_id"], t.as_str());
        assert_eq!(ids(&items[0], "supersedes"), vec![p.clone()]);
        set_status(store, &t, MemoryStatus::Deprecated);
        let items = drain(store);
        assert_eq!(items.len(), 1);
        assert_eq!(
            (op(&items[0]), items[0]["origin_id"].as_str()),
            ("withdraw", Some(t.as_str()))
        );
        for id in [&x, &p, &t] {
            assert_eq!(sent(store, id).as_deref(), Some(""), "a tombstone");
        }
        assert_eq!(outbox_len(store), 0);
        (x, p, t)
    }

    /// The upserts among `items`, by id.
    fn upserted(items: &[Value]) -> Vec<String> {
        items
            .iter()
            .filter(|item| op(item) == "upsert")
            .map(|item| item["origin_id"].as_str().unwrap().to_string())
            .collect()
    }

    /// A memory the hub held once and that is live again goes back: the
    /// withdrawn tip of a chain is deleted, pruned or forgotten, and its
    /// predecessor, a short-term memory with a tombstone and an empty list,
    /// is uploaded.
    #[test]
    fn a_tombstoned_predecessor_that_is_live_again_is_uploaded() {
        type Remove = fn(&SqliteStore, &str);
        let removals: [(&str, Remove); 3] = [
            ("delete", |store, t| store.delete(t).unwrap()),
            ("prune", |store, t| {
                store
                    .conn()
                    .execute(
                        "UPDATE memories SET strength = 0.01 WHERE id = ?1",
                        rusqlite::params![t],
                    )
                    .unwrap();
                assert_eq!(store.prune_memories_only(0.5, false).unwrap(), 1);
            }),
            ("forget", |store, t| store.delete_forgetting(t).unwrap()),
        ];
        for (how, remove) in removals {
            // Two things make P eligible, and each is enough alone: the
            // note that it takes the tip's place, and its own tombstone.
            // Without the note (`noted` false: the list is emptied again)
            // only the tombstone is left.
            for noted in [true, false] {
                let store = enabled_store();
                let (x, p, t) = chain_with_a_withdrawn_tip(&store);
                remove(&store, &t);
                let now = store.get(&p).unwrap();
                assert!(now.superseded_by.is_none(), "{how}: P is live again");
                assert_eq!(now.layer, MemoryLayer::STM);
                // The tip's tombstone counts: its place is noted on P.
                assert_eq!(entry(&store, &p).supersedes, vec![t.clone()], "{how}");
                if !noted {
                    set_supersedes_sql(&store, &p, "'[]'");
                    assert_eq!(sent(&store, &p).as_deref(), Some(""), "a tombstone");
                }

                let items = drain(&store);
                assert_eq!(upserted(&items), [p.clone()], "{how} {noted}: {items:?}");
                assert!(sent(&store, &p).is_some_and(|hash| hash.len() == 64));
                assert_eq!(sent(&store, &x).as_deref(), Some(""), "{how}");
                let forgets = items.iter().filter(|item| op(item) == "forget").count();
                assert_eq!(forgets, usize::from(how == "forget"), "{how}");
            }
        }
    }

    /// The same with the switch off while the tip is deleted: no trigger
    /// marks the predecessor. The note, which does not depend on the
    /// switch, does; and without the note a reconciliation finds it
    /// because it marks every id in `hub_sent`.
    #[test]
    fn a_tombstoned_predecessor_resurrected_while_disabled_is_found_on_enable() {
        let store = enabled_store();
        let (x, p, t) = chain_with_a_withdrawn_tip(&store);
        // Without the long-term memory at the start of the chain, enable
        // has no superseded long-term memory to find the predecessor by.
        store.delete(&x).unwrap();
        assert!(drain(&store).is_empty());
        state::set(store.conn(), state::KEY_ENABLED, "0").unwrap();
        store.delete(&t).unwrap();
        assert_eq!(entry(&store, &p).supersedes, vec![t.clone()], "noted");
        // As if the note had not been recorded: nothing marks P.
        store
            .conn()
            .execute(
                "DELETE FROM hub_outbox WHERE memory_id = ?1",
                rusqlite::params![p],
            )
            .unwrap();
        state::set(store.conn(), state::KEY_ENABLED, "1").unwrap();
        mark_for_reconciliation(&store).unwrap();
        assert_eq!(upserted(&drain(&store)), [p]);
    }

    /// A short-term successor that was uploaded, deprecated (withdrawn) and
    /// made active again is uploaded again.
    #[test]
    fn a_withdrawn_short_term_memory_made_active_again_is_uploaded() {
        let store = enabled_store();
        let old = ltm(&store, "old");
        drain(&store);
        let successor = stm(&store, "successor");
        store.mark_superseded(&old, &successor).unwrap();
        assert_eq!(upserted(&drain(&store)), [successor.clone()]);
        set_status(&store, &successor, MemoryStatus::Deprecated);
        let items = drain(&store);
        assert_eq!(items.len(), 1);
        assert_eq!(op(&items[0]), "withdraw");
        assert_eq!(sent(&store, &successor).as_deref(), Some(""));

        set_status(&store, &successor, MemoryStatus::Active);
        assert!(entry(&store, &successor).supersedes.is_empty());
        assert_eq!(upserted(&drain(&store)), [successor.clone()]);
        assert!(sent(&store, &successor).is_some_and(|hash| hash.len() == 64));
    }

    /// X (long-term, held) is replaced by P (short-term) and P by T before
    /// anything was sent for P. T is uploaded, deprecated and withdrawn: its
    /// list is settled away and it is a tombstone. When T is then deleted,
    /// its tombstone still says that it stood for something at the hub, and
    /// P, live again, takes that place although it was never sent itself.
    #[test]
    fn a_never_sent_predecessor_takes_the_place_of_a_withdrawn_tip_that_is_deleted() {
        type Remove = fn(&SqliteStore, &str);
        let removals: [(&str, Remove); 3] = [
            ("delete", |store, t| store.delete(t).unwrap()),
            ("prune", |store, t| {
                store
                    .conn()
                    .execute(
                        "UPDATE memories SET strength = 0.01 WHERE id = ?1",
                        rusqlite::params![t],
                    )
                    .unwrap();
                assert_eq!(store.prune_memories_only(0.5, false).unwrap(), 1);
            }),
            ("forget", |store, t| store.delete_forgetting(t).unwrap()),
        ];
        for (how, remove) in removals {
            let store = enabled_store();
            let x = ltm(&store, "x");
            drain(&store);
            let p = stm(&store, "p");
            store.mark_superseded(&x, &p).unwrap();
            let t = stm(&store, "t");
            store.mark_superseded(&p, &t).unwrap();
            assert_eq!(upserted(&drain(&store)), [t.clone()]);
            assert_eq!(sent(&store, &p), None, "nothing was ever sent for P");
            set_status(&store, &t, MemoryStatus::Deprecated);
            let items = drain(&store);
            assert_eq!(items.len(), 1);
            assert_eq!(op(&items[0]), "withdraw");
            assert_eq!(sent(&store, &t).as_deref(), Some(""), "a tombstone");
            assert_eq!(outbox_len(&store), 0);

            remove(&store, &t);
            let now = store.get(&p).unwrap();
            assert!(now.superseded_by.is_none(), "{how}: P is live");
            assert_eq!(entry(&store, &p).supersedes, vec![t.clone()], "{how}");
            let items = drain(&store);
            assert_eq!(upserted(&items), [p.clone()], "{how}: {items:?}");
            assert!(sent(&store, &p).is_some_and(|hash| hash.len() == 64));
            assert_eq!(sent(&store, &t), None, "{how}: the tip's tombstone went");
        }
    }

    /// P was at the hub, was withdrawn and is live again (a tombstone, not
    /// sent again yet) when a short-term Q replaces it: Q takes P's place
    /// and is uploaded. Its upsert names what the hub still holds, which is
    /// not P.
    #[test]
    fn a_successor_of_a_live_tombstoned_memory_is_uploaded() {
        // P's own entry lists nothing: only its tombstone says it counts.
        let store = enabled_store();
        let x = ltm(&store, "x");
        drain(&store);
        let p = stm(&store, "p");
        store.mark_superseded(&x, &p).unwrap();
        assert_eq!(upserted(&drain(&store)), [p.clone()]);
        set_status(&store, &p, MemoryStatus::Deprecated);
        drain(&store);
        assert_eq!(sent(&store, &p).as_deref(), Some(""), "a tombstone");
        set_status(&store, &p, MemoryStatus::Active);
        assert!(entry(&store, &p).supersedes.is_empty());
        let q = stm(&store, "q");
        store.mark_superseded(&p, &q).unwrap();
        assert_eq!(entry(&store, &q).supersedes, vec![p.clone()]);
        let items = drain(&store);
        assert_eq!(upserted(&items), [q.clone()], "{items:?}");
        assert_eq!(items.len(), 1, "nothing is sent for P: {items:?}");
        assert!(
            ids(&items[0], "supersedes").is_empty(),
            "nothing is held: {items:?}"
        );
        assert!(sent(&store, &q).is_some_and(|hash| hash.len() == 64));
        assert_eq!(sent(&store, &p).as_deref(), Some(""));

        // P's entry lists a held memory H as well: Q's upsert names H, the
        // one id of the two the hub still holds.
        let store = enabled_store();
        let x = ltm(&store, "x");
        let h = ltm(&store, "h");
        drain(&store);
        let p = stm(&store, "p");
        store.mark_superseded(&x, &p).unwrap();
        drain(&store);
        set_status(&store, &p, MemoryStatus::Deprecated);
        drain(&store);
        set_status(&store, &p, MemoryStatus::Active);
        store.mark_superseded(&h, &p).unwrap();
        let q = stm(&store, "q");
        store.mark_superseded(&p, &q).unwrap();
        assert_eq!(entry(&store, &q).supersedes, vec![p.clone(), h.clone()]);
        let items = drain(&store);
        assert_eq!(upserted(&items), [q.clone()], "{items:?}");
        assert_eq!(ids(&items[0], "supersedes"), vec![h.clone()]);
        assert!(sent(&store, &q).is_some_and(|hash| hash.len() == 64));
        assert_eq!(sent(&store, &h).as_deref(), Some(""), "removed with Q");
    }

    /// A tombstone never equals a hash: a live memory with one is sent
    /// although its text is what the hub once held.
    #[test]
    fn a_live_memory_with_a_tombstone_is_sent_with_unchanged_text() {
        for layer in [MemoryLayer::STM, MemoryLayer::LTM] {
            let store = enabled_store();
            let id = store.store(memory("t", "text", layer)).unwrap();
            set_sent(&store, &id, "");
            let p = entry(&store, &id);
            assert!(p.supersedes.is_empty());
            let r = resolve(&store, &p, true).unwrap();
            assert_eq!(kind(&r), "upsert");
            settle(&store, &p, &r, Some(PushStatus::Stored)).unwrap();
            assert!(sent(&store, &id).is_some_and(|hash| hash.len() == 64));
            // And now it is held with that text: nothing more to say.
            let p = queue(&store, &id, false, &[]);
            assert_eq!(kind(&resolve(&store, &p, true).unwrap()), "nothing");
        }
    }

    // ── `supersedes` values that cannot be read ─────────────────────────

    /// SQL expressions for stored `supersedes` values that list nothing:
    /// not text, not valid text, not JSON, JSON of another type, or an
    /// array the parser refuses as a whole.
    fn unreadable_values() -> Vec<String> {
        vec![
            // A lone surrogate escape: SQLite's JSON functions unescape it
            // to bytes that are not UTF-8.
            "'[\"\\ud800\"]'".to_string(),
            "'[\"a\",\"\\ud800\"]'".to_string(),
            "CAST(x'ff' AS TEXT)".to_string(),
            "CAST(x'5b22ff225d' AS TEXT)".to_string(),
            "x'5b5d'".to_string(),
            "x'5b2261225d'".to_string(),
            "'{}'".to_string(),
            "'\"x\"'".to_string(),
            "'null'".to_string(),
            "7".to_string(),
            "'not json'".to_string(),
            format!("'{}\"deep\"{}'", "[".repeat(300), "]".repeat(300)),
        ]
    }

    fn set_supersedes_sql(store: &SqliteStore, id: &str, value: &str) {
        let changed = store
            .conn()
            .execute(
                &format!("UPDATE hub_outbox SET supersedes = {value} WHERE memory_id = ?1"),
                rusqlite::params![id],
            )
            .unwrap();
        assert_eq!(changed, 1);
    }

    /// `typeof` and hex of a stored `supersedes`.
    fn stored_supersedes(store: &SqliteStore, id: &str) -> (String, String) {
        store
            .conn()
            .query_row(
                "SELECT typeof(supersedes), hex(supersedes) FROM hub_outbox WHERE memory_id = ?1",
                rusqlite::params![id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap()
    }

    /// One row's value never fails the listing: the lists of the other
    /// rows are honoured, and a withdraw for an unrelated id resolves.
    #[test]
    fn no_stored_supersedes_value_fails_the_listing() {
        for value in unreadable_values() {
            let store = enabled_store();
            let conn = store.conn();
            let old = ltm(&store, "old");
            set_sent(&store, &old, "h");
            let tip = stm(&store, "tip");
            store.mark_superseded(&old, &tip).unwrap();
            let waiting = entry(&store, &old);
            set_sent(&store, "gone", "h");
            let unrelated = queue(&store, "gone", false, &[]);
            let odd = ltm(&store, "a live memory with an odd entry");
            set_supersedes_sql(&store, &odd, &value);
            let shown: String = value.chars().take(40).collect();

            let listed = listed_by_live_rows(conn);
            assert!(listed.is_ok(), "{shown}: {:?}", listed.err());
            let listed = listed.unwrap();
            assert_eq!(listed.len(), 1, "{shown}: {listed:?}");
            assert!(listed.contains(&old), "{shown}");
            let resolved = resolve(&store, &waiting, false);
            assert!(resolved.is_ok(), "{shown}");
            assert_eq!(kind(&resolved.unwrap()), "defer", "{shown}");
            let resolved = resolve(&store, &unrelated, true);
            assert!(resolved.is_ok(), "{shown}");
            assert_eq!(kind(&resolved.unwrap()), "withdraw", "{shown}");
        }
    }

    /// One row's value never fails the page it is on, nor the read of that
    /// row itself: it comes back with an empty list, flagged unreadable.
    #[test]
    fn no_stored_supersedes_value_fails_the_page() {
        for value in unreadable_values() {
            let store = enabled_store();
            let first = ltm(&store, "first");
            let odd = ltm(&store, "odd");
            let last = ltm(&store, "last");
            set_supersedes_sql(&store, &odd, &value);
            let shown: String = value.chars().take(40).collect();

            let page = entries_after(&store, None, max_seq(&store).unwrap(), 10);
            assert!(page.is_ok(), "{shown}: {:?}", page.err());
            let page = page.unwrap();
            let order: Vec<&str> = page.iter().map(|p| p.memory_id.as_str()).collect();
            assert_eq!(order, [first.as_str(), odd.as_str(), last.as_str()]);
            assert!(page[1].supersedes_unreadable, "{shown}");
            assert!(page[1].supersedes.is_empty(), "{shown}");
            assert!(!page[0].supersedes_unreadable && !page[2].supersedes_unreadable);
            for p in [&page[0], &page[2]] {
                assert_eq!(kind(&resolve(&store, p, false).unwrap()), "upsert");
            }
            let one = pending_entry(&store, &odd);
            assert!(one.is_ok(), "{shown}");
            assert!(one.unwrap().unwrap().supersedes_unreadable, "{shown}");
        }
    }

    /// A note on a row whose value cannot be read is still recorded, also
    /// when the value is text that is not UTF-8.
    #[test]
    fn a_note_on_a_row_whose_supersedes_is_not_valid_text_is_still_recorded() {
        for value in unreadable_values() {
            let store = enabled_store();
            let old = ltm(&store, "old");
            set_sent(&store, &old, "h");
            let survivor = stm(&store, "new");
            mark_dirty(store.conn(), &survivor).unwrap();
            set_supersedes_sql(&store, &survivor, &value);
            note_superseded(store.conn(), &old, &survivor);
            let shown: String = value.chars().take(40).collect();
            assert_eq!(entry(&store, &survivor).supersedes, [old], "{shown}");
        }
    }

    /// An unreadable value does not strand its row: it is read as an empty
    /// list, the memory is resolved like any other, and a push (not a dry
    /// run) writes `[]` in its place.
    #[test]
    fn an_unreadable_supersedes_is_read_as_empty_and_repaired() {
        for value in unreadable_values() {
            let store = enabled_store();
            let id = ltm(&store, "its entry is damaged");
            set_supersedes_sql(&store, &id, &value);
            let before = stored_supersedes(&store, &id);
            let shown: String = value.chars().take(40).collect();
            let p = pending_entry(&store, &id).unwrap().unwrap();

            // A dry run reads it the same way and writes nothing.
            let r = resolve(&store, &p, false);
            assert!(r.is_ok(), "{shown}");
            assert_eq!(kind(&r.unwrap()), "upsert", "{shown}");
            assert_eq!(stored_supersedes(&store, &id), before, "{shown}");

            let r = resolve(&store, &p, true);
            assert!(r.is_ok(), "{shown}");
            let r = r.unwrap();
            assert_eq!(kind(&r), "upsert", "{shown}");
            let item = item_json(&id, &r).unwrap();
            assert!(ids(&item, "supersedes").is_empty(), "{shown}");
            assert_eq!(
                stored_supersedes(&store, &id),
                ("text".to_string(), "5B5D".to_string()),
                "{shown}"
            );
            assert_eq!(seq_of(&store, &id), Some(p.seq), "the row is not moved");
        }
    }

    /// The repair writes only over a value that is still unreadable: a
    /// list a note wrote after the row was read stays.
    #[test]
    fn the_repair_leaves_a_list_written_since_the_row_was_read() {
        let store = enabled_store();
        let id = ltm(&store, "its entry is damaged");
        set_supersedes_sql(&store, &id, "'{}'");
        let p = pending_entry(&store, &id).unwrap().unwrap();
        let old = ltm(&store, "old");
        set_sent(&store, &old, "h");
        note_superseded(store.conn(), &old, &id);
        assert_eq!(kind(&resolve(&store, &p, true).unwrap()), "upsert");
        assert_eq!(entry(&store, &id).supersedes, [old]);

        // A readable list is never touched, whatever the flag says.
        let stale_flag = Pending {
            supersedes_unreadable: true,
            ..entry(&store, &id)
        };
        resolve(&store, &stale_flag, true).unwrap();
        assert_eq!(entry(&store, &id).supersedes.len(), 1);

        // And the repair is for the row as it was read: a row that was
        // marked again since (a new `seq`) is not written, although its
        // value is still unreadable. The walk that reads it next repairs
        // it.
        let other = ltm(&store, "marked again since it was read");
        set_supersedes_sql(&store, &other, "'{}'");
        let read = pending_entry(&store, &other).unwrap().unwrap();
        assert!(read.supersedes_unreadable);
        mark_dirty(store.conn(), &other).unwrap();
        let stored = stored_supersedes(&store, &other);
        resolve(&store, &read, true).unwrap();
        assert_eq!(stored_supersedes(&store, &other), stored, "left alone");
        let now = pending_entry(&store, &other).unwrap().unwrap();
        resolve(&store, &now, true).unwrap();
        assert_eq!(stored_supersedes(&store, &other).1, "5B5D", "repaired now");
    }

    /// A forget whose note cannot be written fails as a whole: the memory
    /// stays, so the hub is not sent a plain withdraw for it later. The
    /// error says that the hub outbox is the cause, names no memory, and is
    /// not a bare internal error. Whichever of the two tables the note
    /// needs is missing.
    #[test]
    fn a_forget_whose_note_cannot_be_written_fails_and_deletes_nothing() {
        let refused = |store: &SqliteStore, id: &str| {
            let error = store
                .delete_forgetting(id)
                .expect_err("the forget is refused");
            assert_eq!(error.kind(), OpsErrorKind::Conflict, "{error}");
            assert!(!matches!(error, ReinError::NotFound(_)));
            let text = error.to_string();
            assert!(text.contains("hub outbox"), "{text}");
            assert!(text.contains("nothing was forgotten"), "{text}");
            assert_eq!(text, format!("config error: {FORGET_NOTE_FAILED}"));
            assert!(!text.contains(id), "{text}");
            assert!(store.conn().is_autocommit(), "rolled back");
            assert!(store.get(id).is_ok(), "the memory is still there");
        };
        for missing in ["hub_outbox", "hub_sent"] {
            let store = enabled_store();
            let id = ltm(&store, "held");
            drain(&store);
            store
                .conn()
                .execute_batch(&format!("ALTER TABLE {missing} RENAME TO {missing}_away"))
                .unwrap();
            refused(&store, &id);
            // With the table back the same forget goes through, flagged.
            store
                .conn()
                .execute_batch(&format!("ALTER TABLE {missing}_away RENAME TO {missing}"))
                .unwrap();
            store.delete_forgetting(&id).unwrap();
            assert!(entry(&store, &id).forgotten, "{missing}");
        }

        // The other way to the write: an id the hub never had, with an
        // outbox row. The flag is written on that row, and when that write
        // fails the forget fails like the others.
        let store = enabled_store();
        let id = stm(&store, "never sent, waiting");
        queue(&store, &id, false, &[]);
        assert_eq!(sent(&store, &id), None);
        store
            .conn()
            .execute_batch(
                "CREATE TEMP TRIGGER refuse_flag BEFORE UPDATE ON hub_outbox
                 BEGIN SELECT RAISE(ABORT, 'refused'); END;",
            )
            .unwrap();
        refused(&store, &id);
        assert!(!entry(&store, &id).forgotten, "the row is as it was");
        store
            .conn()
            .execute_batch("DROP TRIGGER refuse_flag")
            .unwrap();
        store.delete_forgetting(&id).unwrap();
        assert!(entry(&store, &id).forgotten);
    }

    /// Without the hub ever enabled, or without its tables, the note is a
    /// no-op and cannot fail the delete.
    #[test]
    fn a_forget_on_a_database_that_never_enabled_the_hub_needs_no_hub_tables() {
        // Never enabled, and the table the note would read first is gone:
        // nothing is read but the one `hub_state` row. (`hub_outbox` and
        // `hub_state` cannot be taken away like this: the delete trigger
        // names them, see
        // `a_missing_hub_table_fails_writes_to_memories_as_observed`.)
        let store = SqliteStore::in_memory().unwrap();
        let id = ltm(&store, "text");
        store.conn().execute_batch("DROP TABLE hub_sent").unwrap();
        store.delete_forgetting(&id).unwrap();
        assert!(store.get(&id).is_err());

        // No hub tables at all.
        let store = SqliteStore::in_memory().unwrap();
        store
            .conn()
            .execute_batch(
                "DROP TRIGGER hub_outbox_memories_ai;
                 DROP TRIGGER hub_outbox_memories_au;
                 DROP TRIGGER hub_outbox_memories_ad;
                 DROP TRIGGER hub_outbox_provenance_ai;
                 DROP TABLE hub_outbox;
                 DROP TABLE hub_sent;
                 DROP TABLE hub_state;",
            )
            .unwrap();
        let id = ltm(&store, "text");
        store.delete_forgetting(&id).unwrap();
        assert!(store.get(&id).is_err());
    }

    #[test]
    fn an_unanswered_or_rejected_item_is_left_and_reseq_moves_it_to_the_tail() {
        let store = enabled_store();
        let first = ltm(&store, "first");
        let second = ltm(&store, "second");
        let p = entry(&store, &first);
        let r = resolve(&store, &p, true).unwrap();
        for answer in [None, Some(PushStatus::Rejected)] {
            settle(&store, &p, &r, answer).unwrap();
            assert_eq!(
                sent(&store, &first).as_deref(),
                Some(MAYBE_HASH),
                "resolved for sending: the hub may hold it"
            );
            assert_eq!(seq_of(&store, &first), Some(p.seq));
        }
        let order: Vec<String> = pending(&store, 10)
            .unwrap()
            .into_iter()
            .map(|p| p.memory_id)
            .collect();
        assert_eq!(order, vec![first.clone(), second.clone()]);
        reseq(&store, &p).unwrap();
        let order: Vec<String> = pending(&store, 10)
            .unwrap()
            .into_iter()
            .map(|p| p.memory_id)
            .collect();
        assert_eq!(order, vec![second, first.clone()]);
        // Only the row that was read moves.
        let moved = seq_of(&store, &first);
        reseq(&store, &p).unwrap();
        assert_eq!(seq_of(&store, &first), moved);
        assert_eq!(pending(&store, 1).unwrap().len(), 1, "limit applies");
        // `stale` settles nothing: the hub did not apply the item.
        let p = entry(&store, &first);
        let r = resolve(&store, &p, true).unwrap();
        settle(&store, &p, &r, Some(PushStatus::Stale)).unwrap();
        assert_eq!(sent(&store, &first).as_deref(), Some(MAYBE_HASH));
        assert_eq!(seq_of(&store, &first), Some(p.seq));
        // `unchanged` settles like `stored`.
        settle(&store, &p, &r, Some(PushStatus::Unchanged)).unwrap();
        assert!(sent(&store, &first).is_some_and(|h| h.len() == 64));
        assert_eq!(seq_of(&store, &first), None);
    }

    #[test]
    fn an_id_the_hub_may_hold_counts_as_held_in_every_row() {
        let store = enabled_store();
        // Missing: forget when flagged, withdraw otherwise.
        set_sent(&store, "gone", MAYBE_HASH);
        let p = queue(&store, "gone", true, &[]);
        assert_eq!(kind(&resolve(&store, &p, false).unwrap()), "forget");
        let p = queue(&store, "gone", false, &[]);
        assert_eq!(kind(&resolve(&store, &p, false).unwrap()), "withdraw");
        // Not live: withdraw; deferred while another entry lists it.
        let old = ltm(&store, "old");
        let new = stm(&store, "new");
        store
            .conn()
            .execute(
                "UPDATE memories SET superseded_by = ?2 WHERE id = ?1",
                rusqlite::params![old, new],
            )
            .unwrap();
        set_sent(&store, &old, MAYBE_HASH);
        let p = queue(&store, &old, false, &[]);
        assert_eq!(kind(&resolve(&store, &p, false).unwrap()), "withdraw");
        let lister = queue(&store, &new, false, &[&old]);
        assert_eq!(kind(&resolve(&store, &p, false).unwrap()), "defer");
        // Listed: it goes into the survivor's `supersedes`.
        let r = resolve(&store, &lister, true).unwrap();
        let item = item_json(&new, &r).unwrap();
        assert_eq!(ids(&item, "supersedes"), vec![old.clone()]);
        assert_eq!(sent(&store, &new).as_deref(), Some(MAYBE_HASH));
        // Acknowledged: the survivor gets its hash; the replaced id keeps
        // its record and its entry, which then sends a withdraw of its own.
        settle(&store, &lister, &r, Some(PushStatus::Stored)).unwrap();
        assert_eq!(
            sent(&store, &new),
            item["content_hash"].as_str().map(String::from)
        );
        assert_eq!(sent(&store, &old).as_deref(), Some(MAYBE_HASH));
        assert_eq!(seq_of(&store, &old), Some(p.seq), "its entry did not move");
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "withdraw");
        settle(&store, &p, &r, Some(PushStatus::Removed)).unwrap();
        assert_eq!(sent(&store, &old).as_deref(), Some(""));
        // A replaced id without an entry gets one.
        set_sent(&store, "stray", MAYBE_HASH);
        let lister = queue(&store, &new, false, &["stray"]);
        let r = resolve(&store, &lister, true).unwrap();
        settle(&store, &lister, &r, Some(PushStatus::Unchanged)).unwrap();
        assert!(seq_of(&store, "stray").is_some());
        assert_eq!(sent(&store, "stray").as_deref(), Some(MAYBE_HASH));

        // Live and short-term: eligible because the hub may hold it, and
        // sent whatever its text, since no hash equals the reserved value.
        let short = stm(&store, "short term");
        set_sent(&store, &short, MAYBE_HASH);
        let p = entry(&store, &short);
        assert_eq!(kind(&resolve(&store, &p, false).unwrap()), "upsert");
        // A dry resolve wrote nothing.
        let fresh = ltm(&store, "fresh");
        let p = entry(&store, &fresh);
        assert_eq!(kind(&resolve(&store, &p, false).unwrap()), "upsert");
        assert_eq!(sent(&store, &fresh), None);
        // The forget note sees it as held.
        store.conn().execute("DELETE FROM hub_outbox", []).unwrap();
        set_sent(&store, &fresh, MAYBE_HASH);
        note_forgotten(store.conn(), &fresh).unwrap();
        assert!(entry(&store, &fresh).forgotten);
    }

    // ── notes ───────────────────────────────────────────────────────────

    #[test]
    fn a_provenance_copy_that_adds_no_row_does_not_mark_the_target() {
        let store = enabled_store();
        let from = ltm(&store, "from");
        let to = ltm(&store, "to");
        store.record_provenance(&from, &who("codex")).unwrap();
        store.record_provenance(&to, &who("codex")).unwrap();
        store.conn().execute("DELETE FROM hub_outbox", []).unwrap();
        store.copy_provenance(&from, &to).unwrap();
        assert_eq!(outbox_len(&store), 0, "conflict arm: no insert trigger");
        store.record_provenance(&from, &who("claude-code")).unwrap();
        store.conn().execute("DELETE FROM hub_outbox", []).unwrap();
        store.copy_provenance(&from, &to).unwrap();
        assert_eq!(outbox(&store), vec![(to, false, vec![])]);
    }

    #[test]
    fn notes_run_with_the_switch_off_and_always_take_a_fresh_seq() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        let old = ltm(&store, "old");
        let new = stm(&store, "new");
        let other = ltm(&store, "other");
        assert_eq!(outbox_len(&store), 0, "switch off: triggers mark nothing");
        // Enabled once, switched off since: the switch has no row here.
        state::set(conn, state::KEY_EVER_ENABLED, "1").unwrap();

        note_superseded(conn, &old, &new);
        assert_eq!(
            outbox(&store),
            vec![(new.clone(), false, vec![old.clone()])]
        );
        let first = seq_of(&store, &new).unwrap();
        // Again: the list does not grow, the row still moves.
        note_superseded(conn, &old, &new);
        assert_eq!(
            outbox(&store),
            vec![(new.clone(), false, vec![old.clone()])]
        );
        let second = seq_of(&store, &new).unwrap();
        assert!(second > first);
        note_superseded(conn, &other, &new);
        assert_eq!(
            outbox(&store),
            vec![(new.clone(), false, vec![old.clone(), other.clone()])]
        );
        // Nothing to carry, or nothing to say.
        let plain = stm(&store, "plain");
        note_superseded(conn, &plain, &other);
        note_superseded(conn, &old, &old);
        note_resurrected(conn, &plain, &other);
        note_forgotten(conn, &plain).unwrap();
        assert_eq!(outbox(&store).len(), 1);

        // A list is carried along with its holder.
        let newest = stm(&store, "newest");
        note_superseded(conn, &new, &newest);
        assert_eq!(
            entry(&store, &newest).supersedes,
            vec![new.clone(), old.clone(), other.clone()]
        );
        note_resurrected(conn, &newest, &plain);
        assert_eq!(entry(&store, &plain).supersedes, vec![newest.clone()]);

        // Forgetting flags a held or tombstoned id and moves its row.
        set_sent(&store, &old, "h");
        set_sent(&store, &other, "");
        note_forgotten(conn, &old).unwrap();
        note_forgotten(conn, &other).unwrap();
        assert!(entry(&store, &old).forgotten && entry(&store, &other).forgotten);
        let before = seq_of(&store, &old).unwrap();
        note_forgotten(conn, &old).unwrap();
        assert!(seq_of(&store, &old).unwrap() > before);
        // The flag and the list survive later marks.
        note_superseded(conn, &plain, &old);
        assert!(entry(&store, &old).forgotten);
    }

    // ── lifecycles ──────────────────────────────────────────────────────

    #[test]
    fn lifecycle_01_short_term_then_promoted_then_edited() {
        let store = enabled_store();
        let id = stm(&store, "text");
        assert!(drain(&store).is_empty());
        assert_eq!(sent_rows(&store), 0);

        let mut m = store.get(&id).unwrap();
        m.layer = MemoryLayer::LTM;
        store.update(&m).unwrap();
        let items = drain(&store);
        assert_eq!(items.len(), 1);
        assert_eq!(op(&items[0]), "upsert");
        assert_eq!(items[0]["layer"], json!("LTM"));
        let first = sent(&store, &id).unwrap();
        assert_eq!(items[0]["content_hash"], json!(first));

        set_content(&store, &id, "text, edited");
        let items = drain(&store);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["content"], json!("text, edited"));
        let second = sent(&store, &id).unwrap();
        assert_ne!(first, second);
        assert_eq!(items[0]["content_hash"], json!(second));
        assert_eq!(outbox_len(&store), 0);
    }

    #[test]
    fn lifecycle_02_held_memory_superseded_by_a_short_term_one() {
        let store = enabled_store();
        let old = ltm(&store, "old");
        drain(&store);
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();

        // The old row's own entry waits for its successor's upsert.
        let waiting = entry(&store, &old);
        assert_eq!(kind(&resolve(&store, &waiting, false).unwrap()), "defer");
        let items = pass(&store);
        assert_eq!(items.len(), 1);
        assert_eq!(op(&items[0]), "upsert");
        assert_eq!(items[0]["origin_id"], json!(new));
        assert_eq!(ids(&items[0], "supersedes"), vec![old.clone()]);
        assert_eq!(sent(&store, &old).as_deref(), Some(""));
        assert!(sent(&store, &new).is_some_and(|h| !h.is_empty()));
        // The deferred entry is still there and now resolves to nothing.
        let waiting = entry(&store, &old);
        assert_eq!(kind(&resolve(&store, &waiting, false).unwrap()), "nothing");
        assert!(drain(&store).is_empty(), "no separate withdraw");
        assert_eq!(sent(&store, &old).as_deref(), Some(""));
        assert_eq!(outbox_len(&store), 0);
    }

    #[test]
    fn lifecycle_03_chain_through_an_unsent_middle() {
        let store = enabled_store();
        let a = ltm(&store, "a");
        drain(&store);
        let b = stm(&store, "b");
        store.mark_superseded(&a, &b).unwrap();
        let c = stm(&store, "c");
        store.mark_superseded(&b, &c).unwrap();

        let items = drain(&store);
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(items[0]["origin_id"], json!(c));
        assert_eq!(ids(&items[0], "supersedes"), vec![a.clone()]);
        assert_eq!(sent(&store, &a).as_deref(), Some(""));
        assert_eq!(sent(&store, &b), None, "never sent, so no tombstone");
        assert!(sent(&store, &c).is_some_and(|h| !h.is_empty()));
        assert_eq!(outbox_len(&store), 0);
    }

    #[test]
    fn lifecycle_04_pending_long_term_memory_superseded_before_any_push() {
        let store = enabled_store();
        let old = ltm(&store, "old");
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();
        let items = drain(&store);
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(items[0]["origin_id"], json!(new));
        assert_eq!(items[0]["layer"], json!("STM"));
        assert!(ids(&items[0], "supersedes").is_empty());
        assert_eq!(sent(&store, &old), None);
        assert_eq!((sent_rows(&store), outbox_len(&store)), (1, 0));
    }

    #[test]
    fn lifecycle_05_consolidation_of_one_held_and_two_unsent_memories() {
        let store = enabled_store();
        let held = ltm(&store, "held");
        drain(&store);
        let one = stm(&store, "one");
        let two = stm(&store, "two");
        let replacement = memory("t", "merged", MemoryLayer::STM);
        let replacement_id = replacement.id.clone();
        store
            .consolidate_by_ids_atomic(&[held.clone(), one.clone(), two.clone()], replacement)
            .unwrap();

        let items = drain(&store);
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(op(&items[0]), "upsert");
        assert_eq!(items[0]["origin_id"], json!(replacement_id));
        assert_eq!(ids(&items[0], "supersedes"), vec![held.clone()]);
        assert_eq!(sent(&store, &held), None, "the source row is gone");
        assert!(sent(&store, &replacement_id).is_some());
        assert_eq!((sent_rows(&store), outbox_len(&store)), (1, 0));
    }

    /// Driven through `mark_superseded`, the store call every dedup merge
    /// (`apply_n_merge`, the vec-dedup slow channel) ends in; the merge
    /// itself needs an embedder.
    #[test]
    fn lifecycle_06_held_memory_loses_a_dedup_merge() {
        // To a held winner whose text the merge rewrote.
        let store = enabled_store();
        let loser = ltm(&store, "loser");
        let winner = ltm(&store, "winner");
        drain(&store);
        set_content(&store, &winner, "winner, with the loser merged in");
        store.mark_superseded(&loser, &winner).unwrap();
        let items = drain(&store);
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(items[0]["origin_id"], json!(winner));
        assert_eq!(ids(&items[0], "supersedes"), vec![loser.clone()]);
        assert_eq!(sent(&store, &loser).as_deref(), Some(""));

        // To a held winner the merge left exactly as the hub has it: the
        // winner is sent again so the hub drops the loser in the same step.
        let store = enabled_store();
        let loser = ltm(&store, "loser");
        let winner = ltm(&store, "winner");
        drain(&store);
        let winner_hash = sent(&store, &winner).unwrap();
        store.mark_superseded(&loser, &winner).unwrap();
        let items = drain(&store);
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(op(&items[0]), "upsert");
        assert_eq!(items[0]["origin_id"], json!(winner));
        assert_eq!(ids(&items[0], "supersedes"), vec![loser.clone()]);
        assert_eq!(sent(&store, &winner), Some(winner_hash));
        assert_eq!(sent(&store, &loser).as_deref(), Some(""));

        // To a short-term winner the hub has never seen.
        let store = enabled_store();
        let loser = ltm(&store, "loser");
        drain(&store);
        let winner = stm(&store, "winner");
        drain(&store);
        store.mark_superseded(&loser, &winner).unwrap();
        let items = drain(&store);
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(items[0]["origin_id"], json!(winner));
        assert_eq!(ids(&items[0], "supersedes"), vec![loser.clone()]);
        assert!(sent(&store, &winner).is_some_and(|h| !h.is_empty()));
        assert_eq!(sent(&store, &loser).as_deref(), Some(""));
    }

    /// What the `forget` op does: the note and the delete, one transaction.
    fn forget(store: &SqliteStore, id: &str) {
        store.delete_forgetting(id).unwrap();
    }

    /// The flag and the delete are one transaction: another connection
    /// looking while it is open sees neither, and a delete that fails takes
    /// the flag back.
    #[test]
    fn the_forget_flag_and_the_delete_are_one_transaction() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memories.db");
        let store = SqliteStore::new(&path, "test-model", 3072).unwrap();
        state::set(store.conn(), state::KEY_ENABLED, "1").unwrap();
        state::set(store.conn(), state::KEY_EVER_ENABLED, "1").unwrap();
        let id = ltm(&store, "held");
        let refused = ltm(&store, "held, delete refused");
        drain(&store);
        let other = SqliteStore::new(&path, "test-model", 3072).unwrap();

        // Mid-transaction: the note is written, the row not yet deleted.
        let mut seen_inside = None;
        store
            .delete_in_transaction(
                &id,
                |conn| {
                    note_forgotten(conn, &id)?;
                    assert!(!conn.is_autocommit(), "inside the delete's transaction");
                    let flagged: bool = conn
                        .query_row(
                            "SELECT forgotten FROM hub_outbox WHERE memory_id = ?1",
                            rusqlite::params![id],
                            |r| r.get(0),
                        )
                        .unwrap();
                    assert!(flagged, "this connection sees its own write");
                    seen_inside =
                        Some((pending(&other, 10).unwrap().len(), other.get(&id).is_ok()));
                    Ok(())
                },
                true,
            )
            .unwrap();
        assert_eq!(
            seen_inside,
            Some((0, true)),
            "the other connection sees no flag and the row still there"
        );
        // After the commit it sees both, and resolves to a forget.
        assert!(other.get(&id).is_err());
        let p = entry(&other, &id);
        assert!(p.forgotten);
        assert_eq!(kind(&resolve(&other, &p, false).unwrap()), "forget");

        // A delete that fails rolls the flag back.
        store
            .conn()
            .execute_batch(
                "CREATE TEMP TRIGGER refuse_delete BEFORE DELETE ON memories
                 BEGIN SELECT RAISE(ABORT, 'refused'); END;",
            )
            .unwrap();
        assert!(store.delete_forgetting(&refused).is_err());
        assert!(store.get(&refused).is_ok());
        assert!(pending_entry(&store, &refused).unwrap().is_none());
        store
            .conn()
            .execute_batch("DROP TRIGGER refuse_delete")
            .unwrap();

        // The note is one statement: flag and seq arrive together, on a
        // new row and on an existing one.
        set_sent(&store, "gone-1", "h");
        note_forgotten(store.conn(), "gone-1").unwrap();
        let first = entry(&store, "gone-1");
        assert!(first.forgotten && first.seq > 0);
        mark_dirty(store.conn(), &refused).unwrap();
        let before = entry(&store, &refused);
        note_forgotten(store.conn(), &refused).unwrap();
        let after = entry(&store, &refused);
        assert!(after.forgotten && after.seq > before.seq);

        // A row already gone: the flag is kept, the caller is told.
        set_sent(&store, "pruned", "h");
        assert!(matches!(
            store.delete_forgetting("pruned"),
            Err(ReinError::NotFound(_))
        ));
        assert!(entry(&store, "pruned").forgotten);
        // The plain delete of a missing row writes nothing.
        assert!(store.delete("never-there").is_err());
        assert!(pending_entry(&store, "never-there").unwrap().is_none());
    }

    #[test]
    fn lifecycle_07_forgetting() {
        let store = enabled_store();
        // Held.
        let held = ltm(&store, "held");
        drain(&store);
        forget(&store, &held);
        let items = drain(&store);
        assert_eq!(items.len(), 1);
        assert_eq!(
            (op(&items[0]), &items[0]["origin_id"]),
            ("forget", &json!(held))
        );
        assert_eq!((sent_rows(&store), outbox_len(&store)), (0, 0));

        // Never sent.
        let unsent = ltm(&store, "unsent");
        forget(&store, &unsent);
        assert!(entry(&store, &unsent).forgotten, "it had an outbox row");
        assert!(drain(&store).is_empty());
        assert_eq!((sent_rows(&store), outbox_len(&store)), (0, 0));

        // Held, superseded and withdrawn, then forgotten.
        let old = ltm(&store, "old");
        drain(&store);
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();
        drain(&store);
        assert_eq!(sent(&store, &old).as_deref(), Some(""));
        forget(&store, &old);
        let items = drain(&store);
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(
            (op(&items[0]), &items[0]["origin_id"]),
            ("forget", &json!(old))
        );
        assert_eq!(sent(&store, &old), None);
        assert_eq!(outbox_len(&store), 0);
    }

    #[test]
    fn a_forgotten_tip_with_a_resurrected_predecessor_is_forgotten_not_superseded() {
        let store = enabled_store();
        let predecessor = stm(&store, "predecessor");
        let tip = ltm(&store, "tip");
        store.mark_superseded(&predecessor, &tip).unwrap();
        drain(&store);
        forget(&store, &tip);
        assert_eq!(entry(&store, &predecessor).supersedes, vec![tip.clone()]);

        // Listed by the predecessor, and still not deferred.
        let p = entry(&store, &tip);
        assert!(p.forgotten);
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "forget");
        // Resolved in the same pass, before the forget settles, the
        // predecessor already leaves the forgotten id out.
        let same_pass = entry(&store, &predecessor);
        let item = item_json(&predecessor, &resolve(&store, &same_pass, false).unwrap()).unwrap();
        assert!(ids(&item, "supersedes").is_empty());
        settle(&store, &p, &r, Some(PushStatus::Removed)).unwrap();
        assert_eq!(sent(&store, &tip), None);

        let items = drain(&store);
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(op(&items[0]), "upsert");
        assert_eq!(items[0]["origin_id"], json!(predecessor));
        assert!(ids(&items[0], "supersedes").is_empty());
        assert_eq!(sent(&store, &tip), None);
        assert_eq!((sent_rows(&store), outbox_len(&store)), (1, 0));
    }

    #[test]
    fn a_held_memory_superseded_then_forgotten_before_the_push_is_forgotten() {
        let store = enabled_store();
        let old = ltm(&store, "old");
        drain(&store);
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();
        forget(&store, &old);
        assert_eq!(entry(&store, &new).supersedes, vec![old.clone()]);

        let items = drain(&store);
        assert_eq!(items.len(), 2, "{items:?}");
        let forget_item = items.iter().find(|i| op(i) == "forget").unwrap();
        assert_eq!(forget_item["origin_id"], json!(old));
        let upsert = items.iter().find(|i| op(i) == "upsert").unwrap();
        assert_eq!(upsert["origin_id"], json!(new));
        assert!(ids(upsert, "supersedes").is_empty());
        assert_eq!(sent(&store, &old), None);
        assert!(sent(&store, &new).is_some_and(|h| !h.is_empty()));
        assert_eq!((sent_rows(&store), outbox_len(&store)), (1, 0));
    }

    #[test]
    fn a_memory_forgotten_while_its_first_upsert_is_in_flight_is_forgotten() {
        let store = enabled_store();
        let id = ltm(&store, "text");
        let p = entry(&store, &id);
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "upsert");
        // The request is in flight; the user forgets the memory.
        forget(&store, &id);
        settle(&store, &p, &r, Some(PushStatus::Stored)).unwrap();
        assert!(sent(&store, &id).is_some_and(|h| !h.is_empty()));
        let p = entry(&store, &id);
        assert!(p.forgotten && seq_of(&store, &id).is_some());
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "forget");
        settle(&store, &p, &r, Some(PushStatus::Removed)).unwrap();
        assert_eq!((sent_rows(&store), outbox_len(&store)), (0, 0));

        // Forgotten before its upsert was ever sent: the hub never had it.
        let unsent = ltm(&store, "unsent");
        forget(&store, &unsent);
        let p = entry(&store, &unsent);
        assert!(p.forgotten);
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "nothing");
        settle(&store, &p, &r, None).unwrap();
        assert_eq!((sent_rows(&store), outbox_len(&store)), (0, 0));
        // An id with neither a hub_sent row nor an outbox row is not flagged.
        let quiet = stm(&store, "quiet");
        drain(&store);
        note_forgotten(store.conn(), &quiet).unwrap();
        assert_eq!(outbox_len(&store), 0);
    }

    #[test]
    fn a_forgotten_flag_on_a_live_memory_is_ignored_and_gone_after_settling() {
        let store = enabled_store();
        // Never sent: the normal rule sends it.
        let unsent = ltm(&store, "unsent");
        // Held and unchanged: the normal rule sends nothing.
        let held = ltm(&store, "held");
        let p = entry(&store, &held);
        let r = resolve(&store, &p, true).unwrap();
        settle(&store, &p, &r, Some(PushStatus::Stored)).unwrap();
        // The deletes failed; the notes had already been written.
        note_forgotten(store.conn(), &unsent).unwrap();
        note_forgotten(store.conn(), &held).unwrap();
        assert!(entry(&store, &unsent).forgotten && entry(&store, &held).forgotten);

        let items = drain(&store);
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(op(&items[0]), "upsert");
        assert_eq!(items[0]["origin_id"], json!(unsent));
        assert_eq!(outbox_len(&store), 0, "the flags went with the rows");
        // A later, unrelated delete is a withdraw, not a forget.
        store.delete(&held).unwrap();
        assert!(!entry(&store, &held).forgotten);
        let items = drain(&store);
        assert_eq!(items.len(), 1);
        assert_eq!(op(&items[0]), "withdraw");
    }

    /// A forget that arrives while the request removing the id is in flight
    /// must still be sent: settling keeps a tombstone for it.
    #[test]
    fn an_id_forgotten_while_its_removal_is_in_flight_keeps_a_tombstone() {
        // Replaced by a successor whose upsert is in flight.
        let store = enabled_store();
        let old = ltm(&store, "old");
        drain(&store);
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();
        let p = entry(&store, &new);
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(
            ids(&item_json(&new, &r).unwrap(), "supersedes"),
            vec![old.clone()]
        );
        forget(&store, &old);
        settle(&store, &p, &r, Some(PushStatus::Stored)).unwrap();
        assert_eq!(
            sent(&store, &old).as_deref(),
            Some(""),
            "tombstone, not gone"
        );
        let p = entry(&store, &old);
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "forget");
        settle(&store, &p, &r, Some(PushStatus::Removed)).unwrap();
        assert_eq!(sent(&store, &old), None);
        assert_eq!(seq_of(&store, &old), None);
        assert!(drain(&store).is_empty());

        // Not live, its withdraw in flight.
        let store = enabled_store();
        let id = ltm(&store, "text");
        drain(&store);
        store
            .conn()
            .execute(
                "UPDATE memories SET status = 'deprecated' WHERE id = ?1",
                rusqlite::params![id],
            )
            .unwrap();
        let p = entry(&store, &id);
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "withdraw");
        forget(&store, &id);
        settle(&store, &p, &r, Some(PushStatus::Removed)).unwrap();
        assert_eq!(
            sent(&store, &id).as_deref(),
            Some(""),
            "tombstone, not gone"
        );
        let p = entry(&store, &id);
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "forget");
        settle(&store, &p, &r, Some(PushStatus::Removed)).unwrap();
        assert_eq!((sent_rows(&store), outbox_len(&store)), (0, 0));

        // Without a forget, the same two settles delete the row.
        let store = enabled_store();
        let old = ltm(&store, "old");
        let gone = ltm(&store, "gone");
        drain(&store);
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();
        let p = entry(&store, &new);
        let r = resolve(&store, &p, true).unwrap();
        store.delete(&old).unwrap();
        settle(&store, &p, &r, Some(PushStatus::Stored)).unwrap();
        assert_eq!(
            sent(&store, &old),
            None,
            "replaced, row missing, not forgotten"
        );
        store
            .conn()
            .execute(
                "UPDATE memories SET status = 'deprecated' WHERE id = ?1",
                rusqlite::params![gone],
            )
            .unwrap();
        let p = entry(&store, &gone);
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "withdraw");
        store.delete(&gone).unwrap();
        settle(&store, &p, &r, Some(PushStatus::Removed)).unwrap();
        assert_eq!(
            sent(&store, &gone),
            None,
            "withdrawn, row missing, not forgotten"
        );
        assert!(drain(&store).is_empty());
        assert_eq!(sent_rows(&store), 1);
    }

    /// Settling a "nothing" must not drop a tombstone whose entry was marked
    /// again meanwhile: a forget of that id still has to reach the hub.
    #[test]
    fn settling_nothing_keeps_a_tombstone_whose_entry_was_marked_again() {
        let store = enabled_store();
        let old = ltm(&store, "old");
        drain(&store);
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();
        drain(&store);
        assert_eq!(sent(&store, &old).as_deref(), Some(""));
        // Marked again; resolves to nothing while the row is still there.
        store
            .conn()
            .execute(
                "UPDATE memories SET status = 'deprecated' WHERE id = ?1",
                rusqlite::params![old],
            )
            .unwrap();
        let p = entry(&store, &old);
        let r = resolve(&store, &p, true).unwrap();
        assert_eq!(kind(&r), "nothing");
        forget(&store, &old);
        settle(&store, &p, &r, None).unwrap();
        assert_eq!(sent(&store, &old).as_deref(), Some(""), "tombstone kept");
        let items = drain(&store);
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(op(&items[0]), "forget");
        assert_eq!((sent(&store, &old), outbox_len(&store)), (None, 0));
    }

    #[test]
    fn lifecycle_08_held_tip_deleted_and_its_predecessor_resurrected() {
        let store = enabled_store();
        let predecessor = stm(&store, "predecessor");
        let tip = ltm(&store, "tip");
        store.mark_superseded(&predecessor, &tip).unwrap();
        let items = drain(&store);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["origin_id"], json!(tip));
        assert_eq!(sent(&store, &predecessor), None);

        store.delete(&tip).unwrap();
        assert!(store.get(&predecessor).unwrap().superseded_by.is_none());
        let items = drain(&store);
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(op(&items[0]), "upsert");
        assert_eq!(items[0]["origin_id"], json!(predecessor));
        assert_eq!(items[0]["layer"], json!("STM"));
        assert_eq!(ids(&items[0], "supersedes"), vec![tip.clone()]);
        assert_eq!(sent(&store, &tip), None);
        assert!(sent(&store, &predecessor).is_some_and(|h| !h.is_empty()));
        assert_eq!((sent_rows(&store), outbox_len(&store)), (1, 0));

        // A chain middle is spliced out, nothing is resurrected or noted.
        let store = enabled_store();
        let a = stm(&store, "a");
        let b = ltm(&store, "b");
        let c = ltm(&store, "c");
        store.mark_superseded(&a, &b).unwrap();
        store.mark_superseded(&b, &c).unwrap();
        drain(&store);
        store.delete(&b).unwrap();
        assert_eq!(store.get(&a).unwrap().superseded_by, Some(c.clone()));
        assert!(drain(&store).is_empty());
        assert_eq!(sent(&store, &a), None);
    }

    #[test]
    fn lifecycle_09_inserted_and_deleted_before_any_push() {
        let store = enabled_store();
        let id = ltm(&store, "text");
        store.delete(&id).unwrap();
        assert_eq!(outbox_len(&store), 1);
        assert!(drain(&store).is_empty());
        assert_eq!((sent_rows(&store), outbox_len(&store)), (0, 0));
    }

    #[test]
    fn lifecycle_10_a_new_contributor_on_a_held_memory() {
        let store = enabled_store();
        let id = ltm(&store, "text");
        store.record_provenance(&id, &who("codex")).unwrap();
        let items = drain(&store);
        assert_eq!(
            items[0]["contributors"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c["agent"].as_str().unwrap())
                .collect::<Vec<_>>(),
            vec!["codex"]
        );
        let first = sent(&store, &id).unwrap();

        store.record_provenance(&id, &who("claude-code")).unwrap();
        let items = drain(&store);
        assert_eq!(items.len(), 1);
        let contributors = items[0]["contributors"].as_array().unwrap();
        assert_eq!(contributors.len(), 2);
        assert_eq!(contributors[0]["agent"], json!("claude-code"));
        assert_eq!(contributors[0]["project"], json!("app"));
        assert_eq!(contributors[0]["origin"], json!("local"));
        assert!(contributors[0]["first_seen"]
            .as_str()
            .is_some_and(|t| !t.is_empty()));
        assert!(contributors[0]["last_seen"]
            .as_str()
            .is_some_and(|t| !t.is_empty()));
        assert_ne!(sent(&store, &id).unwrap(), first);

        store.record_provenance(&id, &who("claude-code")).unwrap();
        assert_eq!(outbox_len(&store), 0, "same contributor: no outbox row");
    }

    #[test]
    fn lifecycle_11_cold_strip() {
        let store = enabled_store();
        // Held, then stripped: marked, nothing sent.
        let held = ltm(&store, LONG);
        drain(&store);
        let hash = sent(&store, &held).unwrap();
        cold_strip(&store, &held);
        assert_ne!(store.get(&held).unwrap().content, LONG);
        assert_eq!(outbox_len(&store), 1, "the strip marks the row");
        assert!(drain(&store).is_empty());
        assert_eq!(sent(&store, &held), Some(hash));

        // Stripped before it was ever sent: the archived text goes out.
        let unsent = ltm(&store, LONG);
        cold_strip(&store, &unsent);
        let items = drain(&store);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["origin_id"], json!(unsent));
        assert_eq!(items[0]["content"], json!(LONG));

        // Stripped, then its content moved away from the summary while the
        // archive row is still there: the row's own content goes out.
        store
            .conn()
            .execute(
                "UPDATE memories SET content = 'rewritten after the strip' WHERE id = ?1",
                rusqlite::params![unsent],
            )
            .unwrap();
        let archived: i64 = store
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM cold_archive WHERE memory_id = ?1",
                rusqlite::params![unsent],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(archived, 1);
        let items = drain(&store);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["content"], json!("rewritten after the strip"));
    }

    #[test]
    fn lifecycle_12_agent_keywords_are_left_out() {
        let store = enabled_store();
        let mut m = memory("t", "text", MemoryLayer::LTM);
        m.keywords = vec!["zeta".into(), "agent:codex".into(), "alpha".into()];
        let id = store.store(m).unwrap();
        let items = drain(&store);
        assert_eq!(ids(&items[0], "keywords"), vec!["alpha", "zeta"]);
        let hash = sent(&store, &id).unwrap();

        let mut m = store.get(&id).unwrap();
        m.keywords = vec!["agent:grok-build".into(), "alpha".into(), "zeta".into()];
        store.update(&m).unwrap();
        assert_eq!(outbox_len(&store), 1);
        assert!(drain(&store).is_empty(), "agent: keywords are not hashed");
        assert_eq!(sent(&store, &id), Some(hash.clone()));

        let mut m = store.get(&id).unwrap();
        m.keywords.push("Agent:kept".into());
        store.update(&m).unwrap();
        let items = drain(&store);
        assert_eq!(
            ids(&items[0], "keywords"),
            vec!["Agent:kept", "alpha", "zeta"]
        );
        assert_ne!(sent(&store, &id), Some(hash));
    }

    #[test]
    fn a_database_that_never_enabled_the_hub_records_no_notes() {
        // No `hub_state` row at all, as after an upgrade from 1.5.x.
        let store = SqliteStore::in_memory().unwrap();
        let hub_rows = |store: &SqliteStore| -> (i64, i64, i64) {
            let n = |table: &str| {
                store
                    .conn()
                    .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| r.get(0))
                    .unwrap()
            };
            (n("hub_outbox"), n("hub_sent"), n("hub_state"))
        };
        // Superseded long-term memories.
        let old = ltm(&store, "old");
        let new = ltm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();
        assert_eq!(hub_rows(&store), (0, 0, 0), "supersede");
        // Consolidated ones.
        let one = ltm(&store, "one");
        let two = ltm(&store, "two");
        store
            .consolidate_by_ids_atomic(&[one, two], memory("t", "merged", MemoryLayer::LTM))
            .unwrap();
        assert_eq!(hub_rows(&store), (0, 0, 0), "consolidation");
        // A predecessor resurrected by deleting its successor.
        store.delete(&new).unwrap();
        assert!(store.get(&old).unwrap().superseded_by.is_none());
        assert_eq!(hub_rows(&store), (0, 0, 0), "resurrection");
        // Forgotten ones, also with a stray outbox row for the id.
        let stray = ltm(&store, "to forget");
        mark_dirty(store.conn(), &stray).unwrap();
        forget(&store, &stray);
        assert_eq!(
            outbox(&store),
            [(stray, false, vec![])],
            "the row is not flagged and no other was added"
        );

        // The switch alone, set by hand, is not "ever enabled" either.
        state::set(store.conn(), state::KEY_ENABLED, "0").unwrap();
        let a = ltm(&store, "a");
        let b = ltm(&store, "b");
        store.mark_superseded(&a, &b).unwrap();
        assert_eq!(outbox_len(&store), 1);
    }

    /// The resurrection note rides on every delete of a chain's live end.
    /// It must look nothing up on a database that never enabled the hub,
    /// and must not be able to fail the delete.
    #[test]
    fn the_resurrection_note_reads_nothing_unless_enabled_and_never_fails() {
        // No hub tables and no `memories` table: any query would fail.
        let bare = Connection::open_in_memory().unwrap();
        note_resurrections(&bare, "victim");
        // Ever enabled, but `memories` cannot be read: the error is
        // dropped.
        bare.execute_batch(
            "CREATE TABLE hub_state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             INSERT INTO hub_state VALUES ('ever_enabled', '1');",
        )
        .unwrap();
        note_resurrections(&bare, "victim");

        // Through the store: with the outbox table gone the notes cannot
        // be written, and the delete still resurrects the predecessor.
        let store = enabled_store();
        let predecessor = stm(&store, "predecessor");
        let tip = ltm(&store, "tip");
        store.mark_superseded(&predecessor, &tip).unwrap();
        store
            .conn()
            .execute_batch(
                "DROP TRIGGER hub_outbox_memories_ai;
                 DROP TRIGGER hub_outbox_memories_au;
                 DROP TRIGGER hub_outbox_memories_ad;
                 DROP TRIGGER hub_outbox_provenance_ai;
                 DROP TABLE hub_outbox;",
            )
            .unwrap();
        store.delete(&tip).unwrap();
        assert!(store.get(&predecessor).unwrap().superseded_by.is_none());

        // Enabled: each resurrected predecessor is noted, as before.
        let store = enabled_store();
        let one = stm(&store, "one");
        let two = stm(&store, "two");
        let tip = ltm(&store, "tip");
        store.mark_superseded(&one, &tip).unwrap();
        store.mark_superseded(&two, &tip).unwrap();
        store.conn().execute("DELETE FROM hub_outbox", []).unwrap();
        store.delete(&tip).unwrap();
        assert_eq!(entry(&store, &one).supersedes, [tip.clone()]);
        assert_eq!(entry(&store, &two).supersedes, [tip.clone()]);
    }

    #[test]
    fn the_notes_record_once_the_hub_was_ever_enabled_whatever_the_switch_says() {
        for switch in ["1", "0"] {
            let store = SqliteStore::in_memory().unwrap();
            state::set(store.conn(), state::KEY_EVER_ENABLED, "1").unwrap();
            let old = ltm(&store, "old");
            let new = ltm(&store, "new");
            state::set(store.conn(), state::KEY_ENABLED, switch).unwrap();
            store.conn().execute("DELETE FROM hub_outbox", []).unwrap();
            store.mark_superseded(&old, &new).unwrap();
            let row = entry(&store, &new);
            assert_eq!(row.supersedes, [old], "switch {switch}");
        }
    }

    #[test]
    fn lifecycle_13_changes_made_while_disabled_are_found_on_enable() {
        let store = enabled_store();
        let forgotten = ltm(&store, "to forget");
        let edited = ltm(&store, "to edit");
        let superseded = ltm(&store, "to supersede");
        let untouched = ltm(&store, "untouched");
        let successor = stm(&store, "successor");
        assert_eq!(drain(&store).len(), 4);

        state::set(store.conn(), state::KEY_ENABLED, "0").unwrap();
        forget(&store, &forgotten);
        set_content(&store, &edited, "edited while disabled");
        store.mark_superseded(&superseded, &successor).unwrap();
        let unsent = ltm(&store, "stored while disabled");
        // Only what the code notes is recorded while the switch is off.
        assert_eq!(outbox(&store), {
            let mut rows = vec![
                (forgotten.clone(), true, vec![]),
                (successor.clone(), false, vec![superseded.clone()]),
            ];
            rows.sort();
            rows
        });

        state::set(store.conn(), state::KEY_ENABLED, "1").unwrap();
        state::set(store.conn(), state::KEY_EVER_ENABLED, "1").unwrap();
        // Four ids in hub_sent, the one live long-term memory not there,
        // and the live successor of the superseded long-term memory.
        // The forgotten one and the successor have their rows already and
        // keep them; the other four get one.
        assert_eq!(mark_for_reconciliation(&store).unwrap(), 4);
        assert_eq!(outbox_len(&store), 6);
        assert!(entry(&store, &forgotten).forgotten);
        assert_eq!(
            mark_for_reconciliation(&store).unwrap(),
            0,
            "safe to repeat: nothing to add"
        );
        assert_eq!(entry(&store, &successor).supersedes, [superseded.clone()]);

        let items = drain(&store);
        let mut seen: Vec<(String, String)> = items
            .iter()
            .map(|i| {
                (
                    i["origin_id"].as_str().unwrap().to_string(),
                    op(i).to_string(),
                )
            })
            .collect();
        seen.sort();
        let mut expected = vec![
            (forgotten.clone(), "forget".to_string()),
            (edited.clone(), "upsert".to_string()),
            (successor.clone(), "upsert".to_string()),
            (unsent.clone(), "upsert".to_string()),
        ];
        expected.sort();
        assert_eq!(seen, expected);
        let successor_item = items
            .iter()
            .find(|i| i["origin_id"] == json!(successor))
            .unwrap();
        assert_eq!(ids(successor_item, "supersedes"), vec![superseded.clone()]);
        assert_eq!(sent(&store, &forgotten), None);
        assert_eq!(sent(&store, &superseded).as_deref(), Some(""));
        assert!(sent(&store, &untouched).is_some_and(|h| !h.is_empty()));
        assert_eq!(outbox_len(&store), 0);
    }

    #[test]
    fn lifecycle_14_an_entry_marked_again_during_the_push_survives_settling() {
        let store = enabled_store();
        let id = ltm(&store, "text");
        let p = entry(&store, &id);
        let r = resolve(&store, &p, true).unwrap();
        // The request is in flight; the memory is edited.
        set_content(&store, &id, "text, edited meanwhile");
        settle(&store, &p, &r, Some(PushStatus::Stored)).unwrap();
        let sent_hash = sent(&store, &id).unwrap();
        assert!(!sent_hash.is_empty(), "what the hub stored is recorded");
        assert!(seq_of(&store, &id).is_some_and(|seq| seq > p.seq));

        let items = drain(&store);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["content"], json!("text, edited meanwhile"));
        assert_ne!(sent(&store, &id).unwrap(), sent_hash);
    }

    #[test]
    fn lifecycle_15_notes_without_the_hub_tables_and_a_forget_whose_delete_fails() {
        // A database without the hub tables (and so without their triggers).
        let store = SqliteStore::in_memory().unwrap();
        store
            .conn()
            .execute_batch(
                "DROP TRIGGER hub_outbox_memories_ai;
                 DROP TRIGGER hub_outbox_memories_au;
                 DROP TRIGGER hub_outbox_memories_ad;
                 DROP TRIGGER hub_outbox_provenance_ai;
                 DROP TABLE hub_outbox;
                 DROP TABLE hub_sent;
                 DROP TABLE hub_state;",
            )
            .unwrap();
        let conn = store.conn();
        let a = ltm(&store, "a");
        let b = ltm(&store, "b");
        let c = ltm(&store, "c");
        note_superseded(conn, &a, &b);
        note_resurrected(conn, &a, &b);
        note_forgotten(conn, &a).unwrap();
        // The real callers, inside their own savepoints and transactions.
        store.mark_superseded(&a, &b).unwrap();
        assert_eq!(store.get(&a).unwrap().superseded_by, Some(b.clone()));
        store.delete(&b).unwrap();
        assert!(store.get(&a).unwrap().superseded_by.is_none());
        let replacement = memory("t", "merged", MemoryLayer::LTM);
        store
            .consolidate_by_ids_atomic(&[a.clone(), c.clone()], replacement)
            .unwrap();
        assert!(store.get(&a).is_err());

        // A forget whose delete fails.
        let store = enabled_store();
        let id = ltm(&store, "text");
        drain(&store);
        store
            .conn()
            .execute_batch(
                "CREATE TEMP TRIGGER refuse_delete BEFORE DELETE ON memories
                 BEGIN SELECT RAISE(ABORT, 'refused'); END;",
            )
            .unwrap();
        note_forgotten(store.conn(), &id).unwrap();
        assert!(store.delete(&id).is_err());
        assert!(store.get(&id).is_ok(), "the row is still there");
        assert!(entry(&store, &id).forgotten);
        assert!(drain(&store).is_empty(), "live and unchanged: nothing sent");
        assert!(sent(&store, &id).is_some_and(|h| !h.is_empty()));
        set_content(&store, &id, "text, edited");
        let items = drain(&store);
        assert_eq!(items.len(), 1);
        assert_eq!(op(&items[0]), "upsert");
    }

    #[test]
    fn lifecycle_16_hash_stability_and_increasing_revs() {
        let row = |topic: &str| Row {
            topic: topic.to_string(),
            summary: "s".into(),
            content: "ignored: the effective content is passed in".into(),
            keywords: "[]".into(),
            importance: "medium".into(),
            layer: "LTM".into(),
            source: "manual".into(),
            superseded_by: None,
            status: "active".into(),
            created_at: "c".into(),
            updated_at: "u".into(),
        };
        let contributor = |agent: &str, seen: &str| WireContributor {
            agent: agent.into(),
            project: "p".into(),
            origin: "hook".into(),
            first_seen: seen.into(),
            last_seen: seen.into(),
        };
        let base_row = row("t");
        let keywords = vec!["a".to_string(), "b".to_string()];
        let people = vec![contributor("x", "1"), contributor("y", "1")];
        let base = item_hash(&base_row, "body", &keywords, &people);
        assert_eq!(base.len(), 64);
        assert!(base.chars().all(|c| c.is_ascii_hexdigit()));
        // Not hashed: source, status, timestamps, when a contributor was seen.
        let mut other = row("t");
        other.source = "hook".into();
        other.status = "updated".into();
        other.created_at = "c2".into();
        other.updated_at = "u2".into();
        let later = vec![contributor("x", "2"), contributor("y", "3")];
        assert_eq!(item_hash(&other, "body", &keywords, &later), base);
        // Hashed: every field of the array.
        let mut changed = vec![
            item_hash(&row("t2"), "body", &keywords, &people),
            item_hash(&base_row, "body2", &keywords, &people),
            item_hash(&base_row, "body", &keywords[..1], &people),
            item_hash(&base_row, "body", &keywords, &people[..1]),
        ];
        for edit in [
            (|r: &mut Row| r.summary = "s2".into()) as fn(&mut Row),
            |r: &mut Row| r.importance = "high".into(),
            |r: &mut Row| r.layer = "STM".into(),
        ] {
            let mut r = row("t");
            edit(&mut r);
            changed.push(item_hash(&r, "body", &keywords, &people));
        }
        let mut project = vec![contributor("x", "1"), contributor("y", "1")];
        project[0].project = "q".into();
        changed.push(item_hash(&base_row, "body", &keywords, &project));
        let mut origin = vec![contributor("x", "1"), contributor("y", "1")];
        origin[0].origin = "local".into();
        changed.push(item_hash(&base_row, "body", &keywords, &origin));
        changed.push(base.clone());
        let distinct: std::collections::HashSet<&String> = changed.iter().collect();
        assert_eq!(distinct.len(), changed.len(), "every change moves the hash");
        assert_eq!(wire_keywords(r#"["b","agent:x","a"]"#), vec!["a", "b"]);
        assert!(wire_keywords("not json").is_empty());

        // Through the store: order of keywords and contributors is irrelevant.
        let hash_of = |keywords: &[&str], agents: &[&str]| {
            let store = enabled_store();
            let mut m = memory("t", "text", MemoryLayer::LTM);
            m.keywords = keywords.iter().map(|k| k.to_string()).collect();
            let id = store.store(m).unwrap();
            for agent in agents {
                let who = Provenance {
                    agent: Some(agent.to_string()),
                    project: Some("app".into()),
                    origin: ProvenanceOrigin::Hook,
                };
                store.record_provenance(&id, &who).unwrap();
            }
            drain(&store);
            sent(&store, &id).unwrap()
        };
        assert_eq!(
            hash_of(&["a", "b"], &["codex", "claude-code"]),
            hash_of(&["b", "a"], &["claude-code", "codex"])
        );
        assert_ne!(
            hash_of(&["a", "b"], &["codex"]),
            hash_of(&["a", "c"], &["codex"])
        );

        // Revs only go up, across pushes and an emptied outbox.
        let store = enabled_store();
        let first = ltm(&store, "first");
        let second = ltm(&store, "second");
        let mut revs: Vec<u64> = drain(&store)
            .iter()
            .map(|i| i["rev"].as_u64().unwrap())
            .collect();
        assert_eq!(outbox_len(&store), 0);
        set_content(&store, &first, "first, edited");
        revs.extend(drain(&store).iter().map(|i| i["rev"].as_u64().unwrap()));
        store.delete(&second).unwrap();
        revs.extend(drain(&store).iter().map(|i| i["rev"].as_u64().unwrap()));
        assert_eq!(revs.len(), 4);
        assert!(revs.windows(2).all(|pair| pair[0] < pair[1]), "{revs:?}");
        // A dry resolve draws nothing.
        set_content(&store, &first, "first, edited twice");
        let p = entry(&store, &first);
        let r = resolve(&store, &p, false).unwrap();
        assert_eq!(item_json(&first, &r).unwrap()["rev"], json!(0));
        assert_eq!(current_rev(&store), revs[3]);
    }

    // ── the reconciliation marking ──────────────────────────────────────

    /// `(memory_id, seq, forgotten, supersedes)` of every outbox row, in the
    /// order a push walks them.
    fn walk_order(store: &SqliteStore) -> Vec<(String, i64, bool, Vec<String>)> {
        pending(store, 100_000)
            .unwrap()
            .into_iter()
            .map(|p| (p.memory_id, p.seq, p.forgotten, p.supersedes))
            .collect()
    }

    /// Runs the marking and returns what it returned and how many
    /// statements it ran.
    fn marking(store: &SqliteStore) -> (usize, usize) {
        let before = RECONCILE_STATEMENTS.with(std::cell::Cell::get);
        let marked = mark_for_reconciliation(store).unwrap();
        (
            marked,
            RECONCILE_STATEMENTS.with(std::cell::Cell::get) - before,
        )
    }

    /// A reconciliation leaves what is pending exactly as it is: five rows
    /// with the seqs 1 to 5, among them a flagged forget, a row with a
    /// list and a row that was moved to the tail, keep their `seq`, their
    /// flag and their list, and so their order. What it adds comes after
    /// them.
    #[test]
    fn a_reconciliation_leaves_pending_rows_where_they_are() {
        let store = enabled_store();
        let mut live: Vec<String> = (0..4).map(|n| ltm(&store, &format!("live {n}"))).collect();
        live.sort();
        drain(&store);
        // Held ids whose memory is gone: one forgotten, one that a list
        // names.
        set_sent(&store, "zz-forgotten", "h");
        set_sent(&store, "zz-replaced", "h");
        // The walk order before: the highest live id first, a forget
        // second, the lowest live id (moved to the tail by a rejection)
        // last. A marking in id order would turn all of it round.
        queue(&store, &live[3], false, &["zz-replaced"]);
        queue(&store, "zz-forgotten", true, &[]);
        queue(&store, &live[2], false, &[]);
        queue(&store, &live[1], false, &[]);
        queue(&store, &live[0], false, &[]);
        let before = walk_order(&store);
        assert_eq!(
            before.iter().map(|row| row.1).collect::<Vec<_>>(),
            [1, 2, 3, 4, 5]
        );
        // New to the outbox: a live long-term memory and a held id.
        let fresh = ltm(&store, "not in the outbox");
        store
            .conn()
            .execute(
                "DELETE FROM hub_outbox WHERE memory_id = ?1",
                rusqlite::params![fresh],
            )
            .unwrap();
        set_sent(&store, "aa-held-and-gone", "h");

        let (added, _) = marking(&store);
        assert_eq!(added, 3, "the two new ids and `zz-replaced`");
        let after = walk_order(&store);
        assert_eq!(&after[..5], &before[..], "seq, flag and list as they were");
        let mut new: Vec<&str> = after[5..].iter().map(|row| row.0.as_str()).collect();
        new.sort_unstable();
        let mut expected = vec!["aa-held-and-gone", fresh.as_str(), "zz-replaced"];
        expected.sort_unstable();
        assert_eq!(new, expected);
        assert!(
            after[5..].iter().all(|row| row.1 > 5 && !row.2),
            "{after:?}"
        );

        // Again: nothing to add, nothing moved.
        assert_eq!(marking(&store).0, 0);
        assert_eq!(walk_order(&store), after);
    }

    /// Seeds `memories` live long-term memories, each held, and `chains`
    /// superseded long-term memories whose chain (two hops) ends in one of
    /// `tips` live short-term rows; returns the ids of the tips.
    fn seed_for_reconciliation(store: &SqliteStore, memories: usize, chains: usize) -> Vec<String> {
        let conn = store.conn();
        let template = ltm(store, "a long-term memory");
        let columns: Vec<String> = {
            let mut stmt = conn
                .prepare("SELECT name FROM pragma_table_info('memories') WHERE name <> 'id'")
                .unwrap();
            let names = stmt
                .query_map([], |r| r.get(0))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            names
        };
        let columns = columns.join(", ");
        let copy = |prefix: &str, count: usize| {
            conn.execute(
                &format!(
                    "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < ?2)
                     INSERT INTO memories (id, {columns})
                     SELECT printf('{prefix}-%05d', i), {columns}
                       FROM n, memories WHERE memories.id = ?1"
                ),
                rusqlite::params![template, count as i64],
            )
            .unwrap();
        };
        copy("live", memories);
        conn.execute(
            "INSERT INTO hub_sent (memory_id, content_hash, sent_at)
             SELECT id, 'h', 't' FROM memories WHERE id LIKE 'live-%'",
            [],
        )
        .unwrap();
        // old-N (long-term) -> mid-N -> tip-(N % 3), short-term and live.
        copy("old", chains);
        copy("mid", chains);
        copy("tip", chains.min(3));
        conn.execute_batch(
            "UPDATE memories SET layer = 'STM' WHERE id LIKE 'mid-%' OR id LIKE 'tip-%';
             UPDATE memories SET superseded_by = 'mid-' || substr(id, 5) WHERE id LIKE 'old-%';
             UPDATE memories
                SET superseded_by = printf('tip-%05d', CAST(substr(id, 5) AS INTEGER) % 3 + 1)
              WHERE id LIKE 'mid-%';
             DELETE FROM hub_outbox;",
        )
        .unwrap();
        (1..=chains.min(3)).map(|n| format!("tip-{n:05}")).collect()
    }

    /// The marking is a fixed number of statements when there is nothing
    /// to append, however many memories and chains there are; and a list is
    /// written only for a tip that lacks an id.
    #[test]
    fn the_reconciliation_marking_runs_a_fixed_number_of_statements() {
        let mut steady = Vec::new();
        for (memories, chains) in [(10, 6), (1_000, 600)] {
            let store = enabled_store();
            let tips = seed_for_reconciliation(&store, memories, chains);
            assert_eq!(tips.len(), 3);

            // The first marking adds every id and writes three lists.
            let (added, _) = marking(&store);
            assert_eq!(added, memories + 1 + 3, "held, the template and the tips");
            let listed: usize = tips
                .iter()
                .map(|tip| entry(&store, tip).supersedes.len())
                .sum();
            assert_eq!(listed, chains, "every superseded long-term id is listed");
            assert!(
                entry(&store, &tips[0])
                    .supersedes
                    .contains(&"old-00003".to_string()),
                "old-3 -> mid-3 -> tip-1"
            );

            // Nothing to add: the same few statements, whatever the size.
            let before = walk_order(&store);
            let (added, statements) = marking(&store);
            assert_eq!(added, 0);
            assert_eq!(walk_order(&store), before);
            steady.push(statements);

            // One tip lacks one id: one more statement, for that tip.
            let mut list = entry(&store, &tips[1]).supersedes;
            let dropped = list.pop().unwrap();
            store
                .conn()
                .execute(
                    "UPDATE hub_outbox SET supersedes = ?2 WHERE memory_id = ?1",
                    rusqlite::params![tips[1], serde_json::to_string(&list).unwrap()],
                )
                .unwrap();
            let seq = seq_of(&store, &tips[1]);
            let (added, statements) = marking(&store);
            assert_eq!(added, 1);
            assert_eq!(statements, steady[steady.len() - 1] + 1);
            assert!(entry(&store, &tips[1]).supersedes.contains(&dropped));
            assert_eq!(seq_of(&store, &tips[1]), seq, "the tip keeps its seq");

            // Two tips without a row: two more.
            store
                .conn()
                .execute(
                    "DELETE FROM hub_outbox WHERE memory_id IN (?1, ?2)",
                    rusqlite::params![tips[0], tips[2]],
                )
                .unwrap();
            let (added, statements) = marking(&store);
            assert_eq!(added, 2);
            assert_eq!(statements, steady[steady.len() - 1] + 2);
        }
        assert_eq!(steady[0], steady[1], "{steady:?}");
        assert!(steady[0] <= 4, "a handful: {steady:?}");
    }

    /// The daily case: pushes settled every row of the last reconciliation,
    /// lists included. The next marking adds the rows again and writes no
    /// list, in the same three statements: the chains hold nothing the hub
    /// holds, and their live ends are on record at the hub. A superseded
    /// id the hub does hold is still handed to its live end.
    #[test]
    fn a_reconciliation_after_everything_settled_writes_no_list() {
        let store = enabled_store();
        let tips = seed_for_reconciliation(&store, 10, 6);
        marking(&store);
        drain(&store);
        assert_eq!(outbox_len(&store), 0, "all settled");
        for tip in &tips {
            assert!(sent(&store, tip).is_some_and(|hash| hash.len() == 64));
        }

        let (added, statements) = marking(&store);
        assert_eq!(statements, 3);
        assert_eq!(added, 10 + 1 + 3, "the rows again, and nothing else");
        for tip in &tips {
            assert!(entry(&store, tip).supersedes.is_empty());
        }
        assert!(drain(&store).is_empty(), "nothing to send");

        // old-1 -> mid-1 -> tip-2, and the hub holds old-1.
        set_sent(&store, "old-00001", "h");
        let (_, statements) = marking(&store);
        assert_eq!(statements, 3 + 1);
        assert_eq!(entry(&store, &tips[1]).supersedes, ["old-00001"]);
        let items = drain(&store);
        assert_eq!(upserted(&items), [tips[1].clone()], "{items:?}");
        assert_eq!(ids(&items[0], "supersedes"), ["old-00001"]);
        assert_eq!(items.len(), 1, "{items:?}");
    }

    /// A chain that runs in a circle, ends in a missing row or ends in a
    /// deprecated one has no live tip: nothing is listed and the marking
    /// ends. The hub holds every superseded id here, so each would be
    /// appended to the end of its chain if that end counted as live.
    #[test]
    fn a_chain_without_a_live_end_lists_nothing() {
        let store = enabled_store();
        let ids: Vec<String> = (0..5).map(|n| ltm(&store, &format!("m{n}"))).collect();
        let conn = store.conn();
        let point = |from: &str, to: &str| {
            conn.execute(
                "UPDATE memories SET superseded_by = ?2 WHERE id = ?1",
                rusqlite::params![from, to],
            )
            .unwrap();
        };
        point(&ids[0], &ids[1]);
        point(&ids[1], &ids[0]);
        point(&ids[2], "not-there");
        point(&ids[3], &ids[4]);
        conn.execute(
            "UPDATE memories SET status = 'deprecated' WHERE id = ?1",
            rusqlite::params![ids[4]],
        )
        .unwrap();
        for id in &ids[..4] {
            set_sent(&store, id, "h");
        }
        conn.execute("DELETE FROM hub_outbox", []).unwrap();
        let (added, statements) = marking(&store);
        assert_eq!(added, 4, "a row for each id the hub holds, and no list");
        assert_eq!(statements, 3, "no list was written");
        let mut rows = outbox(&store);
        rows.sort();
        let mut held: Vec<String> = ids[..4].to_vec();
        held.sort();
        assert_eq!(
            rows,
            held.into_iter()
                .map(|id| (id, false, Vec::new()))
                .collect::<Vec<_>>(),
            "no row lists anything, and the deprecated end has no row"
        );
    }

    /// What the marking appends, case by case: the superseded long-term
    /// memory `old` against the live end `tip` of its chain.
    #[test]
    fn a_reconciliation_appends_a_replaced_id_exactly_when_it_matters() {
        #[derive(Debug, Clone, Copy)]
        enum Tip {
            /// Held with the hash of its current content.
            Current,
            Tombstone,
            Unknown,
        }
        // (what `hub_sent` says of `old`, the tip's layer, what it says of
        // the tip, whether `old` is appended to the tip's list)
        let cases: [(Option<&str>, MemoryLayer, Tip, bool); 9] = [
            (Some("h"), MemoryLayer::LTM, Tip::Current, true),
            (Some(MAYBE_HASH), MemoryLayer::LTM, Tip::Current, true),
            (Some(MAYBE_HASH), MemoryLayer::STM, Tip::Unknown, true),
            (Some(""), MemoryLayer::STM, Tip::Unknown, true),
            (None, MemoryLayer::STM, Tip::Unknown, true),
            (Some(""), MemoryLayer::STM, Tip::Current, false),
            (Some(""), MemoryLayer::STM, Tip::Tombstone, false),
            (Some("h"), MemoryLayer::STM, Tip::Tombstone, true),
            (Some(""), MemoryLayer::LTM, Tip::Unknown, false),
        ];
        for (old_sent, layer, tip_sent, appended) in cases {
            let case = format!("{old_sent:?} x {layer:?} {tip_sent:?}");
            let store = enabled_store();
            let old = ltm(&store, "old");
            let tip = store.store(memory("t", "tip", layer)).unwrap();
            store
                .conn()
                .execute(
                    "UPDATE memories SET superseded_by = ?2 WHERE id = ?1",
                    rusqlite::params![old, tip],
                )
                .unwrap();
            if let Some(hash) = old_sent {
                set_sent(&store, &old, hash);
            }
            match tip_sent {
                Tip::Current => {
                    let current = match resolve(&store, &queue(&store, &tip, false, &["x"]), false)
                        .unwrap()
                    {
                        Resolution::Upsert { hash, .. } => hash,
                        _ => panic!("{case}: the tip is live and listed"),
                    };
                    set_sent(&store, &tip, &current);
                }
                Tip::Tombstone => set_sent(&store, &tip, ""),
                Tip::Unknown => {}
            }
            store.conn().execute("DELETE FROM hub_outbox", []).unwrap();

            mark_for_reconciliation(&store).unwrap();
            let listed = pending_entry(&store, &tip)
                .unwrap()
                .map(|row| row.supersedes)
                .unwrap_or_default();
            let expected: Vec<String> = if appended {
                vec![old.clone()]
            } else {
                Vec::new()
            };
            assert_eq!(listed, expected, "{case}");

            // What the push then does with the tip's row.
            let Some(p) = pending_entry(&store, &tip).unwrap() else {
                // Short-term, no record, nothing to replace: not looked at.
                assert!(!appended, "{case}");
                continue;
            };
            let resolution = resolve(&store, &p, true).unwrap();
            let old_is_held = old_sent.is_some_and(|hash| !hash.is_empty());
            match (&resolution, tip_sent) {
                // Held with its current content and nothing to replace.
                (Resolution::Nothing, Tip::Current) => assert!(!old_is_held, "{case}"),
                (
                    Resolution::Upsert {
                        replaced,
                        unsettled,
                        ..
                    },
                    _,
                ) => {
                    // Sent again although its content is unchanged, naming
                    // the id the hub holds; or sent because the list or a
                    // tombstone makes it eligible, naming nothing.
                    let names: Vec<String> = if old_is_held {
                        vec![old.clone()]
                    } else {
                        Vec::new()
                    };
                    assert_eq!(replaced, &names, "{case}");
                    assert_eq!(
                        !unsettled.is_empty(),
                        old_sent == Some(MAYBE_HASH),
                        "{case}"
                    );
                }
                _ => panic!("{case}: unexpected resolution"),
            }
            settle(&store, &p, &resolution, Some(PushStatus::Stored)).unwrap();
            // A replaced id the hub held ends as a tombstone (its row
            // exists); one that was only "may hold" keeps that for an item
            // of its own; anything else is as it was.
            let after = match old_sent {
                Some("h") => Some(String::new()),
                other => other.map(str::to_string),
            };
            assert_eq!(sent(&store, &old), after, "{case}");
        }
    }

    /// When the marking appends to a tip whose stored list cannot be read,
    /// or holds things that are not ids, it says so as the repair of such a
    /// list does: one WARN line, without the value and without an id. A
    /// list it does not have to write is left as it is, silently.
    #[test]
    fn a_reconciliation_that_rewrites_a_damaged_list_logs_one_warning() {
        const LINE: &str =
            "hub outbox entry held an unreadable supersedes list; read as empty and reset";
        for damaged in [
            "'not json secret-list-value'",
            "'[\"secret-list-value\", 7]'",
        ] {
            let store = enabled_store();
            let old = ltm(&store, "old");
            let tip = stm(&store, "tip");
            store
                .conn()
                .execute(
                    "UPDATE memories SET superseded_by = ?2 WHERE id = ?1",
                    rusqlite::params![old, tip],
                )
                .unwrap();
            queue(&store, &tip, false, &[]);
            set_supersedes_sql(&store, &tip, damaged);
            let seq = seq_of(&store, &tip);
            let (_, log) = logged(|| mark_for_reconciliation(&store).unwrap());
            assert_eq!(log.matches("WARN").count(), 1, "{damaged}: {log}");
            assert!(log.contains(LINE), "{damaged}: {log}");
            for secret in ["secret-list-value", old.as_str(), tip.as_str()] {
                assert!(!log.contains(secret), "{secret:?} in a log line: {log}");
            }
            let row = entry(&store, &tip);
            assert!(!row.supersedes_unreadable);
            assert!(
                row.supersedes.contains(&old),
                "{damaged}: {:?}",
                row.supersedes
            );
            assert_eq!(seq_of(&store, &tip), seq);

            // Nothing to append: a mixed list that already names the id
            // stays as it is, and nothing is logged.
            let mixed = format!("'[7, \"{old}\"]'");
            set_supersedes_sql(&store, &tip, &mixed);
            let stored = stored_supersedes(&store, &tip);
            let (_, log) = logged(|| mark_for_reconciliation(&store).unwrap());
            assert_eq!(log.matches("WARN").count(), 0, "{log}");
            assert_eq!(stored_supersedes(&store, &tip), stored);
        }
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

    /// A value of `ever_enabled` that is not the text `1` must not switch
    /// the notes off: a forget would then write no flag, and the hub would
    /// get a plain `withdraw`. Whatever the row holds, except the text
    /// `0`, reads as enabled.
    #[test]
    fn a_damaged_ever_enabled_still_records_every_note() {
        for damaged in [
            rusqlite::types::Value::Blob(vec![0xff, 0x00]),
            rusqlite::types::Value::Blob(b"1".to_vec()),
            rusqlite::types::Value::Text("yes".into()),
            rusqlite::types::Value::Text(String::new()),
            rusqlite::types::Value::Text("1 ".into()),
        ] {
            let store = SqliteStore::in_memory().unwrap();
            let conn = store.conn();
            conn.execute(
                "INSERT INTO hub_state (key, value) VALUES ('ever_enabled', ?1)",
                rusqlite::params![damaged],
            )
            .unwrap();

            // A forget of a memory the hub holds is flagged, and the next
            // resolve says `forget`.
            let held = ltm(&store, "held");
            set_sent(&store, &held, "h");
            store.delete_forgetting(&held).unwrap();
            let p = entry(&store, &held);
            assert!(p.forgotten, "{damaged:?}");
            assert!(
                matches!(
                    resolve(&store, &p, false).unwrap(),
                    Resolution::Forget { .. }
                ),
                "{damaged:?}"
            );

            // A supersede and a resurrection are noted.
            let old = ltm(&store, "old");
            set_sent(&store, &old, "h");
            let survivor = stm(&store, "new");
            note_superseded(conn, &old, &survivor);
            assert_eq!(entry(&store, &survivor).supersedes, [old.clone()]);
            let victim = ltm(&store, "victim");
            set_sent(&store, &victim, "h");
            let predecessor = stm(&store, "predecessor");
            note_resurrected(conn, &victim, &predecessor);
            assert_eq!(entry(&store, &predecessor).supersedes, [victim]);
        }
    }

    /// No row, and the text `0`, read as never enabled: the notes write
    /// nothing.
    #[test]
    fn without_an_ever_enabled_row_or_with_zero_the_notes_do_nothing() {
        for stored in [None, Some("0")] {
            let store = SqliteStore::in_memory().unwrap();
            let conn = store.conn();
            if let Some(value) = stored {
                state::set(conn, state::KEY_EVER_ENABLED, value).unwrap();
            }
            let held = ltm(&store, "held");
            set_sent(&store, &held, "h");
            store.delete_forgetting(&held).unwrap();
            let old = ltm(&store, "old");
            set_sent(&store, &old, "h");
            let survivor = stm(&store, "new");
            note_superseded(conn, &old, &survivor);
            note_resurrected(conn, &old, &survivor);
            assert_eq!(pending_count(&store).unwrap(), 0, "{stored:?}");
        }
    }

    /// The `ever_enabled` row was removed while the switch is on (or holds
    /// `0`, which nothing writes): the switch alone says the hub is in
    /// use, and a forget of a held memory is still flagged.
    #[test]
    fn a_lost_ever_enabled_row_still_flags_a_forget_while_the_switch_is_on() {
        for ever in [None, Some("0")] {
            let store = enabled_store();
            let conn = store.conn();
            let held = ltm(&store, "held");
            set_sent(&store, &held, "h");
            conn.execute("DELETE FROM hub_state WHERE key = 'ever_enabled'", [])
                .unwrap();
            if let Some(value) = ever {
                state::set(conn, state::KEY_EVER_ENABLED, value).unwrap();
            }
            assert!(state::ever_enabled(conn).unwrap(), "{ever:?}");

            store.delete_forgetting(&held).unwrap();
            let p = entry(&store, &held);
            assert!(p.forgotten, "{ever:?}");
            assert!(
                matches!(
                    resolve(&store, &p, false).unwrap(),
                    Resolution::Forget { .. }
                ),
                "{ever:?}"
            );
            // The other notes are gated the same way.
            let old = ltm(&store, "old");
            set_sent(&store, &old, "h");
            let survivor = stm(&store, "new");
            note_superseded(conn, &old, &survivor);
            assert_eq!(entry(&store, &survivor).supersedes, [old]);
        }
        // A switch that is not the text `1` says nothing.
        for switch in ["0", "yes"] {
            let store = SqliteStore::in_memory().unwrap();
            state::set(store.conn(), state::KEY_ENABLED, switch).unwrap();
            assert!(!state::ever_enabled(store.conn()).unwrap(), "{switch}");
        }
    }

    /// A page of the walk is read off the `(seq, memory_id)` index, in
    /// order, without sorting.
    #[test]
    fn paging_the_outbox_reads_the_seq_and_id_index_without_a_sort() {
        let store = enabled_store();
        for n in 0..50 {
            ltm(&store, &format!("memory {n}"));
        }
        store.conn().execute_batch("ANALYZE").unwrap();
        for after in [None, Some(7i64)] {
            let plan: Vec<String> = store
                .conn()
                .prepare(&format!("EXPLAIN QUERY PLAN {PENDING_AFTER_SQL}"))
                .unwrap()
                .query_map(rusqlite::params![50i64, after, "m", 200i64], |row| {
                    row.get(3)
                })
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            let plan = plan.join(" | ");
            println!("paging plan (after {after:?}): {plan}");
            assert!(plan.contains("idx_hub_outbox_seq_id"), "{plan}");
            assert!(!plan.contains("TEMP B-TREE"), "{plan}");
        }
    }

    /// The rows of a page that need nothing are settled together, each
    /// still by the `seq` that was read: one marked again since stays.
    #[test]
    fn rows_settled_together_keep_the_one_that_was_marked_again() {
        let store = enabled_store();
        let ids = [ltm(&store, "one"), ltm(&store, "two"), ltm(&store, "three")];
        // A tombstone whose memory is gone goes with its settled row.
        let gone = "gone-and-withdrawn";
        set_sent(&store, gone, "");
        mark_dirty(store.conn(), gone).unwrap();
        let kept_tombstone = "gone-and-marked-again";
        set_sent(&store, kept_tombstone, "");
        mark_dirty(store.conn(), kept_tombstone).unwrap();
        let read: Vec<Pending> = pending(&store, 100).unwrap();
        assert_eq!(read.len(), 5);
        // Marked again between the read and the settle.
        mark_dirty(store.conn(), &ids[1]).unwrap();
        mark_dirty(store.conn(), kept_tombstone).unwrap();

        IMMEDIATE_BEGINS.with(|count| count.set(0));
        assert!(settle_nothing(&store, &read).unwrap().is_empty());
        assert_eq!(IMMEDIATE_BEGINS.with(std::cell::Cell::get), 1);
        let mut left: Vec<String> = pending(&store, 100)
            .unwrap()
            .into_iter()
            .map(|p| p.memory_id)
            .collect();
        left.sort();
        let mut expected = vec![ids[1].clone(), kept_tombstone.to_string()];
        expected.sort();
        assert_eq!(left, expected);
        assert!(matches!(
            sent_state(store.conn(), gone).unwrap(),
            Sent::Unknown
        ));
        assert!(matches!(
            sent_state(store.conn(), kept_tombstone).unwrap(),
            Sent::Tombstone
        ));
        // Nothing to settle: no transaction.
        assert!(settle_nothing(&store, &[]).unwrap().is_empty());
        assert_eq!(IMMEDIATE_BEGINS.with(std::cell::Cell::get), 1);
    }

    /// The write lock is held by another connection: the page's settle
    /// fails for that, and so would every row's own. It is returned as the
    /// error it is, after the one attempt, not retried row by row (each
    /// retry would wait out the busy timeout) and not taken for rows that
    /// cannot be settled.
    #[test]
    fn a_settle_that_finds_the_database_locked_is_not_retried_row_by_row() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memories.db");
        let store = SqliteStore::new(&path, "test-model", 3072).unwrap();
        state::set(store.conn(), state::KEY_ENABLED, "1").unwrap();
        for n in 0..5 {
            ltm(&store, &format!("memory {n}"));
        }
        let read: Vec<Pending> = pending(&store, 100).unwrap();
        assert_eq!(read.len(), 5);
        let writer = Connection::open(&path).unwrap();
        writer.execute_batch("BEGIN IMMEDIATE").unwrap();
        store
            .conn()
            .busy_timeout(std::time::Duration::ZERO)
            .unwrap();

        IMMEDIATE_BEGINS.with(|count| count.set(0));
        let settled = settle_nothing(&store, &read);
        assert!(
            matches!(
                &settled,
                Err(crate::types::error::ReinError::Database(
                    rusqlite::Error::SqliteFailure(failure, _)
                )) if failure.code == rusqlite::ErrorCode::DatabaseBusy
            ),
            "{:?}",
            settled.map(|failed| failed.len())
        );
        assert_eq!(IMMEDIATE_BEGINS.with(std::cell::Cell::get), 1);
        writer.execute_batch("ROLLBACK").unwrap();
        assert_eq!(pending_count(&store).unwrap(), 5, "nothing was moved");
        assert!(settle_nothing(&store, &read).unwrap().is_empty());
        assert_eq!(pending_count(&store).unwrap(), 0);
    }
}
