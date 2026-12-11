//! Hub sync, hub side: a database that receives what devices push.
//!
//! Schema version 7 (`store/schema.rs`, `create_hub_server_tables`) adds
//! the tables; every database has them, empty. `rein hub server enable`
//! makes a database a hub by writing `hub_state.role`. A database is a
//! device (`rein hub enable`) or a hub, never both: on one that is both,
//! the outbox triggers would queue every derived memory for upload.
//!
//! Whether a database is a hub is asked through [`is_hub`] only.
//!
//! This file holds the role and what the `rein hub server` commands do, as
//! plain functions over a store and a config; printing is left to the
//! callers.
//! [`derive`] computes the one memory a group of identical uploads stands
//! for, without touching the store. [`ingest`] applies what a device
//! pushed: the upload records and, in the same transaction, the derived
//! memories. [`operate`] is what the operator removes: one upload, all of
//! a revoked device, or everything ([`disable`] with `purge`). [`origin`]
//! answers who uploaded a memory, and [`verify`] checks every memory
//! against its uploads.
//!
//! On a hub every ordinary write of a memory refuses
//! ([`refuse_memory_write`], asked by `SqliteStore::guard_memory_write`);
//! `store/derived.rs`, called by [`ingest`] (for itself and for
//! [`operate`]) only, is the one path that writes them.

pub mod derive;
pub mod devices;
#[cfg(test)]
mod e2e_tests;
#[cfg(test)]
mod guard_tests;
pub mod ingest;
pub mod operate;
pub mod origin;
#[cfg(test)]
mod scrub_tests;
pub mod vectors;

use crate::config::ReinConfig;
use crate::hub::{outbox, state};
use crate::store::schema::HUB_SERVER_TABLES;
use crate::store::SqliteStore;
use crate::types::error::{ReinError, ReinResult};
use rusqlite::Connection;
use serde::Serialize;

/// What `hub_state.role` holds on a hub.
pub const ROLE_SERVER: &str = "server";

/// The tables whose rows make a database a hub whatever `role` says.
const HUB_ROW_TABLES: [&str; 3] = ["hub_devices", "hub_uploads", "hub_groups"];

/// What `rein hub enable` says on a database that is a hub.
pub const IS_A_HUB: &str = "this database is a hub (`rein hub server enable`): a database is a \
device or a hub, never both. Nothing was changed";

const DEVICE_SYNC_USED: &str = "hub sync to another hub is or was enabled on this database \
(`rein hub enable`), or its tables still hold what was sent or is waiting to be sent: a database \
is a device or a hub, never both. Nothing was changed. Use a new, empty database for the hub";
const NOT_EMPTY: &str = "this database holds memories or unfinished merge jobs. A hub database \
is dedicated to the hub and starts empty: use a new database. Nothing was changed";
const QUEUE_PENDING: &str = "the hook queue of this database holds jobs that are not stored \
yet. A hub database is dedicated to the hub and starts empty: use a new database. Nothing was \
changed";
const QUEUE_UNREADABLE: &str = "the hook queue of this database cannot be read, so rein cannot \
tell that nothing is waiting to be stored. Nothing was changed";
const TABLES_MISSING: &str = "a hub server table is missing from this database, and rein does \
not recreate one: an empty table would say the devices uploaded nothing. Nothing was changed. \
Restore the database from a backup, or use a new one";
const STILL_HOLDS_ROWS: &str = "this hub still holds devices, upload records or derived \
groups, so the database stays a hub. Nothing was changed";
const NOTHING_TO_VERIFY: &str = "this database is not a hub: it has no upload records to check \
its memories against";
/// What `rein hub server verify` ends with when the report is not clean.
pub const VERIFY_NOT_CLEAN: &str = "the memories of this hub are not what its upload records \
derive to";
pub(crate) const DEVICES_ACTIVE: &str =
    "this hub has devices that are not revoked. `--purge` removes what \
every device uploaded: revoke each device first (`rein hub device revoke`). Nothing was changed";

/// Every sentence a `rein hub server` command refuses with by its own
/// decision. Each is fixed text that names no path, id or stored value;
/// [`render_failure`] shows these, and only these, as they are.
pub const SERVER_REFUSALS: [&str; 8] = [
    DEVICE_SYNC_USED,
    NOT_EMPTY,
    QUEUE_PENDING,
    QUEUE_UNREADABLE,
    TABLES_MISSING,
    STILL_HOLDS_ROWS,
    DEVICES_ACTIVE,
    NOTHING_TO_VERIFY,
];

/// Whether this database is a hub, as every guard and both refusals decide
/// it: `hub_state.role` has a row, or `hub_devices`, `hub_uploads` or
/// `hub_groups` holds one.
///
/// It fails safe. A `role` row counts whatever it holds (`rein hub server
/// enable` writes `server`, and `disable` removes the row), so a damaged
/// value does not switch the guards off; and a lost `role` does not either
/// while a device, an upload record or a group exists. A hub server table
/// that is missing holds no row and is not an error: this is asked on the
/// way to ordinary memory writes, which must not depend on those tables.
/// Any other failure is returned, a database without `hub_state` included.
pub fn is_hub(conn: &Connection) -> ReinResult<bool> {
    if state::read(conn, state::KEY_ROLE)?.is_some() {
        return Ok(true);
    }
    let missing = missing_tables(conn)?;
    for table in HUB_ROW_TABLES {
        if !missing.contains(&table) && has_rows(conn, table)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// What every ordinary write of a memory says on a hub. Fixed text: it names
/// no id, path or stored value.
pub const HUB_REFUSES_WRITE: &str = "this database is a hub: its memories are derived from what \
devices upload, so nothing can be stored, changed, merged or removed here. Nothing was changed. \
Store, change or forget the memory on the device that uploaded it";

/// The error of [`refuse_memory_write`] (kind `Conflict`: the request
/// cannot be carried out in the state this database is in).
pub fn write_refusal() -> ReinError {
    ReinError::Config(HUB_REFUSES_WRITE.into()).with_kind(crate::types::OpsErrorKind::Conflict)
}

/// Whether `error` is [`write_refusal`].
pub fn is_write_refusal(error: &ReinError) -> bool {
    match error {
        ReinError::Config(text) => text == HUB_REFUSES_WRITE,
        ReinError::Kinded { inner, .. } => is_write_refusal(inner),
        _ => false,
    }
}

/// [`is_hub`] as the memory write paths ask it: the same answer in one
/// statement on a database that has every hub table, which is every
/// database this build opened. Nothing is cached, on the connection or
/// anywhere else: each call reads what is committed (or written in the
/// caller's transaction), so a role written by another process counts for
/// the next write.
///
/// When the statement cannot run because a table is missing, the answer
/// comes from [`is_hub_with_missing_tables`] (up to five statements, on a
/// damaged database only).
pub fn is_hub_for_write(conn: &Connection) -> ReinResult<bool> {
    const SQL: &str = "SELECT EXISTS (SELECT 1 FROM hub_state WHERE key = 'role')
                           OR EXISTS (SELECT 1 FROM hub_devices)
                           OR EXISTS (SELECT 1 FROM hub_uploads)
                           OR EXISTS (SELECT 1 FROM hub_groups)";
    #[cfg(test)]
    WRITE_CHECKS.with(|count| count.set(count.get() + 1));
    let asked = conn
        .prepare_cached(SQL)
        .and_then(|mut stmt| stmt.query_row([], |row| row.get(0)));
    match asked {
        Ok(hub) => Ok(hub),
        // Preparing fails like this, and so does running a cached
        // statement after a table went away.
        Err(rusqlite::Error::SqliteFailure(_, Some(message)))
            if message.contains("no such table") =>
        {
            is_hub_with_missing_tables(conn)
        }
        Err(error) => Err(error.into()),
    }
}

/// [`is_hub_for_write`] on a database that lacks one of the four tables it
/// reads. A missing hub server table holds no row, as for [`is_hub`]. A
/// missing `hub_state` holds no `role`, which is what the next open leaves
/// behind too (`heal_hub_tables` recreates the table empty): the rows of
/// the three tables still decide, so a hub with a device, an upload record
/// or a group stays one. (With the outbox triggers in place a write to
/// `memories` fails on a missing `hub_state` anyway; without them, hub sync
/// promises that the write works.)
fn is_hub_with_missing_tables(conn: &Connection) -> ReinResult<bool> {
    let has_state: bool = conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'hub_state')",
        [],
        |row| row.get(0),
    )?;
    if has_state {
        return is_hub(conn);
    }
    let missing = missing_tables(conn)?;
    for table in HUB_ROW_TABLES {
        if !missing.contains(&table) && has_rows(conn, table)? {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
thread_local! {
    /// How often this thread asked [`is_hub_for_write`].
    pub(crate) static WRITE_CHECKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Fails with [`write_refusal`] on a hub ([`is_hub_for_write`]).
pub fn refuse_memory_write(conn: &Connection) -> ReinResult<()> {
    if is_hub_for_write(conn)? {
        return Err(write_refusal());
    }
    Ok(())
}

/// Whether `table` holds a row. `table` is one of this module's constants.
fn has_rows(conn: &Connection, table: &'static str) -> ReinResult<bool> {
    Ok(conn.query_row(
        &format!("SELECT EXISTS (SELECT 1 FROM {table})"),
        [],
        |row| row.get(0),
    )?)
}

/// The hub server tables this database does not have, in name order. Empty
/// when all five exist. Nothing recreates a missing one.
pub fn missing_tables(conn: &Connection) -> ReinResult<Vec<&'static str>> {
    let mut stmt = conn.prepare(
        "SELECT name FROM sqlite_master
          WHERE type = 'table'
            AND name IN ('hub_audit', 'hub_devices', 'hub_groups',
                         'hub_upload_contributors', 'hub_uploads')",
    )?;
    let present = stmt
        .query_map([], |row| row.get(0))?
        .collect::<Result<Vec<String>, _>>()?;
    Ok(HUB_SERVER_TABLES
        .into_iter()
        .filter(|table| !present.iter().any(|have| have == table))
        .collect())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServerEnableOutcome {
    /// The database was a hub before this call.
    pub already: bool,
}

/// Makes this database a hub: writes `hub_state.role`.
///
/// Refused, with nothing written, when
/// - device-side hub sync is or was enabled here (`state::ever_enabled`),
///   or `hub_sent` or `hub_outbox` holds a row;
/// - a hub server table is missing (none is recreated);
/// - the database is not a hub yet and is not empty: `memories` or
///   `pending_grayzone_jobs` holds a row, or one of the file queues of this
///   config's database holds a job (or cannot be read).
///
/// On a database that already is a hub ([`is_hub`]) the emptiness checks
/// are skipped, since its memories are the derived ones, and the role is
/// written again, which restores one that was lost. The marker of a
/// recreated hub table (`hub_state.healed_at`) is removed. The checks and
/// the writes are one transaction.
pub fn enable(store: &SqliteStore, config: &ReinConfig) -> ReinResult<ServerEnableOutcome> {
    let conn = store.conn();
    let refuse = |text: &str| ReinError::Config(text.into());
    outbox::in_transaction(conn, || {
        if state::ever_enabled(conn)?
            || has_rows(conn, "hub_sent")?
            || has_rows(conn, "hub_outbox")?
        {
            return Err(refuse(DEVICE_SYNC_USED));
        }
        if !missing_tables(conn)?.is_empty() {
            return Err(refuse(TABLES_MISSING));
        }
        let already = is_hub(conn)?;
        if !already {
            if has_rows(conn, "memories")? || has_rows(conn, "pending_grayzone_jobs")? {
                return Err(refuse(NOT_EMPTY));
            }
            match crate::extract::hooks::queue::pending_job_lines(config) {
                Ok(0) => {}
                Ok(_) => return Err(refuse(QUEUE_PENDING)),
                Err(error) => {
                    tracing::debug!(error = %error, "hook queue could not be read");
                    return Err(refuse(QUEUE_UNREADABLE));
                }
            }
        }
        state::set(conn, state::KEY_ROLE, ROLE_SERVER)?;
        // The marker an open leaves when it recreates a hub table: on a
        // hub this command is what answers it.
        state::remove(conn, state::KEY_HEALED_AT)?;
        Ok(ServerEnableOutcome { already })
    })
}

impl ServerEnableOutcome {
    /// What `rein hub server enable` prints.
    pub fn render(&self) -> String {
        let mut out = String::from(if self.already {
            "This database already was a hub; its role was written again.\n"
        } else {
            "This database is now a hub.\n"
        });
        out.push_str(
            "A hub database is dedicated to the hub: its memories are derived from what devices \
             upload, and `rein hub enable` is refused on it.\n",
        );
        out
    }
}

/// What `rein hub server disable` prints when nothing was purged.
pub const DISABLED_TEXT: &str = "This database is no longer a hub.\n";

/// What `rein hub server disable --purge` removed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HubPurge {
    pub devices: usize,
    /// Upload records with text.
    pub uploads_held: usize,
    /// Records of withdrawn or forgotten uploads.
    pub removal_records: usize,
    /// Derived memories that were removed.
    pub memories_removed: usize,
    /// Memories no group stood behind (`rein hub server verify` reports
    /// them): left in place, ordinary memories from now on.
    pub memories_left: usize,
}

/// What [`disable`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DisableOutcome {
    /// What was removed, for a disable with `purge`.
    pub purged: Option<HubPurge>,
}

impl DisableOutcome {
    /// What `rein hub server disable` prints.
    pub fn render(&self) -> String {
        let Some(purged) = self.purged else {
            return DISABLED_TEXT.to_string();
        };
        let mut out = format!(
            "Removed {} devices, {} uploads, {} records of removed uploads and {} derived \
             memories. The audit rows were kept.\n",
            purged.devices, purged.uploads_held, purged.removal_records, purged.memories_removed
        );
        if purged.memories_left > 0 {
            out.push_str(&format!(
                "{} memories that no upload stood behind were left in place; they are ordinary \
                 memories now.\n",
                purged.memories_left
            ));
        }
        out.push_str(DISABLED_TEXT);
        out
    }
}

/// Takes the hub role off this database: removes `hub_state.role`,
/// whatever it holds. On a database that is not a hub it does nothing.
///
/// Without `purge` it is refused while `hub_devices`, `hub_uploads` or
/// `hub_groups` holds a row: those rows keep the database a hub for
/// [`is_hub`], so a disable that left them would change nothing but the
/// report.
///
/// With `purge` those rows are removed first, in the same transaction as
/// the role: every derived memory (the memory of each row of
/// `hub_groups`), every upload record and contributor, every group and
/// every device. `hub_audit` is kept, with one more `purge` row per device
/// that had upload records; its rows name devices by id only from then on.
/// A memory no group stands behind is not touched and is counted. It is
/// refused while a device is not revoked, so that nothing is being
/// received while everything is removed. Afterwards the side indexes are
/// brought up to date and the scrub measures of a forget run
/// (`ingest::scrub_after_forget`).
pub fn disable(store: &SqliteStore, purge: bool) -> ReinResult<DisableOutcome> {
    let conn = store.conn();
    if purge {
        return operate::purge_hub(store).map(|purged| DisableOutcome {
            purged: Some(purged),
        });
    }
    outbox::in_transaction(conn, || {
        let missing = missing_tables(conn)?;
        for table in HUB_ROW_TABLES {
            if !missing.contains(&table) && has_rows(conn, table)? {
                return Err(ReinError::Config(STILL_HOLDS_ROWS.into()));
            }
        }
        state::remove(conn, state::KEY_ROLE)?;
        Ok(DisableOutcome::default())
    })
}

/// Derives every group again from its held uploads and compares the result
/// with the stored memory ([`ingest::verify`]): what `rein hub server
/// verify` reports. Reads only; nothing is repaired.
///
/// Refused on a database that is not a hub and when a hub server table is
/// missing.
pub fn verify(store: &SqliteStore) -> ReinResult<ingest::VerifyReport> {
    let conn = store.conn();
    if !missing_tables(conn)?.is_empty() {
        return Err(ReinError::Config(TABLES_MISSING.into()));
    }
    if !is_hub(conn)? {
        return Err(ReinError::Config(NOTHING_TO_VERIFY.into()));
    }
    ingest::verify(store)
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct ServerStatus {
    /// What [`is_hub`] says.
    pub is_hub: bool,
    /// Whether `hub_state.role` has a row. False while `is_hub` is true
    /// means the role was lost and the tables' rows keep the database a hub.
    pub role_set: bool,
    pub devices_active: usize,
    pub devices_revoked: usize,
    /// Upload records that hold text.
    pub uploads_held: usize,
    /// Upload records of withdrawn or forgotten uploads (no text).
    pub uploads_removed: usize,
    pub groups: usize,
    /// Hub server tables this database does not have.
    pub missing_tables: Vec<&'static str>,
    /// Index and scrub work that is recorded as still to do
    /// ([`ingest::pending`]).
    pub pending: ingest::Settled,
}

/// What `rein hub server status` reports. Reads only; a missing hub server
/// table is named and counted as empty.
pub fn status(store: &SqliteStore) -> ReinResult<ServerStatus> {
    let conn = store.conn();
    let missing_tables = missing_tables(conn)?;
    let count = |table: &'static str, sql: &str| -> ReinResult<usize> {
        if missing_tables.contains(&table) {
            return Ok(0);
        }
        let n: i64 = conn.query_row(sql, [], |row| row.get(0))?;
        Ok(usize::try_from(n).unwrap_or(0))
    };
    Ok(ServerStatus {
        is_hub: is_hub(conn)?,
        role_set: state::read(conn, state::KEY_ROLE)?.is_some(),
        devices_active: count(
            "hub_devices",
            "SELECT COUNT(*) FROM hub_devices WHERE revoked_at IS NULL",
        )?,
        devices_revoked: count(
            "hub_devices",
            "SELECT COUNT(*) FROM hub_devices WHERE revoked_at IS NOT NULL",
        )?,
        uploads_held: count(
            "hub_uploads",
            "SELECT COUNT(*) FROM hub_uploads WHERE state = 'held'",
        )?,
        uploads_removed: count(
            "hub_uploads",
            "SELECT COUNT(*) FROM hub_uploads WHERE state IS NOT 'held'",
        )?,
        groups: count("hub_groups", "SELECT COUNT(*) FROM hub_groups")?,
        missing_tables,
        pending: ingest::pending(conn),
    })
}

impl ServerStatus {
    /// What `rein hub server status` prints.
    pub fn render(&self) -> String {
        let mut out = String::new();
        if !self.is_hub {
            out.push_str("This database is not a hub (`rein hub server enable` makes it one).\n");
        } else {
            out.push_str("This database is a hub.\n");
            if !self.role_set {
                out.push_str(
                    "Its role setting is missing; the rows in its hub tables keep it a hub. \
                     `rein hub server enable` writes the role again.\n",
                );
            }
        }
        if self.is_hub || !self.missing_tables.is_empty() {
            out.push_str(&format!(
                "Devices: {} active, {} revoked.\n",
                self.devices_active, self.devices_revoked
            ));
            out.push_str(&format!(
                "Uploads: {} held, {} removed (no text kept).\n",
                self.uploads_held, self.uploads_removed
            ));
            out.push_str(&format!("Derived groups: {}.\n", self.groups));
        }
        if !self.missing_tables.is_empty() {
            out.push_str(&format!(
                "Missing hub server tables: {}. rein does not recreate them; restore the \
                 database from a backup.\n",
                self.missing_tables.join(", ")
            ));
        }
        out.push_str(&ingest::render_left(&self.pending, self.is_hub));
        out
    }
}

/// The warning for a hub whose `role` setting is gone ([`is_hub`] still
/// says hub, by the rows in its tables).
pub const ROLE_LOST: &str = "the hub tables hold devices, uploads or groups, but the setting \
that makes this database a hub is missing. The rows keep it a hub; `rein hub server enable` \
writes the setting again";

/// The warning on a hub while `hub_state.healed_at` exists: an open of the
/// database recreated a missing `hub_state`, `hub_outbox` or `hub_sent`,
/// empty. [`enable`] removes the marker.
pub const TABLES_RECREATED_ON_HUB: &str = "a missing hub table was recreated empty when the \
database was opened; if it was the settings table, the setting that makes this database a hub \
went with it. `rein hub server enable` writes it again and clears this warning";

/// What `rein doctor` says about the `[server].allowed_hosts` of a hub
/// that lists no host.
pub const ALLOWED_HOSTS_EMPTY: &str = "`[server].allowed_hosts` names no host: a device that \
reaches this hub under another host name than the one it listens on (through a TLS proxy or a \
tunnel) is refused until that name is listed";

/// Why the HTTP server does not start on a hub under the `loopback_only`
/// or `public` auth policy, and what `rein doctor` reports for a hub whose
/// config resolves to one of the two. Fixed text.
///
/// Both policies trust a caller by where it connects from. A hub is
/// reached by other machines, usually through a TLS proxy or a tunnel on
/// the same host, and to the server every caller behind such a proxy
/// connects from loopback.
pub const HUB_NEEDS_AUTH: &str = "this database is a hub, and a hub is not served under \
`[server].auth = \"loopback_only\"` or `\"public\"`: behind a TLS proxy or tunnel on the same \
host every remote caller would count as local. A hub needs `[server].auth = \
\"bearer_required\"` (with REIN_HTTP_TOKEN) or `\"oauth\"`";

/// Why the HTTP server does not start under `loopback_only` or `public`
/// when the database could not be asked whether it is a hub. Fixed text.
///
/// This also meets a database that is no hub: one another process held
/// for the five seconds the question waits, or one that cannot be opened
/// or read at all, which fails at once. The server cannot tell either
/// apart from a hub in the same state, and does not start on a guess.
pub const HUB_UNKNOWN: &str = "the database could not be opened or read to see whether it is a \
hub (the server waited up to five seconds for a database another process holds), and under \
`[server].auth = \"loopback_only\"` or `\"public\"` the server does not start without knowing: \
a hub needs `\"bearer_required\"` or `\"oauth\"`. If another rein process is at work on the \
database (a `rein gc`, a migration after an upgrade), wait for it and start the server again; \
`rein doctor` says whether the database can be opened. A database that is no hub starts as \
before once it can be read";

/// Whether `policy` asks every caller for a credential, which is what a
/// hub needs ([`HUB_NEEDS_AUTH`]).
pub fn policy_serves_a_hub(policy: crate::auth::AuthPolicy) -> bool {
    matches!(
        policy,
        crate::auth::AuthPolicy::BearerRequired | crate::auth::AuthPolicy::OAuth
    )
}

/// Why the HTTP server must not start with `config` under `policy`, if
/// there is a reason: [`HUB_NEEDS_AUTH`] when the database is a hub and
/// the policy is `loopback_only` or `public`, [`HUB_UNKNOWN`] when under
/// one of those two the database is there and could not be asked.
///
/// Asked through a read-only connection of its own that initialises
/// nothing, so a database file that is not there yet (a first start) is
/// not created and is no hub. (The database file is not written. Next to
/// a database in WAL mode SQLite may create the `-wal` and `-shm` files
/// when they are missing: a reader needs the shared-memory file.) Whether it is a hub is asked the way every
/// write path asks ([`is_hub_for_write`]): the role row, or a row in a
/// hub server table, so a hub that lost its role setting stays one.
///
/// Checked when the server starts. A database that is made a hub while a
/// server under one of the two policies is running is not noticed until
/// that server is started again; `rein doctor` reports it
/// ([`diagnose`]).
pub fn start_refusal(config: &ReinConfig, policy: crate::auth::AuthPolicy) -> Option<&'static str> {
    if policy_serves_a_hub(policy) {
        return None;
    }
    let path = config.resolve_db_path();
    if path.to_str() == Some(":memory:") || !path.exists() {
        return None;
    }
    let asked = (|| -> ReinResult<bool> {
        let conn = Connection::open_with_flags(
            &path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        is_hub_for_write(&conn)
    })();
    match asked {
        Ok(false) => None,
        Ok(true) => Some(HUB_NEEDS_AUTH),
        Err(error) => {
            // The error's text can name the database's path.
            tracing::debug!(error = %error, "the hub role could not be read at start");
            Some(HUB_UNKNOWN)
        }
    }
}

/// The status of the hub role with what is wrong with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerDiagnosis {
    pub status: ServerStatus,
    /// What makes the hub unsafe to run as configured. Fixed sentences.
    pub failures: Vec<String>,
    /// What needs the operator. Counts and table names; no id, no text.
    pub warnings: Vec<String>,
    /// Advice that is no fault. Only for a hub.
    pub hints: Vec<String>,
}

/// What `rein doctor` reports as `hub_server`. Reads only, with a fixed
/// number of statements: it does not derive the groups (`rein hub server
/// verify` does), it counts what can be seen without that.
///
/// Failure, on a hub: a config whose auth policy resolves to
/// `loopback_only` or `public` ([`HUB_NEEDS_AUTH`]); the HTTP server does
/// not start like that ([`start_refusal`]).
///
/// Warnings: a hub server table that is missing (nothing recreates it; a
/// push is answered 503 on a hub; ordinary memory writes do not depend on
/// it); on a hub, a lost role ([`ROLE_LOST`]), the marker of a recreated
/// hub table ([`TABLES_RECREATED_ON_HUB`]), memories no group stands
/// behind, groups whose memory row is gone or that no held upload belongs
/// to, held uploads without a group row, upload records of a device that
/// has no row, and revoked devices that still have upload records; on any
/// database, index or scrub work that is still recorded
/// ([`ingest::pending`]). Hint: [`ALLOWED_HOSTS_EMPTY`].
pub fn diagnose(store: &SqliteStore, config: &ReinConfig) -> ReinResult<ServerDiagnosis> {
    let status = status(store)?;
    let conn = store.conn();
    let mut failures = Vec::new();
    let mut warnings = Vec::new();
    let mut hints = Vec::new();
    if !status.missing_tables.is_empty() {
        let named: Vec<String> = status
            .missing_tables
            .iter()
            .map(|table| format!("`{table}`"))
            .collect();
        let (noun, verb) = if named.len() == 1 {
            ("table", "is")
        } else {
            ("tables", "are")
        };
        let on_a_hub = if status.is_hub {
            "a device's push is answered 503 until the database is restored from a backup; "
        } else {
            ""
        };
        warnings.push(format!(
            "the hub server {noun} {} {verb} missing: rein does not recreate one (an empty \
             table would say the devices uploaded nothing); {on_a_hub}ordinary memory writes do \
             not depend on it",
            named.join(", ")
        ));
    }
    // Also on a database that is no hub any more: `disable --purge` can
    // leave it.
    if let Some(what) = ingest::left_in_words(&status.pending) {
        warnings.push(format!(
            "{what}: finished by {}",
            ingest::finished_by(status.is_hub)
        ));
    }
    if !status.is_hub {
        return Ok(ServerDiagnosis {
            status,
            failures,
            warnings,
            hints,
        });
    }
    // A config whose policy does not resolve starts no server at all.
    if config
        .resolve_auth_policy()
        .is_ok_and(|policy| !policy_serves_a_hub(policy))
    {
        failures.push(HUB_NEEDS_AUTH.into());
    }
    if !status.role_set {
        warnings.push(ROLE_LOST.into());
    }
    // A row is a marker, whatever it holds.
    if state::read(conn, state::KEY_HEALED_AT)?.is_some() {
        warnings.push(TABLES_RECREATED_ON_HUB.into());
    }
    if status.missing_tables.is_empty() {
        let count =
            |sql: &str| -> ReinResult<i64> { Ok(conn.query_row(sql, [], |row| row.get(0))?) };
        let stray = count(
            "SELECT COUNT(*) FROM memories
              WHERE id NOT IN (SELECT memory_id FROM hub_groups)",
        )?;
        if stray > 0 {
            warnings.push(format!(
                "{stray} memories that no group of uploads stands behind (`rein hub server \
                 verify`)"
            ));
        }
        let groups = count(
            "SELECT COUNT(*) FROM (
                 SELECT g.group_key FROM hub_groups g
                  WHERE NOT EXISTS (SELECT 1 FROM memories m WHERE m.id = g.memory_id)
                 UNION
                 SELECT g.group_key FROM hub_groups g
                  WHERE NOT EXISTS (SELECT 1 FROM hub_uploads u
                                     WHERE u.group_key = g.group_key AND u.state = 'held')
                 UNION
                 SELECT u.group_key FROM hub_uploads u
                  WHERE u.state = 'held' AND u.group_key IS NOT NULL
                    AND NOT EXISTS (SELECT 1 FROM hub_groups g
                                     WHERE g.group_key = u.group_key))",
        )?;
        if groups > 0 {
            warnings.push(format!(
                "{groups} groups of uploads without the memory they derive to, or without \
                 uploads (`rein hub server verify`)"
            ));
        }
        let revoked_with_uploads = count(
            "SELECT COUNT(*) FROM hub_devices d
              WHERE d.revoked_at IS NOT NULL
                AND EXISTS (SELECT 1 FROM hub_uploads u WHERE u.device_id = d.device_id)",
        )?;
        if revoked_with_uploads > 0 {
            let devices = if revoked_with_uploads == 1 {
                "1 revoked device still has".to_string()
            } else {
                format!("{revoked_with_uploads} revoked devices still have")
            };
            warnings.push(format!(
                "{devices} upload records: they stay behind their memories, and no forget or \
                 edit reaches them, also not from the same machine added again under a new \
                 name, until `rein hub device purge <name>` (`rein hub device list` shows the \
                 revoked ones)"
            ));
        }
        let orphans = count(
            "SELECT COUNT(*) FROM hub_uploads
              WHERE device_id NOT IN (SELECT device_id FROM hub_devices)",
        )?;
        if orphans > 0 {
            warnings.push(format!(
                "{orphans} upload records belong to a device that has no row"
            ));
        }
    }
    if config
        .server
        .allowed_hosts
        .as_ref()
        .is_none_or(|hosts| hosts.iter().all(|host| host.trim().is_empty()))
    {
        hints.push(ALLOWED_HOSTS_EMPTY.into());
    }
    Ok(ServerDiagnosis {
        status,
        failures,
        warnings,
        hints,
    })
}

/// `text` as a hub command prints it when a device supplied it (an upload
/// id, an agent, a project): every control character, the Unicode line and
/// paragraph separators, and the characters that reorder or hide text
/// (bidirectional controls, zero-width characters, the byte order mark)
/// are written as `\u{..}`, and a backslash as two, so that what is shown
/// cannot move the cursor, start a line or pass for something else.
/// Nothing is changed in what is stored, and `--json` output is not
/// touched: JSON escapes control characters itself.
pub(crate) fn printable(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let hidden = c.is_control()
            || matches!(
                c,
                '\u{00ad}'
                    | '\u{061c}'
                    | '\u{180e}'
                    | '\u{200b}'..='\u{200f}'
                    | '\u{2028}'..='\u{202e}'
                    | '\u{2060}'..='\u{2069}'
                    | '\u{feff}'
                    | '\u{fff9}'..='\u{fffb}'
                    | '\u{e0000}'..='\u{e007f}'
            );
        if c == '\\' {
            out.push_str("\\\\");
        } else if hidden {
            out.push_str(&format!("\\u{{{:x}}}", u32::from(c)));
        } else {
            out.push(c);
        }
    }
    out
}

/// What a `rein hub server` command reports for a failure: its own refusals
/// ([`SERVER_REFUSALS`]) as they are, and for anything else what
/// [`crate::hub::admin::render_failure`] says, a fixed sentence with the
/// kind of the error and never its text. `command` is the subcommand's name
/// (`server enable`, `server disable`, `server status`).
pub fn render_failure(command: &'static str, error: &ReinError) -> String {
    if let ReinError::Config(text) = error {
        if SERVER_REFUSALS.contains(&text.as_str()) {
            return error.to_string();
        }
    }
    crate::hub::admin::render_failure(command, error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::hooks::queue;
    use crate::hub::admin::{self, EnableOptions};
    use crate::hub::push::TokenSource;
    use crate::hub::tests::memory;
    use crate::types::traits::MemoryStore;
    use crate::types::MemoryLayer;

    /// A config whose database path and buffer directory are inside a
    /// temporary directory, so the queue files the checks read are there.
    fn isolated_config() -> (ReinConfig, tempfile::TempDir) {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let mut config = ReinConfig::default();
        config.database.path = tmp.path().join("hub.db").to_string_lossy().into_owned();
        config.hooks.buffer_dir = tmp.path().join("buffer").to_string_lossy().into_owned();
        (config, tmp)
    }

    fn store() -> SqliteStore {
        SqliteStore::in_memory().unwrap()
    }

    fn device_enable(store: &SqliteStore) -> ReinResult<admin::EnableOutcome> {
        admin::enable_with(
            store,
            &ReinConfig::default(),
            &EnableOptions {
                hub_url: "https://hub.example".to_string(),
                allow_http: false,
                push_after_gc: true,
                moved: false,
                reset: false,
            },
            &TokenSource::Fixed(None),
        )
    }

    fn hub_state_rows(store: &SqliteStore) -> Vec<String> {
        store
            .conn()
            .prepare("SELECT key || '=' || quote(value) FROM hub_state ORDER BY key")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(|row| row.unwrap())
            .collect()
    }

    fn refusal(result: ReinResult<impl std::fmt::Debug>) -> String {
        match result {
            Err(ReinError::Config(text)) => text,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    const ONE_DEVICE: &str = "INSERT INTO hub_devices (device_id, name, token_hash, created_at)
                              VALUES ('d1', 'laptop', 'hash', 't')";
    const ONE_TOMBSTONE: &str =
        "INSERT INTO hub_uploads (device_id, origin_id, rev, state, received_at, removed_at)
         VALUES ('d1', 'o1', 1, 'withdrawn', 't', 't')";
    const ONE_GROUP: &str = "INSERT INTO hub_groups (group_key, memory_id) VALUES ('g', 'm')";

    #[test]
    fn a_fresh_database_is_not_a_hub_and_the_role_makes_it_one() {
        let store = store();
        assert!(!is_hub(store.conn()).unwrap());
        state::set(store.conn(), state::KEY_ROLE, ROLE_SERVER).unwrap();
        assert!(is_hub(store.conn()).unwrap());
    }

    /// A damaged role must not switch the guards off: a row with any value
    /// means hub.
    #[test]
    fn a_role_row_with_any_value_reads_as_hub() {
        for value in ["'device'", "''", "x'00ff'", "0"] {
            let store = store();
            store
                .conn()
                .execute(
                    &format!("INSERT INTO hub_state (key, value) VALUES ('role', {value})"),
                    [],
                )
                .unwrap();
            assert!(is_hub(store.conn()).unwrap(), "{value}");
        }
    }

    #[test]
    fn a_row_in_a_server_table_makes_a_hub_without_the_role() {
        for sql in [ONE_DEVICE, ONE_TOMBSTONE, ONE_GROUP] {
            let store = store();
            store.conn().execute(sql, []).unwrap();
            assert!(is_hub(store.conn()).unwrap(), "{sql}");
            assert!(state::get(store.conn(), state::KEY_ROLE).unwrap().is_none());
        }
        // The audit and the contributors decide nothing.
        let store = store();
        store
            .conn()
            .execute_batch(
                "INSERT INTO hub_audit (at, device_id, action) VALUES ('t', 'd1', 'add');
                 INSERT INTO hub_upload_contributors VALUES ('d', 'o', 'a', 'p', 'hook', 't', 't');",
            )
            .unwrap();
        assert!(!is_hub(store.conn()).unwrap());
    }

    fn drop_server_tables(store: &SqliteStore) {
        for table in HUB_SERVER_TABLES {
            store
                .conn()
                .execute_batch(&format!("DROP TABLE {table}"))
                .unwrap();
        }
    }

    #[test]
    fn is_hub_answers_from_the_role_when_the_server_tables_are_gone() {
        let store = store();
        drop_server_tables(&store);
        assert_eq!(missing_tables(store.conn()).unwrap(), HUB_SERVER_TABLES);
        assert!(!is_hub(store.conn()).unwrap());
        state::set(store.conn(), state::KEY_ROLE, ROLE_SERVER).unwrap();
        assert!(is_hub(store.conn()).unwrap());
    }

    #[test]
    fn enable_writes_the_role_and_can_be_repeated() {
        let (config, _tmp) = isolated_config();
        let store = store();
        assert!(!enable(&store, &config).unwrap().already);
        assert_eq!(
            state::get(store.conn(), state::KEY_ROLE)
                .unwrap()
                .as_deref(),
            Some(ROLE_SERVER)
        );
        assert!(is_hub(store.conn()).unwrap());
        assert_eq!(hub_state_rows(&store), ["role='server'"]);
        assert!(enable(&store, &config).unwrap().already);
        assert_eq!(hub_state_rows(&store), ["role='server'"]);
    }

    #[test]
    fn server_enable_is_refused_where_device_sync_is_or_was_enabled() {
        let (config, _tmp) = isolated_config();
        // Enabled now.
        let store_a = store();
        device_enable(&store_a).unwrap();
        // Enabled once, since disabled.
        let store_b = store();
        device_enable(&store_b).unwrap();
        admin::disable(&store_b).unwrap();
        // Settings lost, rows left.
        let store_c = store();
        store_c
            .conn()
            .execute(
                "INSERT INTO hub_sent (memory_id, content_hash, sent_at) VALUES ('m', 'h', 't')",
                [],
            )
            .unwrap();
        let store_d = store();
        store_d
            .conn()
            .execute(
                "INSERT INTO hub_outbox (memory_id, seq, enqueued_at) VALUES ('m', 1, 't')",
                [],
            )
            .unwrap();
        for store in [&store_a, &store_b, &store_c, &store_d] {
            let before = hub_state_rows(store);
            assert_eq!(refusal(enable(store, &config)), DEVICE_SYNC_USED);
            assert_eq!(hub_state_rows(store), before);
            assert!(!is_hub(store.conn()).unwrap());
        }
    }

    #[test]
    fn device_enable_is_refused_on_a_hub() {
        let (config, _tmp) = isolated_config();
        // By the role.
        let by_role = store();
        enable(&by_role, &config).unwrap();
        // By rows alone, the role lost.
        let by_rows = store();
        by_rows.conn().execute(ONE_DEVICE, []).unwrap();
        for store in [&by_role, &by_rows] {
            let before = hub_state_rows(store);
            assert_eq!(refusal(device_enable(store)), IS_A_HUB);
            assert_eq!(hub_state_rows(store), before, "a refusal writes nothing");
            assert!(!state::is_enabled(store.conn()));
        }
        assert!(admin::ENABLE_REFUSALS.contains(&IS_A_HUB));
        // After a disable the database can be a device again.
        disable(&by_role, false).unwrap();
        device_enable(&by_role).unwrap();
    }

    #[test]
    fn enable_is_refused_on_a_database_that_holds_memories_or_merge_jobs() {
        let (config, _tmp) = isolated_config();
        let with_memory = store();
        with_memory
            .store(memory(
                "deploys",
                "The deploy needs the VPN.",
                MemoryLayer::LTM,
            ))
            .unwrap();
        let with_job = store();
        with_job
            .conn()
            .execute(
                "INSERT INTO pending_grayzone_jobs (id, candidate_id, result_id, sim, created_at)
                 VALUES ('j', 'a', 'b', 0.6, 't')",
                [],
            )
            .unwrap();
        for store in [&with_memory, &with_job] {
            assert_eq!(refusal(enable(store, &config)), NOT_EMPTY);
            assert!(hub_state_rows(store).is_empty());
            assert!(!is_hub(store.conn()).unwrap());
        }
    }

    #[test]
    fn enable_is_refused_while_a_queue_file_holds_a_job() {
        for path_of in [
            queue::queue_path as fn(&ReinConfig) -> std::path::PathBuf,
            queue::inflight_path,
            queue::dedup_queue_path,
        ] {
            let (config, _tmp) = isolated_config();
            let store = store();
            let path = path_of(&config);
            // Blank lines are no job.
            std::fs::write(&path, "\n  \n").unwrap();
            assert!(!enable(&store, &config).unwrap().already);
            disable(&store, false).unwrap();

            std::fs::write(&path, "{\"text\":\"pending\"}\n").unwrap();
            assert_eq!(refusal(enable(&store, &config)), QUEUE_PENDING);
            assert!(hub_state_rows(&store).is_empty());
        }
    }

    #[test]
    fn enable_is_refused_when_a_queue_file_cannot_be_read() {
        let (config, _tmp) = isolated_config();
        let store = store();
        // A directory where the queue file would be: reading it fails.
        std::fs::create_dir_all(queue::queue_path(&config)).unwrap();
        assert_eq!(refusal(enable(&store, &config)), QUEUE_UNREADABLE);
        assert!(hub_state_rows(&store).is_empty());
    }

    /// Once the database is a hub its memories are the derived ones, and a
    /// second `enable` (also one that restores a lost role) must not ask
    /// for an empty database.
    #[test]
    fn enable_on_an_existing_hub_skips_the_emptiness_checks_and_restores_the_role() {
        let (config, _tmp) = isolated_config();
        let store = store();
        enable(&store, &config).unwrap();
        store.conn().execute(ONE_DEVICE, []).unwrap();
        // A derived memory: only the hub's own replace path writes one, so
        // the row is put there directly.
        store
            .conn()
            .execute(
                "INSERT INTO memories (id, layer, topic, summary, content, importance, source,
                                       strength, decay_lambda, created_at, updated_at,
                                       last_accessed)
                 VALUES ('m1', 'LTM', 'deploys', 's', 'The deploy needs the VPN.', 'medium',
                         'manual', 1.0, 0.0, '2026-01-01T00:00:00+00:00',
                         '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')",
                [],
            )
            .unwrap();
        std::fs::write(queue::queue_path(&config), "{\"text\":\"pending\"}\n").unwrap();
        assert!(enable(&store, &config).unwrap().already);

        state::remove(store.conn(), state::KEY_ROLE).unwrap();
        assert!(
            is_hub(store.conn()).unwrap(),
            "the device row keeps it a hub"
        );
        assert!(enable(&store, &config).unwrap().already);
        assert_eq!(hub_state_rows(&store), ["role='server'"]);
    }

    #[test]
    fn enable_is_refused_when_a_server_table_is_missing_and_recreates_nothing() {
        let (config, _tmp) = isolated_config();
        let store = store();
        store
            .conn()
            .execute_batch("DROP TABLE hub_uploads")
            .unwrap();
        assert_eq!(refusal(enable(&store, &config)), TABLES_MISSING);
        assert!(hub_state_rows(&store).is_empty());
        assert_eq!(missing_tables(store.conn()).unwrap(), ["hub_uploads"]);
    }

    #[test]
    fn disable_removes_the_role_whatever_it_holds() {
        let (config, _tmp) = isolated_config();
        let store = store();
        // Not a hub: nothing to do, no error.
        disable(&store, false).unwrap();
        enable(&store, &config).unwrap();
        disable(&store, false).unwrap();
        assert!(!is_hub(store.conn()).unwrap());
        assert!(hub_state_rows(&store).is_empty());

        store
            .conn()
            .execute(
                "INSERT INTO hub_state (key, value) VALUES ('role', x'00')",
                [],
            )
            .unwrap();
        disable(&store, false).unwrap();
        assert!(!is_hub(store.conn()).unwrap());
    }

    /// A disable that left device, upload or group rows behind would report
    /// success on a database [`is_hub`] still calls a hub.
    #[test]
    fn disable_is_refused_while_the_hub_holds_rows() {
        let (config, _tmp) = isolated_config();
        for sql in [ONE_DEVICE, ONE_TOMBSTONE, ONE_GROUP] {
            let store = store();
            enable(&store, &config).unwrap();
            store.conn().execute(sql, []).unwrap();
            assert_eq!(refusal(disable(&store, false)), STILL_HOLDS_ROWS, "{sql}");
            assert_eq!(hub_state_rows(&store), ["role='server'"]);
        }
    }

    #[test]
    fn status_counts_devices_uploads_and_groups() {
        let (config, _tmp) = isolated_config();
        let store = store();
        assert_eq!(status(&store).unwrap(), ServerStatus::default());
        assert!(status(&store).unwrap().render().contains("not a hub"));

        enable(&store, &config).unwrap();
        store
            .conn()
            .execute_batch(
                "INSERT INTO hub_devices (device_id, name, token_hash, created_at, revoked_at)
                     VALUES ('d1', 'laptop', 'h1', 't', NULL), ('d2', 'desk', 'h2', 't', NULL),
                            ('d3', 'old', 'h3', 't', 't');
                 INSERT INTO hub_uploads (device_id, origin_id, rev, state, group_key, content,
                                          received_at)
                     VALUES ('d1', 'o1', 1, 'held', 'g', 'text', 't');
                 INSERT INTO hub_uploads (device_id, origin_id, rev, state, received_at)
                     VALUES ('d1', 'o2', 1, 'withdrawn', 't'), ('d1', 'o3', 1, 'forgotten', 't');
                 INSERT INTO hub_groups (group_key, memory_id) VALUES ('g', 'm');",
            )
            .unwrap();
        let got = status(&store).unwrap();
        assert_eq!(
            got,
            ServerStatus {
                is_hub: true,
                role_set: true,
                devices_active: 2,
                devices_revoked: 1,
                uploads_held: 1,
                uploads_removed: 2,
                groups: 1,
                missing_tables: vec![],
                pending: ingest::Settled::default(),
            }
        );
        let text = got.render();
        for expected in ["This database is a hub", "2 active", "1 revoked", "1 held"] {
            assert!(text.contains(expected), "{expected}: {text}");
        }
        let json = serde_json::to_value(&got).unwrap();
        assert_eq!(json["is_hub"], true);
        assert_eq!(json["devices_active"], 2);

        // The role lost: still a hub, and the status says so.
        state::remove(store.conn(), state::KEY_ROLE).unwrap();
        let got = status(&store).unwrap();
        assert!(got.is_hub && !got.role_set);
        assert!(got.render().contains("rein hub server enable"));
    }

    fn with_uploads() -> operate::tests::Hub {
        use operate::tests::{hub, upsert};
        let hub = hub();
        hub.push(
            &hub.laptop,
            vec![
                upsert("o1", 1, "The deploy needs the VPN.", "codex"),
                upsert("o2", 1, "Releases are cut on Thursdays.", "codex"),
                upsert(
                    "o3",
                    1,
                    "The staging database is refreshed nightly.",
                    "codex",
                ),
            ],
        );
        hub
    }

    #[test]
    fn verify_of_a_hub_that_is_what_its_uploads_derive_to_is_clean() {
        let hub = with_uploads();
        let report = verify(&hub.store).unwrap();
        assert!(report.is_clean());
        assert_eq!(report.groups, 3);
        assert_eq!(
            report.render(),
            "Checked 3 groups of uploads: every memory is what its uploads derive to.\n"
        );
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["groups"], 3);
        assert_eq!(json["differences"], serde_json::json!([]));
        assert_eq!(json["memories_without_group"], serde_json::json!([]));
    }

    #[test]
    fn verify_counts_what_differs_and_names_it_only_in_json() {
        let hub = with_uploads();
        let conn = hub.store.conn();
        let id_of = |text: &str| -> String {
            conn.query_row(
                "SELECT id FROM memories WHERE content = ?1",
                rusqlite::params![text],
                |row| row.get(0),
            )
            .unwrap()
        };
        let missing = id_of("The deploy needs the VPN.");
        let changed = id_of("Releases are cut on Thursdays.");
        conn.execute(
            "DELETE FROM memories WHERE id = ?1",
            rusqlite::params![missing],
        )
        .unwrap();
        conn.execute(
            "UPDATE memories SET content = 'Releases are cut on Fridays.' WHERE id = ?1",
            rusqlite::params![changed],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO memories (id, layer, topic, summary, content, importance, source,
                 strength, decay_lambda, created_at, updated_at, last_accessed)
             VALUES ('stray', 'LTM', 'notes', 's', 'A stray memory.', 'medium', 'manual',
                 1.0, 0.0, '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00',
                 '2026-01-01T00:00:00+00:00')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO hub_groups (group_key, memory_id) VALUES ('no-upload', 'gone')",
            [],
        )
        .unwrap();

        let report = verify(&hub.store).unwrap();
        assert!(!report.is_clean());
        let text = report.render();
        for expected in [
            "Checked 4 groups of uploads: 3 are not what their uploads derive to.",
            "1 whose memory is missing",
            "1 whose memory differs",
            "1 without any upload",
            "1 memory that no group stands behind",
        ] {
            assert!(text.contains(expected), "{expected}:\n{text}");
        }
        // Counts only: no id, no text.
        for hidden in [missing.as_str(), changed.as_str(), "stray", "Fridays"] {
            assert!(!text.contains(hidden), "{hidden}:\n{text}");
        }
        let json = serde_json::to_value(&report).unwrap();
        let kinds: std::collections::BTreeMap<String, String> = json["differences"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| {
                (
                    d["memory_id"].as_str().unwrap().to_string(),
                    d["kind"].as_str().unwrap().to_string(),
                )
            })
            .collect();
        assert_eq!(kinds[&missing], "missing_row");
        assert_eq!(kinds[&changed], "differs");
        assert_eq!(kinds["gone"], "empty_group");
        assert_eq!(json["memories_without_group"], serde_json::json!(["stray"]));
        assert!(!json.to_string().contains("Fridays"));
    }

    #[test]
    fn verify_is_refused_where_there_is_nothing_to_check_against() {
        let ordinary = store();
        assert_eq!(refusal(verify(&ordinary)), NOTHING_TO_VERIFY);
        let hub = with_uploads();
        hub.store
            .conn()
            .execute_batch("DROP TABLE hub_upload_contributors")
            .unwrap();
        assert_eq!(refusal(verify(&hub.store)), TABLES_MISSING);
        assert!(SERVER_REFUSALS.contains(&NOTHING_TO_VERIFY));
    }

    #[test]
    fn diagnose_is_quiet_on_an_ordinary_database_and_on_a_healthy_hub() {
        let ordinary = store();
        let got = diagnose(&ordinary, &ReinConfig::default()).unwrap();
        assert!(!got.status.is_hub);
        assert_eq!((got.warnings, got.hints), (vec![], vec![]));

        let hub = with_uploads();
        let mut config = hub.config.clone();
        let got = diagnose(&hub.store, &config).unwrap();
        assert_eq!(got.warnings, Vec::<String>::new());
        assert_eq!(got.hints, [ALLOWED_HOSTS_EMPTY]);
        config.server.allowed_hosts = Some(vec![]);
        assert_eq!(
            diagnose(&hub.store, &config).unwrap().hints,
            [ALLOWED_HOSTS_EMPTY]
        );
        config.server.allowed_hosts = Some(vec!["hub.example".to_string()]);
        assert!(diagnose(&hub.store, &config).unwrap().hints.is_empty());
    }

    /// Index and scrub work that is still recorded shows in the status,
    /// in its text and JSON, and as a warning of the diagnosis; also on a
    /// database that is no hub any more.
    #[test]
    fn recorded_index_and_scrub_work_shows_in_status_and_diagnosis() {
        let hub = with_uploads();
        let conn = hub.store.conn();
        assert!(status(&hub.store).unwrap().pending.is_done());
        assert!(!status(&hub.store).unwrap().render().contains("Still to do"));
        state::set(conn, "reindex:m1", "t:0").unwrap();
        state::set(conn, "reindex:m2", "t:1").unwrap();
        state::set(conn, ingest::KEY_SCRUB_PENDING, "t").unwrap();
        let got = status(&hub.store).unwrap();
        assert_eq!(
            got.pending,
            ingest::Settled {
                reindex_pending: 2,
                scrub_pending: true,
                unread: false,
            }
        );
        let text = got.render();
        assert!(text.contains("Still to do"), "{text}");
        assert!(text.contains("2 memories"), "{text}");
        assert!(text.contains("scrub"), "{text}");
        let json = serde_json::to_value(&got).unwrap();
        assert_eq!(json["pending"]["reindex_pending"], 2);
        assert_eq!(json["pending"]["scrub_pending"], true);
        let warnings = diagnose(&hub.store, &hub.config).unwrap().warnings;
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("2 memories"), "{warnings:?}");
        assert!(warnings[0].contains("scrub"), "{warnings:?}");

        let ordinary = store();
        state::set(ordinary.conn(), ingest::KEY_SCRUB_PENDING, "t").unwrap();
        let got = diagnose(&ordinary, &ReinConfig::default()).unwrap();
        assert!(!got.status.is_hub);
        assert_eq!(got.warnings.len(), 1, "{:?}", got.warnings);
        assert!(got.status.render().contains("Still to do"));
    }

    /// The note about recorded work is printed once, also below the note
    /// about a missing table.
    #[test]
    fn the_status_names_recorded_work_once() {
        let hub = with_uploads();
        state::set(hub.store.conn(), ingest::KEY_SCRUB_PENDING, "t").unwrap();
        drop_server_tables(&hub.store);
        let text = status(&hub.store).unwrap().render();
        assert!(text.contains("Missing hub server tables"), "{text}");
        assert_eq!(text.matches("Still to do:").count(), 1, "{text}");
    }

    /// A revoked device whose uploads are still there is a warning until
    /// it is purged: a count, no name.
    #[test]
    fn diagnose_warns_about_a_revoked_device_that_still_has_uploads() {
        let hub = with_uploads();
        let warnings = || diagnose(&hub.store, &hub.config).unwrap().warnings;
        assert!(warnings().is_empty());
        devices::revoke(&hub.store, "laptop").unwrap();
        let found = warnings();
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].starts_with("1 revoked device"), "{found:?}");
        assert!(found[0].contains("rein hub device purge"), "{found:?}");
        assert!(!found[0].contains("laptop"), "{found:?}");
        operate::purge_device(&hub.store, &hub.config, "laptop").unwrap();
        assert!(warnings().is_empty(), "{:?}", warnings());
        // A revoked device that never uploaded is none.
        devices::revoke(&hub.store, "desk").unwrap();
        operate::purge_device(&hub.store, &hub.config, "desk").unwrap();
        assert!(warnings().is_empty(), "{:?}", warnings());
    }

    #[test]
    fn diagnose_warns_about_each_thing_that_is_wrong_on_a_hub() {
        let hub = with_uploads();
        let conn = hub.store.conn();
        let warnings = || diagnose(&hub.store, &hub.config).unwrap().warnings;
        assert!(warnings().is_empty());

        // A memory no group stands behind.
        conn.execute(
            "INSERT INTO memories (id, layer, topic, summary, content, importance, source,
                 strength, decay_lambda, created_at, updated_at, last_accessed)
             VALUES ('stray', 'LTM', 'notes', 's', 'A stray memory.', 'medium', 'manual',
                 1.0, 0.0, '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00',
                 '2026-01-01T00:00:00+00:00')",
            [],
        )
        .unwrap();
        assert_eq!(
            warnings(),
            ["1 memories that no group of uploads stands behind (`rein hub server verify`)"]
        );
        conn.execute("DELETE FROM memories WHERE id = 'stray'", [])
            .unwrap();

        // A group whose memory row is gone, a group without uploads, and
        // held uploads without a group row.
        conn.execute(
            "DELETE FROM memories WHERE content = 'The deploy needs the VPN.'",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO hub_groups (group_key, memory_id) VALUES ('no-upload', 'gone')",
            [],
        )
        .unwrap();
        conn.execute(
            "DELETE FROM hub_groups WHERE memory_id =
                 (SELECT id FROM memories WHERE content LIKE 'Releases%')",
            [],
        )
        .unwrap();
        let got = warnings();
        assert_eq!(got.len(), 2, "{got:?}");
        assert_eq!(
            got[0],
            "1 memories that no group of uploads stands behind (`rein hub server verify`)"
        );
        assert_eq!(
            got[1],
            "3 groups of uploads without the memory they derive to, or without uploads (`rein \
             hub server verify`)"
        );

        // Upload records of a device that has no row.
        let fresh = with_uploads();
        fresh
            .store
            .conn()
            .execute(
                "DELETE FROM hub_devices WHERE device_id = ?1",
                rusqlite::params![fresh.laptop],
            )
            .unwrap();
        assert_eq!(
            diagnose(&fresh.store, &fresh.config).unwrap().warnings,
            ["3 upload records belong to a device that has no row"]
        );

        // The role lost; a recreated table marked.
        let lost = with_uploads();
        state::remove(lost.store.conn(), state::KEY_ROLE).unwrap();
        state::set(
            lost.store.conn(),
            state::KEY_HEALED_AT,
            "2026-01-01T00:00:00Z",
        )
        .unwrap();
        assert_eq!(
            diagnose(&lost.store, &lost.config).unwrap().warnings,
            [ROLE_LOST, TABLES_RECREATED_ON_HUB]
        );
        // `enable` writes the role and clears the marker.
        enable(&lost.store, &lost.config).unwrap();
        assert!(diagnose(&lost.store, &lost.config)
            .unwrap()
            .warnings
            .is_empty());
        assert!(state::get(lost.store.conn(), state::KEY_HEALED_AT)
            .unwrap()
            .is_none());
    }

    #[test]
    fn diagnose_names_missing_server_tables_on_any_database() {
        let ordinary = store();
        ordinary
            .conn()
            .execute_batch("DROP TABLE hub_audit")
            .unwrap();
        let got = diagnose(&ordinary, &ReinConfig::default()).unwrap();
        assert_eq!(got.warnings.len(), 1);
        assert!(got.warnings[0].starts_with("the hub server table `hub_audit` is missing"));
        assert!(got.warnings[0].contains("ordinary memory writes do not depend on it"));
        assert!(!got.warnings[0].contains("503"));

        let hub = with_uploads();
        hub.store
            .conn()
            .execute_batch("DROP TABLE hub_audit; DROP TABLE hub_upload_contributors")
            .unwrap();
        let got = diagnose(&hub.store, &hub.config).unwrap();
        assert_eq!(got.warnings.len(), 1, "{:?}", got.warnings);
        assert!(got.warnings[0].starts_with(
            "the hub server tables `hub_audit`, `hub_upload_contributors` are missing"
        ));
        assert!(got.warnings[0].contains("answered 503"));
    }

    /// `hub_state` lost and recreated empty by the next open. The role
    /// is gone with it; the rows of the hub tables keep every guard up.
    #[test]
    fn a_hub_whose_settings_table_was_recreated_still_refuses_ordinary_writes() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut config = ReinConfig::default();
        config.database.path = tmp.path().join("hub.db").to_string_lossy().into_owned();
        config.hooks.buffer_dir = tmp.path().join("buffer").to_string_lossy().into_owned();
        config.embedding.provider = "none".to_string();
        {
            let store = config.open_store().unwrap();
            enable(&store, &config).unwrap();
            devices::add(&store, "laptop").unwrap();
            store.conn().execute_batch("DROP TABLE hub_state").unwrap();
        }
        let store = config.open_store().expect("the open recreates the table");
        assert!(state::read(store.conn(), state::KEY_ROLE)
            .unwrap()
            .is_none());
        assert!(is_hub(store.conn()).unwrap());
        let refused = store
            .store(memory(
                "deploys",
                "The deploy needs the VPN.",
                MemoryLayer::LTM,
            ))
            .unwrap_err();
        assert!(is_write_refusal(&refused), "{refused:?}");
        assert_eq!(
            refusal(device_enable(&store)),
            IS_A_HUB,
            "and it cannot become a device"
        );
        let got = diagnose(&store, &config).unwrap();
        assert_eq!(got.warnings, [ROLE_LOST, TABLES_RECREATED_ON_HUB]);
        // The device-side check does not send the operator to `rein hub
        // enable`, which a hub refuses.
        let device_side = admin::diagnose(&store, &config).unwrap();
        assert!(
            !device_side
                .warnings
                .iter()
                .any(|w| w == admin::HUB_TABLES_RECREATED),
            "{:?}",
            device_side.warnings
        );
        assert!(enable(&store, &config).unwrap().already);
        assert!(diagnose(&store, &config).unwrap().warnings.is_empty());
    }

    #[test]
    fn status_names_missing_tables_instead_of_failing() {
        let (config, _tmp) = isolated_config();
        let store = store();
        enable(&store, &config).unwrap();
        store
            .conn()
            .execute_batch("DROP TABLE hub_uploads; DROP TABLE hub_audit")
            .unwrap();
        let got = status(&store).unwrap();
        assert!(got.is_hub);
        assert_eq!(got.missing_tables, ["hub_audit", "hub_uploads"]);
        assert_eq!(got.uploads_held, 0);
        assert!(got.render().contains("hub_uploads"));
    }

    #[test]
    fn a_refusal_is_shown_as_it_is_and_any_other_failure_by_kind_only() {
        for text in SERVER_REFUSALS {
            let shown = render_failure("server enable", &ReinError::Config(text.to_string()));
            assert!(shown.contains(text), "{shown}");
        }
        // Not a refusal of these commands: the text is not shown.
        let path = "/Users/someone/.rein/memories.db";
        let shown = render_failure("server enable", &ReinError::Config(path.to_string()));
        assert!(!shown.contains(path), "{shown}");
        assert!(shown.contains("hub server enable failed with a local config error"));
        // A device-side refusal is not one of these commands' either.
        let shown = render_failure(
            "server disable",
            &ReinError::Config(admin::CHOOSE_MOVED_OR_RESET.to_string()),
        );
        assert!(!shown.contains("--moved"), "{shown}");

        // A real failure: the status of a database without `hub_state`.
        let store = store();
        store
            .conn()
            .execute_batch(
                "DROP TRIGGER hub_outbox_memories_ai; DROP TRIGGER hub_outbox_memories_au;
                 DROP TRIGGER hub_outbox_memories_ad; DROP TRIGGER hub_outbox_provenance_ai;
                 DROP TABLE hub_state",
            )
            .unwrap();
        let error = status(&store).unwrap_err();
        let shown = render_failure("server status", &error);
        assert!(shown.starts_with("hub server status failed with a local database"));
        assert!(!shown.contains("hub_state"), "{shown}");
    }

    /// Nothing on `memories` names a hub server table: with every one of
    /// them gone, a memory is stored, updated and deleted as before, and
    /// the database opens again (and gets none of them back).
    #[test]
    fn memory_writes_and_reopening_work_without_the_server_tables() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("memories.db");
        let write_cycle = |store: &SqliteStore, text: &str| {
            let id = store
                .store(memory("deploys", text, MemoryLayer::LTM))
                .unwrap();
            let mut stored = store.get(&id).unwrap();
            stored.content = format!("{text} Since March.");
            store.update(&stored).unwrap();
            assert_eq!(store.get(&id).unwrap().content, stored.content);
            store.delete(&id).unwrap();
            assert!(matches!(store.get(&id), Err(ReinError::NotFound(_))));
        };
        {
            let store = SqliteStore::new(&path, "test-model", 4).unwrap();
            write_cycle(&store, "The deploy needs the VPN.");
            drop_server_tables(&store);
            write_cycle(&store, "The staging database is refreshed nightly.");
        }
        let store = SqliteStore::new(&path, "test-model", 4).expect("reopen");
        assert_eq!(missing_tables(store.conn()).unwrap(), HUB_SERVER_TABLES);
        write_cycle(&store, "Releases are cut on Thursdays.");
        assert!(!is_hub(store.conn()).unwrap());
    }

    fn file_config(hub: bool) -> (ReinConfig, tempfile::TempDir) {
        let (mut config, tmp) = isolated_config();
        config.embedding.provider = "none".to_string();
        config.embedding.dimensions = 8;
        let store = config.open_store().unwrap();
        if hub {
            enable(&store, &config).unwrap();
        }
        (config, tmp)
    }

    /// On a hub the HTTP server starts only under a policy that asks
    /// every caller for a credential.
    #[test]
    fn a_hub_is_not_served_under_loopback_only_or_public() {
        use crate::auth::AuthPolicy;
        let (hub, _hub_dir) = file_config(true);
        let (plain, _plain_dir) = file_config(false);
        for policy in [AuthPolicy::LoopbackOnly, AuthPolicy::Public] {
            assert_eq!(
                start_refusal(&hub, policy),
                Some(HUB_NEEDS_AUTH),
                "{policy:?}"
            );
            assert_eq!(start_refusal(&plain, policy), None, "{policy:?}");
            assert!(!policy_serves_a_hub(policy));
        }
        for policy in [AuthPolicy::BearerRequired, AuthPolicy::OAuth] {
            assert_eq!(start_refusal(&hub, policy), None, "{policy:?}");
            assert_eq!(start_refusal(&plain, policy), None, "{policy:?}");
            assert!(policy_serves_a_hub(policy));
        }
        // A hub that lost its role setting is a hub by its rows.
        {
            let store = hub.open_store().unwrap();
            devices::add(&store, "laptop").unwrap();
            state::remove(store.conn(), state::KEY_ROLE).unwrap();
        }
        assert_eq!(
            start_refusal(&hub, AuthPolicy::LoopbackOnly),
            Some(HUB_NEEDS_AUTH)
        );
        // A database that is not there yet is no hub, and is not created.
        let (mut absent, absent_dir) = isolated_config();
        absent.database.path = absent_dir
            .path()
            .join("later.db")
            .to_string_lossy()
            .into_owned();
        assert_eq!(start_refusal(&absent, AuthPolicy::LoopbackOnly), None);
        assert!(!absent_dir.path().join("later.db").exists());
        // A database from before the hub tables existed (a 1.5.x file on
        // its first start after an upgrade, before anything migrated it),
        // and an empty file: no hub, under either policy.
        let old = absent_dir.path().join("old.db");
        {
            let conn = Connection::open(&old).unwrap();
            // In WAL mode, as every database rein made is.
            let mode: String = conn
                .query_row("PRAGMA journal_mode = WAL", [], |row| row.get(0))
                .unwrap();
            assert_eq!(mode, "wal");
            conn.execute_batch(
                "CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT);
                 INSERT INTO memories VALUES ('m1', 'a memory of an ordinary database');
                 PRAGMA user_version = 4;",
            )
            .unwrap();
        }
        let empty = absent_dir.path().join("empty.db");
        std::fs::write(&empty, b"").unwrap();
        for path in [&old, &empty] {
            let mut config = absent.clone();
            config.database.path = path.to_string_lossy().into_owned();
            for policy in [AuthPolicy::LoopbackOnly, AuthPolicy::Public] {
                assert_eq!(start_refusal(&config, policy), None, "{path:?} {policy:?}");
            }
        }
        let version: i64 = Connection::open(&old)
            .unwrap()
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .unwrap();
        assert_eq!(version, 4, "asking migrated nothing");
        // The same database in a directory nothing can be created in. A
        // reader of a database in WAL mode needs the shared-memory file,
        // which is not there (the last connection removed it) and cannot
        // be made: the database cannot be asked, so the server does not
        // start under these two policies. Not checked where the directory
        // can be written to all the same (a process running as root).
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let locked = absent_dir.path().join("locked");
            std::fs::create_dir(&locked).unwrap();
            let moved = locked.join("old.db");
            std::fs::copy(&old, &moved).unwrap();
            assert!(!locked.join("old.db-shm").exists());
            std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
            if std::fs::write(locked.join("probe"), b"").is_err() {
                let mut config = absent.clone();
                config.database.path = moved.to_string_lossy().into_owned();
                for policy in [AuthPolicy::LoopbackOnly, AuthPolicy::Public] {
                    assert_eq!(
                        start_refusal(&config, policy),
                        Some(HUB_UNKNOWN),
                        "{policy:?}"
                    );
                }
                assert_eq!(start_refusal(&config, AuthPolicy::BearerRequired), None);
                assert!(!locked.join("old.db-shm").exists());
            } else {
                eprintln!(
                    "skipped: the directory that should refuse new files took one (running \
                     as root?); a database whose shared-memory file cannot be made was not \
                     checked"
                );
            }
            // So that the temporary directory can be removed.
            std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        // One that cannot be read is not served without knowing.
        let mut unreadable = absent.clone();
        unreadable.database.path = absent_dir.path().to_string_lossy().into_owned();
        assert_eq!(
            start_refusal(&unreadable, AuthPolicy::Public),
            Some(HUB_UNKNOWN)
        );
        assert_eq!(start_refusal(&unreadable, AuthPolicy::OAuth), None);
        // The sentences name no path.
        for text in [HUB_NEEDS_AUTH, HUB_UNKNOWN] {
            assert!(!text.contains('/'), "{text}");
        }
        // And the second says what to do.
        for expected in ["rein doctor", "start the server again", "bearer_required"] {
            assert!(HUB_UNKNOWN.contains(expected), "{expected}: {HUB_UNKNOWN}");
        }
    }

    /// `rein doctor` reports the same for a hub whose config resolves
    /// to one of the two policies.
    #[test]
    fn diagnose_fails_a_hub_whose_config_does_not_ask_for_a_credential() {
        let (mut config, _dir) = file_config(true);
        let store = config.open_store().unwrap();
        assert!(diagnose(&store, &config).unwrap().failures.is_empty());
        for auth in [
            crate::config::AuthPolicyConfig::LoopbackOnly,
            crate::config::AuthPolicyConfig::Public,
        ] {
            config.server.auth = Some(auth);
            assert_eq!(
                diagnose(&store, &config).unwrap().failures,
                [HUB_NEEDS_AUTH.to_string()]
            );
        }
        // On a database that is no hub the policy is nobody's business here.
        let (mut plain, _plain_dir) = file_config(false);
        plain.server.auth = Some(crate::config::AuthPolicyConfig::LoopbackOnly);
        let store = plain.open_store().unwrap();
        assert!(diagnose(&store, &plain).unwrap().failures.is_empty());
    }
}
