//! What the `rein hub` commands, the gc hook-in and the doctor check do,
//! as plain functions over a store and a config. Printing is left to the
//! callers.
//!
//! Nothing here prints or logs the hub URL or the token: a status names the
//! hub by host only, and the token is only ever reported as set or missing.

use crate::config::ReinConfig;
use crate::hub::push::{self, PushOptions, PushReport, Settings, TokenSource};
use crate::hub::{client, outbox, state};
use crate::store::SqliteStore;
use crate::types::error::{ReinError, ReinResult};
use serde::Serialize;

/// How many items the push after a `rein gc` sends at most.
pub const GC_PUSH_MAX_ITEMS: usize = 500;

#[derive(Debug, Clone)]
pub struct EnableOptions {
    pub hub_url: String,
    pub allow_http: bool,
    pub push_after_gc: bool,
    /// `--moved`: the hub enabled before is reachable at this new address.
    pub moved: bool,
    /// `--reset`: forget what this device believes the hub holds and
    /// upload everything again.
    pub reset: bool,
}

/// What `--reset` dropped: removals the hub enabled before will not hear
/// about. Each is an id that hub holds or may hold and whose memory is gone
/// or no longer live on this device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dropped {
    /// Those the user forgot.
    pub forgets: usize,
    /// The others: deleted, replaced or deprecated, including those a
    /// successor's upsert would have carried in its `supersedes`.
    pub withdraws: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnableOutcome {
    /// Host of the hub URL; the only part of it that is shown.
    pub host: String,
    /// Rows in the outbox after the reconciliation marking.
    pub pending: usize,
    pub push_after_gc: bool,
    pub token_missing: bool,
    /// Set by `--reset`: what the device believed the hub holds was
    /// dropped, along with these pending removals.
    pub reset: Option<Dropped>,
    /// `--moved` was given and the address did change.
    pub moved: bool,
}

/// What `rein hub enable` says when the endpoint differs from the one
/// enabled before and neither `--moved` nor `--reset` was given. It names
/// no URL.
pub const CHOOSE_MOVED_OR_RESET: &str = "the hub URL differs from the one hub sync was enabled \
with, and rein cannot tell whether it is the same hub. Nothing was changed. Run the command \
again with one of: --moved (the same hub is reachable at a new address: keep what this device \
knows the hub holds and what is waiting to be sent) or --reset (a different hub: forget what \
this device believes the hub holds and upload everything again; removals still waiting for the \
old hub are dropped)";

const MOVED_AND_RESET: &str = "--moved and --reset cannot be used together";
const URL_NOT_USABLE: &str = "the hub URL is not usable: give an https:// URL without \
credentials, query or fragment (http:// only for a loopback host, or with --allow-http)";
const DB_PATH_UNRESOLVED: &str = "the database path cannot be resolved; hub sync was not enabled";
const PUSH_IS_RUNNING: &str = "a hub push is running on this database; nothing was changed. Run \
`rein hub enable` again when it has finished";
const PUSH_LOCK_NOT_TAKEN: &str =
    "the push lock next to the database could not be taken; nothing was changed";

/// Every sentence `rein hub enable` refuses with by its own decision. Each
/// is fixed text that names no URL, path or stored value;
/// [`render_failure`] shows these, and only these, as they are.
pub const ENABLE_REFUSALS: [&str; 7] = [
    crate::hub::server::IS_A_HUB,
    MOVED_AND_RESET,
    URL_NOT_USABLE,
    DB_PATH_UNRESOLVED,
    PUSH_IS_RUNNING,
    PUSH_LOCK_NOT_TAKEN,
    CHOOSE_MOVED_OR_RESET,
];

/// Switches hub sync on for this database.
///
/// The URL is checked by the client's policy before anything is written.
/// The whole change is made under the push lock (an in-memory database has
/// none): while a push runs, `enable` reports that and changes nothing. The
/// settings and the reconciliation marking are one transaction, so a
/// failure leaves the database as it was. Safe to repeat with the same
/// endpoint. The marking is [`outbox::reconcile`], the one a push runs when
/// the last reconciliation is more than a day back; it records its time in
/// `last_reconcile_at`.
///
/// Whether another URL is the same hub is not something a URL can say. When
/// a hub URL is recorded and the new endpoint differs from it in scheme,
/// host, port or base path, `enable` refuses ([`CHOOSE_MOVED_OR_RESET`])
/// unless the caller chose: `moved` keeps `hub_sent` and the outbox;
/// `reset` empties both in the same transaction before the marking, so
/// everything is uploaded again, and reports how many removals the old hub
/// will not hear about ([`Dropped`]). `reset` with an unchanged endpoint is allowed.
/// The `rev` counter goes on in every case. The marker of a recreated hub
/// table (`hub_state.healed_at`) is removed in the same transaction.
///
/// Refused on a database that is a hub (`crate::hub::server::is_hub`,
/// asked inside that transaction): [`crate::hub::server::IS_A_HUB`].
pub fn enable(
    store: &SqliteStore,
    config: &ReinConfig,
    opts: &EnableOptions,
) -> ReinResult<EnableOutcome> {
    enable_with(store, config, opts, &TokenSource::Config)
}

pub(crate) fn enable_with(
    store: &SqliteStore,
    config: &ReinConfig,
    opts: &EnableOptions,
    token: &TokenSource,
) -> ReinResult<EnableOutcome> {
    if opts.moved && opts.reset {
        return Err(ReinError::Config(MOVED_AND_RESET.into()));
    }
    let endpoint = client::endpoint(&opts.hub_url, opts.allow_http)
        .map_err(|_| ReinError::Config(URL_NOT_USABLE.into()))?;
    let host = endpoint.host_str().unwrap_or_default().to_string();
    // An in-memory database has no path; a push does not ask it for one.
    let db_path = if state::is_in_memory(store) {
        None
    } else {
        Some(
            state::canonical_db_path(store)
                .ok_or_else(|| ReinError::Config(DB_PATH_UNRESOLVED.into()))?,
        )
    };
    // A push reads `hub_sent` and the outbox between its requests; this
    // must not empty or re-mark them under it.
    let _lock = if db_path.is_none() {
        None
    } else {
        let path =
            crate::ops::adaptive::database_lock_path(store.db_path(), push::PUSH_LOCK_SUFFIX);
        match crate::ops::adaptive::SingleFlightLock::try_acquire(
            &path,
            std::time::SystemTime::now(),
        ) {
            Ok(Some(lock)) => Some(lock),
            Ok(None) => return Err(ReinError::Config(PUSH_IS_RUNNING.into())),
            Err(_) => return Err(ReinError::Config(PUSH_LOCK_NOT_TAKEN.into())),
        }
    };
    let flag = |on: bool| if on { "1" } else { "0" };
    let conn = store.conn();
    let (changed, reset) = outbox::in_transaction(conn, || {
        // A database is a device or a hub, never both: on a hub the outbox
        // triggers would queue every derived memory for upload.
        if crate::hub::server::is_hub(conn)? {
            return Err(ReinError::Config(crate::hub::server::IS_A_HUB.into()));
        }
        let changed = match state::read(conn, state::KEY_HUB_URL)? {
            Some(Some(stored)) if !stored.trim().is_empty() => {
                // `allow_http` only widens the policy; here it normalizes.
                client::endpoint(&stored, true).ok().as_ref() != Some(&endpoint)
            }
            // A URL is recorded and cannot be read: like one that cannot
            // be parsed, it is not the same as any URL, and the caller
            // chooses.
            Some(None) => true,
            _ => false,
        };
        if changed && !opts.moved && !opts.reset {
            return Err(ReinError::Config(CHOOSE_MOVED_OR_RESET.into()));
        }
        let reset = if opts.reset {
            // Another hub holds nothing from this device: what is recorded
            // about the old one, and what was waiting to be sent to it,
            // would keep unchanged memories from ever reaching the new one.
            let dropped = unsent_removals(store)?;
            conn.execute("DELETE FROM hub_sent", [])?;
            conn.execute("DELETE FROM hub_outbox", [])?;
            Some(dropped)
        } else {
            None
        };
        if opts.reset || opts.moved {
            // What the way to the old hub taught: how much a request may
            // hold, and that an item got no answer alone. The way to this
            // hub is another one.
            state::remove(conn, state::KEY_REQUEST_LIMIT)?;
            state::remove(conn, state::KEY_SLOW_ITEM_AT)?;
        }
        state::remove(conn, state::KEY_SLOW_ITEM)?;
        state::set(conn, state::KEY_ENABLED, "1")?;
        state::set(conn, state::KEY_EVER_ENABLED, "1")?;
        // The user has run `enable` again, which is what the marker of a
        // recreated table asks for.
        state::remove(conn, state::KEY_HEALED_AT)?;
        state::set(conn, state::KEY_HUB_URL, opts.hub_url.trim())?;
        state::set(conn, state::KEY_ALLOW_HTTP, flag(opts.allow_http))?;
        state::set(conn, state::KEY_PUSH_AFTER_GC, flag(opts.push_after_gc))?;
        if let Some(path) = &db_path {
            state::set(conn, state::KEY_DB_PATH, path)?;
        }
        // Also records the time: the pushes of the next day do not
        // reconcile again.
        outbox::reconcile(store, &chrono::Utc::now().to_rfc3339())?;
        Ok((changed, reset))
    })?;
    Ok(EnableOutcome {
        host,
        pending: outbox::pending_count(store)?,
        push_after_gc: opts.push_after_gc,
        token_missing: token.token(config).is_none(),
        reset,
        moved: changed && opts.moved,
    })
}

/// The removals the hub will never hear about once `hub_sent` is emptied:
/// every id the hub holds or may hold whose memory is gone or no longer
/// live, split by whether its outbox entry is flagged forgotten. Counted
/// from `hub_sent` and `memories`, not from the outbox: while hub sync is
/// disabled the triggers mark nothing, so a delete made then has no outbox
/// row. Reads only.
fn unsent_removals(store: &SqliteStore) -> ReinResult<Dropped> {
    let (forgets, all): (i64, i64) = store.conn().query_row(
        "SELECT COALESCE(SUM(COALESCE(o.forgotten, 0) != 0), 0), COUNT(*)
           FROM hub_sent s
           LEFT JOIN memories m ON m.id = s.memory_id
           LEFT JOIN hub_outbox o ON o.memory_id = s.memory_id
          WHERE s.content_hash <> ''
            AND (m.id IS NULL OR m.superseded_by IS NOT NULL OR m.status = 'deprecated')",
        [],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    let count = |n: i64| usize::try_from(n).unwrap_or(0);
    Ok(Dropped {
        forgets: count(forgets),
        withdraws: count(all - forgets),
    })
}

impl EnableOutcome {
    /// What `rein hub enable` prints.
    pub fn render(&self) -> String {
        let mut out = format!("Hub sync is enabled for {}.\n", self.host);
        if let Some(dropped) = self.reset {
            out.push_str(&format!(
                "Reset: this device forgot what it believed the hub holds and will upload \
                 everything again. Dropped without being sent to the hub enabled before: {} \
                 forgets and {} withdrawals; that hub keeps those memories.\n",
                dropped.forgets, dropped.withdraws
            ));
        } else if self.moved {
            out.push_str(
                "The hub's address was changed. What this device knows about the hub, and what \
                 is waiting to be sent to it, was kept.\n",
            );
        }
        out.push_str(&format!("Pending items: {}. ", self.pending));
        if self.push_after_gc {
            out.push_str(&format!(
                "`rein hub push` sends them; so does `rein gc` run from the command line, \
                 up to {GC_PUSH_MAX_ITEMS} items each time.\n"
            ));
        } else {
            out.push_str("`rein hub push` sends them; `rein gc` does not.\n");
        }
        out.push_str(
            "What is uploaded, for each long-term memory and for a memory that replaces one \
             already uploaded: the memory text and its metadata (topic, summary, keywords, \
             importance, layer, source, created and updated times); the agent labels of its \
             contributors; their project identifiers, derived from git remotes or directory \
             names; and their first-seen and last-seen times. Vectors are not uploaded.\n",
        );
        if self.token_missing {
            out.push_str(
                "No hub token is set: run `rein keys set REIN_HUB_TOKEN` before the first push.\n",
            );
        }
        out
    }
}

/// What `rein hub disable` prints.
pub const DISABLED_TEXT: &str = "Hub sync is disabled. Nothing is uploaded and the hub's copy \
goes stale until the next `rein hub enable`, which marks every long-term memory and everything \
the hub holds for another look.\n";

/// Switches hub sync off. The tables, the outbox and what the hub is known
/// to hold are kept.
pub fn disable(store: &SqliteStore) -> ReinResult<()> {
    state::set(store.conn(), state::KEY_ENABLED, "0")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HubStatus {
    pub enabled: bool,
    /// Host of the hub URL. Never the path, never credentials.
    pub hub_host: Option<String>,
    pub token_present: bool,
    pub push_after_gc: bool,
    pub pending: usize,
    /// Memories the hub holds from this device.
    pub held: usize,
    /// Ids that were sent and have since been withdrawn.
    pub tombstones: usize,
    pub last_push_at: Option<String>,
    pub last_push_result: Option<String>,
    /// When the outbox was last reconciled: by `rein hub enable`, or by a
    /// push that found the last time more than a day back.
    pub last_reconcile_at: Option<String>,
    /// How many bytes and items a request is held to after one got no
    /// answer in time; `None` at the full size.
    pub request_limit: Option<RequestLimitStatus>,
    /// When a request that held a single item last got no answer in
    /// time.
    pub slow_item_at: Option<String>,
}

/// [`HubStatus::request_limit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RequestLimitStatus {
    pub bytes: usize,
    pub items: usize,
}

fn count(store: &SqliteStore, sql: &str) -> ReinResult<usize> {
    let rows: i64 = store.conn().query_row(sql, [], |row| row.get(0))?;
    Ok(usize::try_from(rows).unwrap_or(0))
}

fn parsed_hub_url(store: &SqliteStore) -> ReinResult<Option<reqwest::Url>> {
    Ok(state::get(store.conn(), state::KEY_HUB_URL)?
        .and_then(|url| reqwest::Url::parse(url.trim()).ok()))
}

pub fn status(store: &SqliteStore, config: &ReinConfig) -> ReinResult<HubStatus> {
    status_with(store, config, &TokenSource::Config)
}

pub(crate) fn status_with(
    store: &SqliteStore,
    config: &ReinConfig,
    token: &TokenSource,
) -> ReinResult<HubStatus> {
    let conn = store.conn();
    Ok(HubStatus {
        enabled: state::is_enabled(conn),
        hub_host: parsed_hub_url(store)?
            .and_then(|url| url.host_str().map(str::to_string))
            .filter(|host| !host.is_empty()),
        token_present: token.token(config).is_some(),
        push_after_gc: state::get(conn, state::KEY_PUSH_AFTER_GC)?.as_deref() == Some("1"),
        pending: outbox::pending_count(store)?,
        held: count(
            store,
            "SELECT COUNT(*) FROM hub_sent WHERE content_hash <> ''",
        )?,
        tombstones: count(
            store,
            "SELECT COUNT(*) FROM hub_sent WHERE content_hash = ''",
        )?,
        last_push_at: state::get(conn, state::KEY_LAST_PUSH_AT)?,
        last_push_result: state::get(conn, state::KEY_LAST_PUSH_RESULT)?,
        last_reconcile_at: state::get(conn, state::KEY_LAST_RECONCILE_AT)?,
        request_limit: Some(crate::hub::push::RequestLimit::read(conn))
            .filter(|limit| *limit != crate::hub::push::RequestLimit::FULL)
            .map(|limit| RequestLimitStatus {
                bytes: limit.bytes,
                items: limit.items,
            }),
        slow_item_at: state::get(conn, state::KEY_SLOW_ITEM_AT)?,
    })
}

impl HubStatus {
    /// What `rein hub status` prints.
    pub fn render(&self) -> String {
        let on_off = |on: bool| if on { "on" } else { "off" };
        // Values of `hub_state`, which anything that can write the
        // database can set: printed like what a device supplied.
        let shown = |value: &str| crate::hub::server::printable(value);
        let last = match (&self.last_push_at, &self.last_push_result) {
            (Some(at), Some(result)) => format!("{} at {}", shown(result), shown(at)),
            (None, Some(result)) => shown(result),
            _ => "never".to_string(),
        };
        let mut out = format!(
            "hub sync:      {}\n\
             hub:           {}\n\
             token:         {}\n\
             push after gc: {}\n\
             pending:       {}\n\
             held:          {}\n\
             tombstones:    {}\n\
             last push:     {}\n\
             reconciled:    {}\n",
            if self.enabled { "enabled" } else { "disabled" },
            self.hub_host.as_deref().unwrap_or("not set"),
            if self.token_present { "set" } else { "missing" },
            on_off(self.push_after_gc),
            self.pending,
            self.held,
            self.tombstones,
            last,
            self.last_reconcile_at
                .as_deref()
                .map_or_else(|| "never".to_string(), shown),
        );
        if let Some(limit) = self.request_limit {
            out.push_str(&format!(
                "requests:      held to {} items and {} bytes each, since one got no answer in \
                 time; twice as much after each push that runs to its end and sent something\n",
                limit.items, limit.bytes
            ));
        }
        if let Some(at) = &self.slow_item_at {
            out.push_str(&format!(
                "slow item:     a request with a single item got no answer in time at {}; \
                 the item stays pending at the end of the queue and every push sends it again\n",
                shown(at)
            ));
        }
        out
    }
}

/// The status plus what is wrong with an enabled setup. While hub sync is
/// disabled `warnings` holds at most the three that do not depend on the
/// switch: [`EVER_ENABLED_DAMAGED`], [`HUB_TABLES_RECREATED`] and
/// [`HUB_ROWS_WITHOUT_SETTINGS`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubDiagnosis {
    pub status: HubStatus,
    pub warnings: Vec<String>,
}

pub fn diagnose(store: &SqliteStore, config: &ReinConfig) -> ReinResult<HubDiagnosis> {
    diagnose_with(store, config, &TokenSource::Config)
}

pub(crate) fn diagnose_with(
    store: &SqliteStore,
    config: &ReinConfig,
    token: &TokenSource,
) -> ReinResult<HubDiagnosis> {
    let status = status_with(store, config, token)?;
    let mut warnings = Vec::new();
    if status.enabled {
        if !status.token_present {
            warnings.push("REIN_HUB_TOKEN is missing (`rein keys set REIN_HUB_TOKEN`)".to_string());
        }
        match parsed_hub_url(store)? {
            Some(url) => {
                let host = url.host_str().unwrap_or("");
                if url.scheme() == "http" && !client::is_loopback_host(host) {
                    warnings
                        .push("the hub URL is plain http to a host that is not loopback".into());
                }
            }
            None => warnings.push("no usable hub URL is recorded (`rein hub enable`)".into()),
        }
        if !state::is_enabled_database(store)? {
            warnings.push(
                "this is not the database hub sync was enabled for (`rein hub enable` again)"
                    .into(),
            );
        }
        if let Some(result) = status.last_push_result.as_deref().filter(|r| *r != "ok") {
            warnings.push(format!("the last push ended with `{result}`"));
        }
        if status.slow_item_at.is_some() {
            warnings.push(SLOW_ITEM.into());
        }
    }
    // Whatever the switch says: the notes are gated on this value.
    let conn = store.conn();
    if state::ever_enabled_is_damaged(conn)? {
        warnings.push(EVER_ENABLED_DAMAGED.into());
    }
    // A row is a marker, whatever it holds. On a hub the marker is
    // reported and cleared by the hub's own commands
    // (`server::TABLES_RECREATED_ON_HUB`): `rein hub enable` is refused
    // there.
    if state::read(conn, state::KEY_HEALED_AT)?.is_some()
        && !matches!(crate::hub::server::is_hub(conn), Ok(true))
    {
        warnings.push(HUB_TABLES_RECREATED.into());
    }
    if !state::ever_enabled(conn)? {
        let rows: bool = conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM hub_sent) OR EXISTS (SELECT 1 FROM hub_outbox)",
            [],
            |row| row.get(0),
        )?;
        if rows {
            warnings.push(HUB_ROWS_WITHOUT_SETTINGS.into());
        }
    }
    Ok(HubDiagnosis { status, warnings })
}

/// The warning while `rein hub status` shows a slow item.
pub const SLOW_ITEM: &str = "a request that held a single item got no answer within the time \
a request is given. The item stays pending at the end of the queue: every push sends it again after what was \
queued before it, and what is queued after it waits for the push that follows. \
Either the connection is too slow for an item of its size, or the hub takes too long to answer \
(`rein doctor` on the hub)";

/// The warning for an `ever_enabled` that holds anything but the text `1`.
pub const EVER_ENABLED_DAMAGED: &str = "the setting `ever_enabled` holds a value other than `1`: \
any value but `0` is read as \"hub sync was enabled on this database\", `0` as never enabled \
unless hub sync is switched on (`rein hub enable` writes it again)";

/// The warning while `hub_state.healed_at` exists
/// ([`state::KEY_HEALED_AT`]): an open of the database recreated a hub table
/// that was missing, empty. `rein hub enable` removes the marker.
pub const HUB_TABLES_RECREATED: &str = "a missing hub table was recreated empty when the database \
was opened: what this device knew about the hub (its settings, what the hub holds, what was \
waiting to be sent) may be gone. Run `rein hub enable --hub <url>` again, with `--reset` if the \
record of what the hub holds was lost; that also clears this warning";

/// The warning for rows in `hub_sent` or `hub_outbox` on a database where
/// neither `ever_enabled` nor the switch says hub sync was used
/// ([`state::ever_enabled`]): the rows were written by a hub sync whose
/// settings are gone.
pub const HUB_ROWS_WITHOUT_SETTINGS: &str = "the hub tables hold rows, but no setting says hub \
sync was ever enabled on this database: its settings were lost, and forgets are not recorded \
for the hub until `rein hub enable --hub <url>` is run again (with `--reset` if the hub changed)";

/// The hub tables this database cannot do without and does not have:
/// `hub_state`, `hub_outbox`, `hub_sent`, in that order. Empty when all
/// three exist.
///
/// `hub_state` and `hub_outbox` are needed by every database: the
/// `hub_outbox_*` triggers name them, and SQLite resolves a trigger's
/// tables when the statement that fires it is prepared, so without one of
/// them storing and deleting a memory, and changing a column the update
/// trigger names, fail with "no such table", whatever the switch says and
/// whether or not the hub was ever enabled. `hub_sent` is in no trigger. It
/// is needed once the hub was ever enabled ([`state::ever_enabled`]; a
/// damaged value counts as enabled): a forget then fails as a whole without
/// it ([`outbox::note_forgotten`]). Without `hub_state` nobody can say
/// whether the hub was ever enabled, and a missing `hub_sent` is reported
/// with it.
///
/// The next open of the database recreates what is missing
/// (`store/schema.rs`, `heal_hub_tables`), so this is seen only by a
/// process that opened the database before the table went. After that
/// open the report is [`HUB_TABLES_RECREATED`].
pub fn missing_tables(store: &SqliteStore) -> ReinResult<Vec<&'static str>> {
    let conn = store.conn();
    let mut missing = Vec::new();
    for table in ["hub_state", "hub_outbox", "hub_sent"] {
        let exists: bool = conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
            rusqlite::params![table],
            |row| row.get(0),
        )?;
        if !exists {
            missing.push(table);
        }
    }
    if missing.contains(&"hub_sent")
        && !missing.contains(&"hub_state")
        && !state::ever_enabled(conn)?
    {
        missing.retain(|table| *table != "hub_sent");
    }
    Ok(missing)
}

/// How long ago `at` (RFC 3339) was, in one unit: `45s`, `12m`, `3h`, `9d`.
pub fn age_of(at: &str, now: chrono::DateTime<chrono::Utc>) -> Option<String> {
    let then = chrono::DateTime::parse_from_rfc3339(at).ok()?;
    let secs = (now - then.with_timezone(&chrono::Utc))
        .num_seconds()
        .max(0);
    Some(match secs {
        s if s < 120 => format!("{s}s"),
        s if s < 2 * 3600 => format!("{}m", s / 60),
        s if s < 2 * 86_400 => format!("{}h", s / 3600),
        s => format!("{}d", s / 86_400),
    })
}

/// Runs a push for `rein hub push`.
pub fn push_now(
    store: &SqliteStore,
    config: &ReinConfig,
    dry_run: bool,
    limit: Option<usize>,
) -> ReinResult<PushReport> {
    push_now_with(store, config, dry_run, limit, Settings::default())
}

pub(crate) fn push_now_with(
    store: &SqliteStore,
    config: &ReinConfig,
    dry_run: bool,
    limit: Option<usize>,
    settings: Settings,
) -> ReinResult<PushReport> {
    push::run_push_with(
        store,
        config,
        PushOptions {
            dry_run,
            max_items: limit,
        },
        settings,
    )
}

/// What `rein hub push` reports for a push that failed locally (the `Err`
/// of [`push_now`]): a fixed sentence and the kind of the error, never the
/// error's own text, which can quote the database path or what is stored.
/// The text is logged at debug level.
pub fn render_push_failure(error: &ReinError) -> String {
    tracing::debug!(error = %error, "hub push failed locally");
    format!(
        "hub push failed with a local {} error before it could finish; what it had settled \
         stays settled, and the rest is still pending. `rein doctor` checks the hub tables",
        failure_kind(error)
    )
}

/// What `rein hub enable`, `rein hub disable` and `rein hub status` report
/// for a local failure, like [`render_push_failure`] for a push: a fixed
/// sentence and the kind of the error, never the error's own text, which
/// can quote the database path or what is stored. `command` is the
/// subcommand's name. The text is logged at debug level.
///
/// The exception is what `rein hub enable` says itself when it refuses
/// ([`ENABLE_REFUSALS`]): those sentences are fixed, quote nothing, and are
/// what the user has to read, so they are returned as they are.
pub fn render_failure(command: &'static str, error: &ReinError) -> String {
    if command == "enable" {
        if let ReinError::Config(text) = error {
            if ENABLE_REFUSALS.contains(&text.as_str()) {
                // As the command printed it before: the variant's prefix
                // and the sentence.
                return error.to_string();
            }
        }
    }
    tracing::debug!(command, error = %error, "hub command failed locally");
    format!(
        "hub {command} failed with a local {} error. `rein doctor` checks the hub tables",
        failure_kind(error)
    )
}

/// The kind of a local error, in words that quote nothing: the variant,
/// and for a failure SQLite reported its result code by name.
pub(crate) fn failure_kind(error: &ReinError) -> String {
    match error {
        ReinError::Kinded { inner, .. } => failure_kind(inner),
        ReinError::Database(rusqlite::Error::SqliteFailure(failure, _)) => {
            format!("database ({:?})", failure.code)
        }
        ReinError::Database(_) => "database".into(),
        ReinError::Serialization(_) => "serialization".into(),
        ReinError::Config(_) => "config".into(),
        ReinError::Io(_) => "io".into(),
        ReinError::NotFound(_) => "not-found".into(),
        ReinError::VectorProvenance(_) => "vector".into(),
        ReinError::Embedding(_) => "embedding".into(),
        ReinError::Extract(_) => "extraction".into(),
        ReinError::Network(_) => "network".into(),
    }
}

/// Whether `rein hub push` exits with 0 for this report: the result is
/// `ok`, `busy` or `dry_run`. `not_accepted`, `partial` and every result
/// that stopped the push exit with 1.
pub fn push_succeeded(report: &PushReport) -> bool {
    matches!(report.result, "ok" | "busy" | "dry_run")
}

/// What `rein hub push` prints.
pub fn render_push(report: &PushReport) -> String {
    let mut out = format!("hub push: {}\n", report.result);
    let counts = if report.result == "dry_run" {
        let unreadable = if report.errors > 0 {
            format!("; entries that could not be read {}", report.errors)
        } else {
            String::new()
        };
        format!(
            "  would send: {} upserts, {} withdrawals, {} forgets; deferred {}; outbox \
             {}{unreadable}\n",
            report.upserted, report.withdrawn, report.forgotten, report.deferred, report.remaining
        )
    } else {
        format!(
            "  upserted {}, withdrawn {}, forgotten {}, unchanged {}, rejected {}, stale {}, \
             unanswered {}, errors {}, deferred {}, remaining {}\n",
            report.upserted,
            report.withdrawn,
            report.forgotten,
            report.unchanged,
            report.rejected,
            report.stale,
            report.unanswered,
            report.errors,
            report.deferred,
            report.remaining
        )
    };
    out.push_str(&counts);
    let hint = match report.result {
        "disabled" => "hub sync is off; `rein hub enable --hub <url>` switches it on",
        "unauthorized" => {
            "the hub token is missing or was refused; set it with `rein keys set REIN_HUB_TOKEN`"
        }
        "forbidden" => {
            "the request was refused with 403, which is not about the token (a hub answers a \
             token it does not know with 401): either the host name in the hub URL is not one \
             the hub accepts (on the hub, list it in `[server].allowed_hosts`), or a proxy in \
             front of the hub refused the request"
        }
        "unreachable" => {
            "the hub did not answer, or not in time; what is pending stays pending (`rein hub \
             status` shows it when the next push sends smaller requests)"
        }
        "protocol" => {
            "the URL did not answer like a rein hub's push endpoint of this version; check the \
             hub URL"
        }
        "not_accepted" => {
            "the hub answered and accepted none of the items it was sent (see `rejected`, \
             `stale` and `unanswered`); they stay pending"
        }
        "partial" => {
            "some entries could not be read locally and were skipped (see `errors`); the rest \
             was sent"
        }
        "config" => "the recorded hub URL is not usable; run `rein hub enable` again",
        "wrong_database" => {
            "this is not the database hub sync was enabled for; run `rein hub enable` again"
        }
        "busy" => "another push is running",
        "lock_error" => "the push lock next to the database could not be taken",
        _ => return out,
    };
    out.push_str(&format!("  {hint}\n"));
    out
}

/// Whether a gc run should be followed by a push: only a real run on the
/// command line, with hub sync enabled and `push_after_gc` on.
pub fn wants_push_after_gc(store: &SqliteStore, cli_surface: bool, dry_run: bool) -> bool {
    let conn = store.conn();
    cli_surface
        && !dry_run
        && state::is_enabled(conn)
        && matches!(state::get(conn, state::KEY_PUSH_AFTER_GC), Ok(Some(v)) if v == "1")
}

/// The push that follows a gc run: at most [`GC_PUSH_MAX_ITEMS`] items.
/// Returns the result word; `error` stands for a local failure. Never
/// fails: a push that did not end `ok` (`not_accepted` included) is logged here as one WARN line
/// carrying only that word (next to whatever WARN the push itself wrote
/// when it stopped) and left for the next one.
pub fn push_after_gc(store: &SqliteStore, config: &ReinConfig) -> &'static str {
    push_after_gc_with(store, config, Settings::default())
}

pub(crate) fn push_after_gc_with(
    store: &SqliteStore,
    config: &ReinConfig,
    settings: Settings,
) -> &'static str {
    let opts = PushOptions {
        dry_run: false,
        max_items: Some(GC_PUSH_MAX_ITEMS),
    };
    // The error text of a local failure can quote a path; only a fixed
    // word is logged.
    let result = match push::run_push_with(store, config, opts, settings) {
        Ok(report) => report.result,
        Err(_) => "error",
    };
    if result != "ok" {
        tracing::warn!(result, "hub push after gc did not complete");
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub::client::Transport;
    use crate::hub::tests::{memory, Captured};
    use crate::stub_http::{StubRequest, StubServer};
    use crate::types::traits::MemoryStore;
    use crate::types::MemoryLayer;
    use serde_json::{json, Value};

    const TOKEN: &str = "test-hub-token-3f2a";

    use crate::hub::push::HUB_TOKEN_SECRET;

    fn with_token() -> ReinConfig {
        let mut config = ReinConfig::default();
        config
            .secrets
            .insert(HUB_TOKEN_SECRET.to_string(), TOKEN.to_string());
        config
    }

    /// The token exactly as the test's config holds it, and nothing from
    /// the environment of the test run: a `REIN_HUB_TOKEN` exported in a
    /// developer's shell changes no result here.
    fn pinned(config: &ReinConfig) -> TokenSource {
        TokenSource::Fixed(config.secrets.get(HUB_TOKEN_SECRET).cloned())
    }

    // These stand in for the functions of the same names in every test
    // below, with the token pinned.
    fn enable(
        store: &SqliteStore,
        config: &ReinConfig,
        opts: &EnableOptions,
    ) -> ReinResult<EnableOutcome> {
        enable_with(store, config, opts, &pinned(config))
    }

    fn status(store: &SqliteStore, config: &ReinConfig) -> ReinResult<HubStatus> {
        status_with(store, config, &pinned(config))
    }

    fn diagnose(store: &SqliteStore, config: &ReinConfig) -> ReinResult<HubDiagnosis> {
        diagnose_with(store, config, &pinned(config))
    }

    fn opts(url: &str) -> EnableOptions {
        EnableOptions {
            hub_url: url.to_string(),
            allow_http: false,
            push_after_gc: true,
            moved: false,
            reset: false,
        }
    }

    fn moved(url: &str) -> EnableOptions {
        EnableOptions {
            moved: true,
            ..opts(url)
        }
    }

    fn reset(url: &str) -> EnableOptions {
        EnableOptions {
            reset: true,
            ..opts(url)
        }
    }

    fn test_settings() -> Settings {
        Settings {
            transport: Transport::for_test(),
            token: TokenSource::Fixed(Some(TOKEN.to_string())),
            ..Settings::default()
        }
    }

    fn file_store(dir: &tempfile::TempDir) -> SqliteStore {
        SqliteStore::new(&dir.path().join("memories.db"), "test-model", 3072).unwrap()
    }

    fn ltm(store: &SqliteStore, text: &str) -> String {
        store.store(memory("t", text, MemoryLayer::LTM)).unwrap()
    }

    fn get(store: &SqliteStore, key: &str) -> Option<String> {
        state::get(store.conn(), key).unwrap()
    }

    fn state_rows(store: &SqliteStore) -> i64 {
        store
            .conn()
            .query_row("SELECT COUNT(*) FROM hub_state", [], |r| r.get(0))
            .unwrap()
    }

    fn items(req: &StubRequest) -> Vec<Value> {
        req.json()["items"].as_array().cloned().unwrap_or_default()
    }

    fn accepting_stub() -> StubServer {
        StubServer::start_with(|req| {
            let results: Vec<Value> = items(req)
                .iter()
                .map(|item| {
                    let status = if item["op"] == "upsert" {
                        "stored"
                    } else {
                        "removed"
                    };
                    json!({"origin_id": item["origin_id"], "status": status, "rev": item["rev"]})
                })
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        })
    }

    // ── enable ──────────────────────────────────────────────────────────

    #[test]
    fn enable_records_the_settings_marks_and_reports() {
        let dir = tempfile::tempdir().unwrap();
        let store = file_store(&dir);
        // Written while the switch was off: no trigger marked them.
        let a = ltm(&store, "long term one");
        let b = ltm(&store, "long term two");
        store
            .store(memory("t", "short term", MemoryLayer::STM))
            .unwrap();
        assert_eq!(outbox::pending_count(&store).unwrap(), 0);

        let outcome = enable(
            &store,
            &ReinConfig::default(),
            &opts("  https://hub.example/base/  "),
        )
        .unwrap();
        assert_eq!(
            outcome,
            EnableOutcome {
                host: "hub.example".into(),
                pending: 2,
                push_after_gc: true,
                token_missing: true,
                reset: None,
                moved: false,
            }
        );
        assert_eq!(get(&store, state::KEY_ENABLED).as_deref(), Some("1"));
        assert_eq!(
            get(&store, state::KEY_HUB_URL).as_deref(),
            Some("https://hub.example/base/")
        );
        assert_eq!(get(&store, state::KEY_ALLOW_HTTP).as_deref(), Some("0"));
        assert_eq!(get(&store, state::KEY_PUSH_AFTER_GC).as_deref(), Some("1"));
        let canonical = std::fs::canonicalize(store.db_path()).unwrap();
        assert_eq!(
            get(&store, state::KEY_DB_PATH).as_deref(),
            canonical.to_str()
        );
        assert!(state::is_enabled_database(&store).unwrap());
        let mut marked: Vec<String> = outbox::pending(&store, 100)
            .unwrap()
            .into_iter()
            .map(|p| p.memory_id)
            .collect();
        marked.sort();
        let mut expected = vec![a, b];
        expected.sort();
        assert_eq!(
            marked, expected,
            "the long-term memories, not the short-term one"
        );

        // Again, with the other options: safe to repeat, settings replaced.
        let again = enable(
            &store,
            &with_token(),
            &EnableOptions {
                allow_http: true,
                push_after_gc: false,
                ..moved("http://hub.example")
            },
        )
        .unwrap();
        assert!(again.moved);
        assert_eq!((again.pending, again.token_missing), (2, false));
        assert!(!again.push_after_gc);
        assert_eq!(get(&store, state::KEY_ALLOW_HTTP).as_deref(), Some("1"));
        assert_eq!(get(&store, state::KEY_PUSH_AFTER_GC).as_deref(), Some("0"));
    }

    /// What pushes to the hub enabled before recorded about the way to it
    /// (the size a request is held to, an item that got no answer alone)
    /// goes with `--reset` and with `--moved`; enabling the same hub again
    /// keeps it.
    #[test]
    fn enable_with_reset_or_moved_forgets_what_the_old_way_to_the_hub_taught() {
        let learned = |store: &SqliteStore| {
            (
                get(store, state::KEY_REQUEST_LIMIT),
                get(store, state::KEY_SLOW_ITEM_AT),
                get(store, state::KEY_SLOW_ITEM),
            )
        };
        type Options = fn(&str) -> EnableOptions;
        let cases: [(&str, Options, bool); 4] = [
            ("https://hub.example", opts, true),
            ("https://other.example", moved, false),
            ("https://hub.example", moved, false),
            ("https://other.example", reset, false),
        ];
        for (url, how, kept) in cases {
            let store = SqliteStore::in_memory().unwrap();
            enable(&store, &with_token(), &opts("https://hub.example")).unwrap();
            let conn = store.conn();
            state::set(conn, state::KEY_REQUEST_LIMIT, "4096:1").unwrap();
            state::set(conn, state::KEY_SLOW_ITEM_AT, "2026-01-01T00:00:00Z").unwrap();
            state::set(conn, state::KEY_SLOW_ITEM, "1:1:7:some-memory").unwrap();
            enable(&store, &with_token(), &how(url)).unwrap();
            let expected = if kept {
                (
                    Some("4096:1".to_string()),
                    Some("2026-01-01T00:00:00Z".to_string()),
                    None,
                )
            } else {
                (None, None, None)
            };
            assert_eq!(learned(&store), expected, "{url}");
        }
    }

    #[test]
    fn enable_refuses_a_url_the_client_would_refuse_and_writes_nothing() {
        let store = SqliteStore::in_memory().unwrap();
        ltm(&store, "long term");
        for url in [
            "http://hub.example",
            "ftp://hub.example",
            "",
            "https://user:pw@hub.example",
            "https://hub.example/?token=secret-in-query",
        ] {
            let err = enable(&store, &with_token(), &opts(url)).unwrap_err();
            let text = err.to_string();
            assert!(text.contains("hub URL"), "{text}");
            assert!(!text.contains("secret-in-query") && !text.contains("pw@"));
            assert_eq!(state_rows(&store), 0, "{url:?}");
            assert_eq!(outbox::pending_count(&store).unwrap(), 0, "{url:?}");
        }
        // With --allow-http the same plain-http URL is taken.
        let allowed = EnableOptions {
            allow_http: true,
            ..opts("http://hub.example")
        };
        assert!(enable(&store, &with_token(), &allowed).is_ok());
    }

    #[test]
    fn enable_on_an_in_memory_database_records_no_path() {
        let store = SqliteStore::in_memory().unwrap();
        let outcome = enable(&store, &with_token(), &opts("https://hub.example")).unwrap();
        assert_eq!(outcome.pending, 0);
        assert_eq!(get(&store, state::KEY_DB_PATH), None);
        assert!(state::is_enabled_database(&store).unwrap());
    }

    #[test]
    fn enable_marks_what_the_hub_holds_for_another_look() {
        let stub = accepting_stub();
        let store = SqliteStore::in_memory().unwrap();
        enable(&store, &with_token(), &opts(&stub.url)).unwrap();
        let kept = ltm(&store, "kept");
        let gone = ltm(&store, "deleted while disabled");
        let report = push::run_push_with(
            &store,
            &with_token(),
            PushOptions::default(),
            test_settings(),
        )
        .unwrap();
        assert_eq!((report.result, report.upserted), ("ok", 2));

        disable(&store).unwrap();
        store.delete(&gone).unwrap();
        assert_eq!(
            outbox::pending_count(&store).unwrap(),
            0,
            "nothing marked while off"
        );

        let outcome = enable(&store, &with_token(), &opts(&stub.url)).unwrap();
        assert_eq!(
            outcome.pending, 2,
            "the live one and the id the hub still holds"
        );
        let report = push::run_push_with(
            &store,
            &with_token(),
            PushOptions::default(),
            test_settings(),
        )
        .unwrap();
        assert_eq!(
            (report.result, report.withdrawn, report.upserted),
            ("ok", 1, 0)
        );
        assert_eq!(status(&store, &with_token()).unwrap().held, 1);
        let _ = kept;
    }

    #[test]
    fn a_file_database_enabled_here_pushes() {
        let stub = accepting_stub();
        let dir = tempfile::tempdir().unwrap();
        let store = file_store(&dir);
        ltm(&store, "on disk");
        let outcome = enable(&store, &with_token(), &opts(&stub.url)).unwrap();
        assert_eq!((outcome.pending, outcome.token_missing), (1, false));
        let report = push::run_push_with(
            &store,
            &with_token(),
            PushOptions::default(),
            test_settings(),
        )
        .unwrap();
        assert_eq!(
            (report.result, report.upserted, report.remaining),
            ("ok", 1, 0)
        );
    }

    #[test]
    fn the_enable_text_says_what_is_uploaded() {
        let outcome = EnableOutcome {
            host: "hub.example".into(),
            pending: 2,
            push_after_gc: true,
            token_missing: true,
            reset: None,
            moved: false,
        };
        assert_eq!(
            outcome.render(),
            "Hub sync is enabled for hub.example.\n\
             Pending items: 2. `rein hub push` sends them; so does `rein gc` run from the \
             command line, up to 500 items each time.\n\
             What is uploaded, for each long-term memory and for a memory that replaces one \
             already uploaded: the memory text and its metadata (topic, summary, keywords, \
             importance, layer, source, created and updated times); the agent labels of its \
             contributors; their project identifiers, derived from git remotes or directory \
             names; and their first-seen and last-seen times. Vectors are not uploaded.\n\
             No hub token is set: run `rein keys set REIN_HUB_TOKEN` before the first push.\n"
        );
        let quiet = EnableOutcome {
            push_after_gc: false,
            token_missing: false,
            ..outcome
        };
        let text = quiet.render();
        assert!(text.contains("`rein hub push` sends them; `rein gc` does not.\n"));
        assert!(!text.contains("REIN_HUB_TOKEN"));
    }

    #[test]
    fn the_enable_text_says_what_a_reset_dropped_and_when_the_address_moved() {
        let outcome = EnableOutcome {
            host: "new-hub.example".into(),
            pending: 3,
            push_after_gc: false,
            token_missing: false,
            reset: Some(Dropped {
                forgets: 2,
                withdraws: 5,
            }),
            moved: false,
        };
        let text = outcome.render();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "Hub sync is enabled for new-hub.example.");
        assert_eq!(
            lines[1],
            "Reset: this device forgot what it believed the hub holds and will upload everything \
             again. Dropped without being sent to the hub enabled before: 2 forgets and 5 \
             withdrawals; that hub keeps those memories."
        );
        assert!(lines[2].starts_with("Pending items: 3. "));
        let moved = EnableOutcome {
            reset: None,
            moved: true,
            ..outcome.clone()
        };
        assert_eq!(
            moved.render().lines().nth(1),
            Some(
                "The hub's address was changed. What this device knows about the hub, and what \
                 is waiting to be sent to it, was kept."
            )
        );
        let plain = EnableOutcome {
            reset: None,
            moved: false,
            ..outcome
        };
        assert!(!plain.render().contains("Reset") && !plain.render().contains("address"));
    }

    fn sent_rows(store: &SqliteStore) -> usize {
        count(store, "SELECT COUNT(*) FROM hub_sent").unwrap()
    }

    fn push_ok(store: &SqliteStore) -> PushReport {
        let report = push::run_push_with(
            store,
            &with_token(),
            PushOptions::default(),
            test_settings(),
        )
        .unwrap();
        assert_eq!(report.result, "ok");
        report
    }

    /// Everything `enable` may change, as text.
    fn hub_rows(store: &SqliteStore) -> Vec<String> {
        let mut rows = Vec::new();
        for sql in [
            "SELECT 'state', key, value FROM hub_state ORDER BY key",
            "SELECT 'outbox', memory_id, seq || '/' || forgotten || '/' || supersedes \
             FROM hub_outbox ORDER BY memory_id",
            "SELECT 'sent', memory_id, content_hash FROM hub_sent ORDER BY memory_id",
        ] {
            let mut stmt = store.conn().prepare(sql).unwrap();
            let found = stmt
                .query_map([], |r| {
                    Ok(format!(
                        "{}|{}|{}",
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?
                    ))
                })
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            rows.extend(found);
        }
        rows
    }

    /// Enabled for hub A with three memories held, one deleted and one
    /// forgotten since (both still waiting to be sent), and one superseded.
    /// Returns the ids of the live long-term memories.
    fn enabled_with_pending_removals(store: &SqliteStore, hub_a: &StubServer) -> Vec<String> {
        enable(store, &with_token(), &opts(&hub_a.url)).unwrap();
        let kept = vec![ltm(store, "one"), ltm(store, "two"), ltm(store, "three")];
        let deleted = ltm(store, "deleted after the push to the old hub");
        let forgotten = ltm(store, "forgotten after the push to the old hub");
        let superseded = ltm(store, "superseded after the push to the old hub");
        assert_eq!(push_ok(store).upserted, 6);
        store.delete(&deleted).unwrap();
        store.delete_forgetting(&forgotten).unwrap();
        store.mark_superseded(&superseded, &kept[0]).unwrap();
        kept
    }

    #[test]
    fn a_different_endpoint_is_refused_until_the_user_says_moved_or_reset() {
        let hub_a = accepting_stub();
        let store = SqliteStore::in_memory().unwrap();
        enabled_with_pending_removals(&store, &hub_a);
        let before = hub_rows(&store);
        let port: u16 = hub_a.url.rsplit(':').next().unwrap().parse().unwrap();
        for other in [
            format!("http://localhost:{port}"),
            format!("http://127.0.0.1:{}", port.wrapping_add(1).max(1024)),
            format!("https://127.0.0.1:{port}"),
            format!("{}/base", hub_a.url),
            format!("{}/base/", hub_a.url),
        ] {
            let err = enable(&store, &with_token(), &opts(&other)).unwrap_err();
            let text = err.to_string();
            assert!(
                text.contains("--moved") && text.contains("--reset"),
                "{text}"
            );
            assert!(
                !text.contains("127.0.0.1") && !text.contains("localhost"),
                "{text}"
            );
            assert!(!text.contains(&port.to_string()), "{text}");
            assert_eq!(hub_rows(&store), before, "{other}: nothing changed");
        }
        // The same endpoint written differently is not a change.
        let upper = hub_a.url.replace("http://", "HTTP://");
        for same in [hub_a.url.clone(), format!("{}/", hub_a.url), upper] {
            let outcome = enable(&store, &with_token(), &opts(&same)).unwrap();
            assert_eq!((outcome.reset, outcome.moved), (None, false), "{same}");
            assert_eq!(sent_rows(&store), 6, "{same}");
        }
        // Both flags at once say nothing.
        let both = EnableOptions {
            moved: true,
            reset: true,
            ..opts(&hub_a.url)
        };
        assert!(enable(&store, &with_token(), &both).is_err());

        // The default port written out is the same endpoint too.
        let store = SqliteStore::in_memory().unwrap();
        enable(&store, &with_token(), &opts("https://hub.example")).unwrap();
        assert!(enable(&store, &with_token(), &opts("https://hub.example:443")).is_ok());
        assert!(enable(&store, &with_token(), &opts("https://hub.example:8443")).is_err());
        // Still the same hub after a disable.
        disable(&store).unwrap();
        assert!(enable(&store, &with_token(), &opts("https://hub.example")).is_ok());
        assert!(enable(&store, &with_token(), &opts("https://other.example")).is_err());
    }

    #[test]
    fn moved_keeps_what_the_hub_holds_and_what_is_waiting() {
        let hub_a = accepting_stub();
        let hub_b = accepting_stub();
        let store = SqliteStore::in_memory().unwrap();
        enabled_with_pending_removals(&store, &hub_a);
        let requests_to_a = hub_a.requests().len();

        let outcome = enable(&store, &with_token(), &moved(&hub_b.url)).unwrap();
        assert_eq!((outcome.reset, outcome.moved), (None, true));
        assert_eq!(sent_rows(&store), 6, "what the hub holds is kept");
        assert_eq!(get(&store, state::KEY_HUB_URL), Some(hub_b.url.clone()));

        // The removals that were waiting go to the new address.
        let report = push_ok(&store);
        assert_eq!((report.withdrawn, report.forgotten), (1, 1));
        let ops: Vec<String> = hub_b
            .requests()
            .iter()
            .flat_map(items)
            .map(|item| item["op"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(ops.iter().filter(|op| *op == "forget").count(), 1);
        assert_eq!(ops.iter().filter(|op| *op == "withdraw").count(), 1);
        assert_eq!(
            ops.iter().filter(|op| *op == "upsert").count(),
            1,
            "only the survivor that replaces the superseded memory: {ops:?}"
        );
        assert_eq!(hub_a.requests().len(), requests_to_a);
        // With an unchanged address the flag changes nothing.
        let again = enable(&store, &with_token(), &moved(&hub_b.url)).unwrap();
        assert!(!again.moved);
    }

    #[test]
    fn reset_forgets_what_the_hub_holds_says_what_it_drops_and_uploads_everything() {
        let hub_a = accepting_stub();
        let hub_b = accepting_stub();
        let store = SqliteStore::in_memory().unwrap();
        let kept = enabled_with_pending_removals(&store, &hub_a);
        let rev_before = get(&store, state::KEY_REV);
        let requests_to_a = hub_a.requests().len();

        let outcome = enable(&store, &with_token(), &reset(&hub_b.url)).unwrap();
        assert_eq!(
            outcome.reset,
            Some(Dropped {
                forgets: 1,
                // The deleted memory, and the superseded one its survivor's
                // upsert would have removed.
                withdraws: 2,
            })
        );
        assert!(!outcome.moved);
        assert!(outcome.render().contains("1 forgets and 2 withdrawals"));
        assert_eq!(sent_rows(&store), 0, "nothing is believed about the hub");
        assert_eq!(outcome.pending, 3, "every live long-term memory");
        assert_eq!(get(&store, state::KEY_REV), rev_before, "rev never resets");

        assert_eq!(push_ok(&store).upserted, 3);
        let mut sent_to_b: Vec<String> = hub_b
            .requests()
            .iter()
            .flat_map(items)
            .map(|item| {
                assert_eq!(item["op"], "upsert");
                item["origin_id"].as_str().unwrap().to_string()
            })
            .collect();
        sent_to_b.sort();
        let mut expected = kept.clone();
        expected.sort();
        assert_eq!(sent_to_b, expected);
        assert_eq!(
            hub_a.requests().len(),
            requests_to_a,
            "the old hub hears nothing"
        );
        assert_eq!(sent_rows(&store), 3);

        // With an unchanged address: allowed, and everything goes again.
        let again = enable(&store, &with_token(), &reset(&hub_b.url)).unwrap();
        assert_eq!(
            again.reset,
            Some(Dropped {
                forgets: 0,
                withdraws: 0
            })
        );
        assert_eq!(sent_rows(&store), 0);
        assert_eq!(push_ok(&store).upserted, 3);
        // On a database that never enabled hub sync it drops nothing.
        let fresh = SqliteStore::in_memory().unwrap();
        let first = enable(&fresh, &with_token(), &reset("https://hub.example")).unwrap();
        assert_eq!(
            first.reset,
            Some(Dropped {
                forgets: 0,
                withdraws: 0
            })
        );
    }

    /// While hub sync is disabled the triggers mark nothing, so the outbox
    /// does not know about a delete made then. What the old hub is left
    /// with is counted from what it holds, not from what is queued.
    #[test]
    fn reset_counts_what_was_removed_while_hub_sync_was_disabled() {
        let hub_a = accepting_stub();
        let store = SqliteStore::in_memory().unwrap();
        enable(&store, &with_token(), &opts(&hub_a.url)).unwrap();
        let kept = ltm(&store, "kept");
        let deleted = ltm(&store, "deleted while disabled");
        let forgotten = ltm(&store, "forgotten while disabled");
        let superseded = ltm(&store, "superseded while disabled");
        let deprecated = ltm(&store, "deprecated while disabled");
        let never_sent = {
            assert_eq!(push_ok(&store).upserted, 5);
            disable(&store).unwrap();
            ltm(&store, "written and deleted while disabled")
        };
        store.delete(&never_sent).unwrap();
        store.delete(&deleted).unwrap();
        store.delete_forgetting(&forgotten).unwrap();
        store.mark_superseded(&superseded, &kept).unwrap();
        store
            .conn()
            .execute(
                "UPDATE memories SET status = 'deprecated' WHERE id = ?1",
                rusqlite::params![deprecated],
            )
            .unwrap();
        assert!(
            outbox::pending_entry(&store, &deleted).unwrap().is_none(),
            "the outbox knows nothing of the delete"
        );

        let outcome = enable(&store, &with_token(), &reset("https://other.example")).unwrap();
        assert_eq!(
            outcome.reset,
            Some(Dropped {
                forgets: 1,
                // Deleted, superseded and deprecated.
                withdraws: 3,
            })
        );
        let text = outcome.render();
        assert!(text.contains("1 forgets and 3 withdrawals"), "{text}");
    }

    #[test]
    fn enable_waits_for_no_push_and_changes_nothing_while_one_runs() {
        use crate::ops::adaptive::{database_lock_path, SingleFlightLock};
        let dir = tempfile::tempdir().unwrap();
        let store = file_store(&dir);
        ltm(&store, "long term");
        let lock = database_lock_path(store.db_path(), push::PUSH_LOCK_SUFFIX);
        let holder = SingleFlightLock::try_acquire(&lock, std::time::SystemTime::now())
            .unwrap()
            .expect("the test holds the push lock");
        let err = enable(&store, &with_token(), &opts("https://hub.example")).unwrap_err();
        assert!(err.to_string().contains("push is running"), "{err}");
        assert_eq!(state_rows(&store), 0, "nothing was written");
        assert_eq!(outbox::pending_count(&store).unwrap(), 0);

        drop(holder);
        let outcome = enable(&store, &with_token(), &opts("https://hub.example")).unwrap();
        assert_eq!(outcome.pending, 1);
        // The lock was released again: a second enable takes it.
        assert!(enable(&store, &with_token(), &opts("https://hub.example")).is_ok());
    }

    #[test]
    fn enable_finds_long_term_memories_superseded_before_the_hub_was_ever_enabled() {
        let stub = accepting_stub();
        let store = SqliteStore::in_memory().unwrap();
        let stm = |text: &str| store.store(memory("t", text, MemoryLayer::STM)).unwrap();
        // Long-term, replaced by a short-term one.
        let old = ltm(&store, "old");
        let tip = stm("short-term successor");
        store.mark_superseded(&old, &tip).unwrap();
        // A chain: long-term, short-term, short-term.
        let first = ltm(&store, "first of a chain");
        let middle = stm("middle");
        let last = stm("end of the chain");
        store.mark_superseded(&first, &middle).unwrap();
        store.mark_superseded(&middle, &last).unwrap();
        // A chain that ends in nothing live: a deprecated tip, a missing one.
        let lost = ltm(&store, "its successor is deprecated");
        let deprecated = stm("deprecated successor");
        store.mark_superseded(&lost, &deprecated).unwrap();
        let dangling = ltm(&store, "its successor is gone");
        store
            .conn()
            .execute(
                "UPDATE memories SET status = 'deprecated' WHERE id = ?1",
                rusqlite::params![deprecated],
            )
            .unwrap();
        store
            .conn()
            .execute(
                "UPDATE memories SET superseded_by = 'no-such-id' WHERE id = ?1",
                rusqlite::params![dangling],
            )
            .unwrap();
        // A short-term memory replaced by a short-term one: not sent.
        let plain = stm("short-term, replaced");
        let plain_tip = stm("short-term tip");
        store.mark_superseded(&plain, &plain_tip).unwrap();
        assert_eq!(outbox::pending_count(&store).unwrap(), 0, "never enabled");

        enable(&store, &with_token(), &opts(&stub.url)).unwrap();
        let rows = outbox::pending(&store, 100).unwrap();
        let listed = |id: &str| -> Option<Vec<String>> {
            rows.iter()
                .find(|p| p.memory_id == id)
                .map(|p| p.supersedes.clone())
        };
        assert_eq!(listed(&tip), Some(vec![old.clone()]));
        assert_eq!(listed(&last), Some(vec![first.clone()]));
        assert_eq!(rows.len(), 2, "nothing else: {:?}", hub_rows(&store));

        assert_eq!(push_ok(&store).upserted, 2);
        let sent: Vec<Value> = stub.requests().iter().flat_map(items).collect();
        let mut ids: Vec<&str> = sent
            .iter()
            .map(|i| i["origin_id"].as_str().unwrap())
            .collect();
        ids.sort_unstable();
        let mut expected = vec![tip.as_str(), last.as_str()];
        expected.sort_unstable();
        assert_eq!(ids, expected);
        assert!(sent
            .iter()
            .all(|i| i["layer"] == "STM" && i["supersedes"] == json!([])));
        // Enabling again finds the same and sends nothing new.
        enable(&store, &with_token(), &opts(&stub.url)).unwrap();
        let report = push_ok(&store);
        assert_eq!((report.upserted, report.remaining), (0, 0));
    }

    #[test]
    fn enable_records_that_the_hub_was_ever_enabled_and_disable_keeps_it() {
        let store = SqliteStore::in_memory().unwrap();
        assert_eq!(get(&store, state::KEY_EVER_ENABLED), None);
        // A refused URL records nothing.
        assert!(enable(&store, &with_token(), &opts("ftp://hub.example")).is_err());
        assert_eq!(get(&store, state::KEY_EVER_ENABLED), None);
        enable(&store, &with_token(), &opts("https://hub.example")).unwrap();
        assert_eq!(get(&store, state::KEY_EVER_ENABLED).as_deref(), Some("1"));
        disable(&store).unwrap();
        assert_eq!(get(&store, state::KEY_EVER_ENABLED).as_deref(), Some("1"));
    }

    #[test]
    fn after_enable_then_disable_the_code_side_notes_still_record() {
        let store = SqliteStore::in_memory().unwrap();
        enable(&store, &with_token(), &opts("https://hub.example")).unwrap();
        store.conn().execute("DELETE FROM hub_outbox", []).unwrap();
        disable(&store).unwrap();
        let old = ltm(&store, "old");
        let new = ltm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();
        let rows = outbox::pending(&store, 10).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].memory_id, new);
        assert_eq!(rows[0].supersedes, [old]);
    }

    // ── disable ─────────────────────────────────────────────────────────

    #[test]
    fn disable_switches_off_and_keeps_everything_else() {
        let store = SqliteStore::in_memory().unwrap();
        ltm(&store, "long term");
        enable(&store, &with_token(), &opts("https://hub.example")).unwrap();
        disable(&store).unwrap();
        assert!(!state::is_enabled(store.conn()));
        assert_eq!(
            get(&store, state::KEY_HUB_URL).as_deref(),
            Some("https://hub.example")
        );
        assert_eq!(
            outbox::pending_count(&store).unwrap(),
            1,
            "the outbox is kept"
        );
        // Off: a new memory is not marked.
        ltm(&store, "written while off");
        assert_eq!(outbox::pending_count(&store).unwrap(), 1);
        assert!(DISABLED_TEXT.contains("goes stale until the next `rein hub enable`"));
        // On a database that was never enabled it is harmless too.
        let fresh = SqliteStore::in_memory().unwrap();
        disable(&fresh).unwrap();
        assert!(!state::is_enabled(fresh.conn()));
    }

    // ── status ──────────────────────────────────────────────────────────

    /// `rein hub enable` reconciles, so it records the time: the pushes
    /// of the next day do not reconcile again. Every enable does, a
    /// repeated one and a reset included, and the time is part of the
    /// transaction: a refused enable records none.
    #[test]
    fn enable_records_when_it_reconciled() {
        let store = SqliteStore::in_memory().unwrap();
        let refused = enable(&store, &ReinConfig::default(), &opts("ftp://hub.example"));
        assert!(refused.is_err());
        assert_eq!(get(&store, state::KEY_LAST_RECONCILE_AT), None);
        assert_eq!(
            status(&store, &ReinConfig::default())
                .unwrap()
                .last_reconcile_at,
            None
        );

        let runs = outbox::RECONCILES.with(std::cell::Cell::get);
        let started = chrono::Utc::now() - chrono::Duration::seconds(1);
        enable(&store, &ReinConfig::default(), &opts("https://hub.example")).unwrap();
        assert_eq!(outbox::RECONCILES.with(std::cell::Cell::get), runs + 1);
        let at = get(&store, state::KEY_LAST_RECONCILE_AT).expect("recorded");
        let parsed = chrono::DateTime::parse_from_rfc3339(&at).unwrap();
        assert!(parsed >= started && parsed <= chrono::Utc::now());
        assert!(!state::reconcile_due(Some(&at), chrono::Utc::now()));
        let shown = status(&store, &ReinConfig::default()).unwrap();
        assert_eq!(shown.last_reconcile_at.as_deref(), Some(at.as_str()));
        assert!(shown.render().contains(&format!("reconciled:    {at}\n")));

        for again in [opts("https://hub.example"), reset("https://hub.example")] {
            state::set(store.conn(), state::KEY_LAST_RECONCILE_AT, "long ago").unwrap();
            enable(&store, &ReinConfig::default(), &again).unwrap();
            let at = get(&store, state::KEY_LAST_RECONCILE_AT).unwrap();
            assert!(chrono::DateTime::parse_from_rfc3339(&at).is_ok(), "{at}");
        }
        assert_eq!(outbox::RECONCILES.with(std::cell::Cell::get), runs + 3);
    }

    /// What `rein hub status` prints out of `hub_state` (times and the
    /// last result) cannot move the cursor or start a line: a control
    /// character is printed as an escape, as in the device list.
    #[test]
    fn status_escapes_what_the_settings_hold() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        state::set(conn, state::KEY_LAST_PUSH_AT, "then\u{1b}[2J").unwrap();
        state::set(conn, state::KEY_LAST_PUSH_RESULT, "ok\u{1b}[1m").unwrap();
        state::set(conn, state::KEY_LAST_RECONCILE_AT, "once\u{7}").unwrap();
        state::set(
            conn,
            state::KEY_SLOW_ITEM_AT,
            "2026\u{1b}[31m\nslow item:     a forged line",
        )
        .unwrap();
        let status = status(&store, &ReinConfig::default()).unwrap();
        let shown = status.render();
        assert!(
            !shown.contains('\u{1b}') && !shown.contains('\u{7}'),
            "{shown:?}"
        );
        assert_eq!(
            shown
                .lines()
                .filter(|line| line.starts_with("slow item:"))
                .count(),
            1,
            "{shown:?}"
        );
        for escaped in [
            "then\\u{1b}[2J",
            "ok\\u{1b}[1m",
            "once\\u{7}",
            "2026\\u{1b}[31m\\u{a}slow item:",
        ] {
            assert!(shown.contains(escaped), "{escaped}: {shown:?}");
        }
    }

    #[test]
    fn status_of_a_database_that_never_enabled_hub_sync() {
        let store = SqliteStore::in_memory().unwrap();
        let s = status(&store, &ReinConfig::default()).unwrap();
        assert_eq!(
            s,
            HubStatus {
                enabled: false,
                hub_host: None,
                token_present: false,
                push_after_gc: false,
                pending: 0,
                held: 0,
                tombstones: 0,
                last_push_at: None,
                last_push_result: None,
                last_reconcile_at: None,
                request_limit: None,
                slow_item_at: None,
            }
        );
        assert_eq!(
            s.render(),
            "hub sync:      disabled\n\
             hub:           not set\n\
             token:         missing\n\
             push after gc: off\n\
             pending:       0\n\
             held:          0\n\
             tombstones:    0\n\
             last push:     never\n\
             reconciled:    never\n"
        );
    }

    #[test]
    fn status_counts_and_shows_the_host_only_and_never_the_token() {
        let store = SqliteStore::in_memory().unwrap();
        enable(
            &store,
            &with_token(),
            &opts("https://hub.example:8443/secret-base-path/"),
        )
        .unwrap();
        ltm(&store, "pending one");
        ltm(&store, "pending two");
        let conn = store.conn();
        for (id, hash) in [("h1", "abc"), ("h2", "def"), ("h3", "ghi"), ("t1", "")] {
            conn.execute(
                "INSERT INTO hub_sent (memory_id, content_hash, sent_at) VALUES (?1, ?2, 't')",
                rusqlite::params![id, hash],
            )
            .unwrap();
        }
        state::set(conn, state::KEY_LAST_PUSH_AT, "2026-12-10T08:00:00+00:00").unwrap();
        state::set(conn, state::KEY_LAST_PUSH_RESULT, "unreachable").unwrap();
        state::set(
            conn,
            state::KEY_LAST_RECONCILE_AT,
            "2026-12-09T07:30:00+00:00",
        )
        .unwrap();

        let s = status(&store, &with_token()).unwrap();
        assert!(s.enabled && s.token_present && s.push_after_gc);
        assert_eq!(s.hub_host.as_deref(), Some("hub.example"));
        assert_eq!((s.pending, s.held, s.tombstones), (2, 3, 1));
        let text = s.render();
        assert_eq!(
            text,
            "hub sync:      enabled\n\
             hub:           hub.example\n\
             token:         set\n\
             push after gc: on\n\
             pending:       2\n\
             held:          3\n\
             tombstones:    1\n\
             last push:     unreachable at 2026-12-10T08:00:00+00:00\n\
             reconciled:    2026-12-09T07:30:00+00:00\n"
        );
        let json = serde_json::to_string(&s).unwrap();
        for output in [text.as_str(), json.as_str()] {
            for secret in [TOKEN, "secret-base-path", "8443", "https"] {
                assert!(!output.contains(secret), "{secret:?} in {output}");
            }
        }
        let parsed: Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["hub_host"], "hub.example");
        assert_eq!(parsed["token_present"], true);
        assert_eq!(parsed["last_push_result"], "unreachable");
        assert_eq!(parsed["last_reconcile_at"], "2026-12-09T07:30:00+00:00");
    }

    #[test]
    fn no_listing_shows_the_whole_token() {
        let config = with_token();
        let store = SqliteStore::in_memory().unwrap();
        let outcome = enable(&store, &config, &opts("http://127.0.0.1:9")).unwrap();
        let hub_status = status(&store, &config).unwrap();
        let diagnosis = diagnose(&store, &config).unwrap();
        let providers = crate::ops::handlers::providers::collect(&config, Some(&store));
        let outputs = [
            outcome.render(),
            hub_status.render(),
            serde_json::to_string(&hub_status).unwrap(),
            format!("{diagnosis:?}"),
            crate::ops::handlers::providers::render_human(&providers),
            serde_json::to_string(&providers).unwrap(),
            render_push(&push_now_with(&store, &config, true, None, test_settings()).unwrap()),
        ];
        for output in &outputs {
            assert!(!output.contains(TOKEN), "{output}");
        }
    }

    // ── diagnose ────────────────────────────────────────────────────────

    #[test]
    fn a_disabled_setup_has_no_warnings() {
        let store = SqliteStore::in_memory().unwrap();
        let d = diagnose(&store, &ReinConfig::default()).unwrap();
        assert!(!d.status.enabled);
        assert!(d.warnings.is_empty());
        // Enabled once with everything wrong, then switched off: still none.
        state::set(store.conn(), state::KEY_LAST_PUSH_RESULT, "unauthorized").unwrap();
        state::set(store.conn(), state::KEY_ENABLED, "0").unwrap();
        assert!(diagnose(&store, &ReinConfig::default())
            .unwrap()
            .warnings
            .is_empty());
    }

    #[test]
    fn a_healthy_enabled_setup_has_no_warnings_before_and_after_its_first_push() {
        let dir = tempfile::tempdir().unwrap();
        let store = file_store(&dir);
        enable(&store, &with_token(), &opts("https://hub.example")).unwrap();
        assert!(diagnose(&store, &with_token()).unwrap().warnings.is_empty());
        state::set(store.conn(), state::KEY_LAST_PUSH_RESULT, "ok").unwrap();
        assert!(diagnose(&store, &with_token()).unwrap().warnings.is_empty());
        // Plain http to a loopback host is fine too.
        enable(&store, &with_token(), &moved("http://127.0.0.1:9")).unwrap();
        assert!(diagnose(&store, &with_token()).unwrap().warnings.is_empty());
    }

    #[test]
    fn each_thing_wrong_with_an_enabled_setup_is_a_warning() {
        let dir = tempfile::tempdir().unwrap();
        let store = file_store(&dir);
        let plain = EnableOptions {
            allow_http: true,
            ..opts("http://hub.example/base")
        };
        enable(&store, &ReinConfig::default(), &plain).unwrap();
        state::set(store.conn(), state::KEY_DB_PATH, "/somewhere/else.db").unwrap();
        state::set(store.conn(), state::KEY_LAST_PUSH_RESULT, "unauthorized").unwrap();
        let d = diagnose(&store, &ReinConfig::default()).unwrap();
        assert_eq!(d.warnings.len(), 4, "{:?}", d.warnings);
        assert!(d.warnings[0].contains("REIN_HUB_TOKEN is missing"));
        assert!(d.warnings[1].contains("plain http"));
        assert!(d.warnings[2].contains("not the database"));
        assert!(d.warnings[3].contains("`unauthorized`"));
        for warning in &d.warnings {
            assert!(!warning.contains("hub.example") && !warning.contains("else.db"));
        }

        store
            .conn()
            .execute("DELETE FROM hub_state WHERE key = 'hub_url'", [])
            .unwrap();
        let d = diagnose(&store, &with_token()).unwrap();
        assert!(d.warnings.iter().any(|w| w.contains("no usable hub URL")));
    }

    #[test]
    fn ages_read_in_one_unit() {
        let now = chrono::DateTime::parse_from_rfc3339("2026-12-10T12:00:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        for (at, expected) in [
            ("2026-12-10T11:59:15Z", Some("45s")),
            ("2026-12-10T11:48:00Z", Some("12m")),
            ("2026-12-10T09:00:00Z", Some("3h")),
            ("2026-12-01T12:00:00Z", Some("9d")),
            ("2026-12-10T12:00:30Z", Some("0s")),
            ("yesterday", None),
        ] {
            assert_eq!(age_of(at, now).as_deref(), expected, "{at}");
        }
    }

    // ── push ────────────────────────────────────────────────────────────

    fn report_of(result: &'static str) -> PushReport {
        PushReport {
            upserted: 0,
            withdrawn: 0,
            forgotten: 0,
            unchanged: 0,
            rejected: 0,
            stale: 0,
            unanswered: 0,
            errors: 0,
            deferred: 0,
            remaining: 0,
            result,
        }
    }

    #[test]
    fn the_exit_code_is_zero_only_for_a_push_that_did_what_it_could() {
        for result in ["ok", "busy", "dry_run"] {
            assert!(push_succeeded(&report_of(result)), "{result}");
        }
        for result in [
            "unauthorized",
            "unreachable",
            "protocol",
            "config",
            "lock_error",
            "disabled",
            "wrong_database",
            "partial",
            "not_accepted",
            "error",
        ] {
            assert!(!push_succeeded(&report_of(result)), "{result}");
        }
        let text = render_push(&PushReport {
            rejected: 3,
            ..report_of("not_accepted")
        });
        assert!(text.starts_with("hub push: not_accepted\n"), "{text}");
        assert!(text.contains("accepted none"), "a hint: {text}");
        let text = render_push(&PushReport {
            unanswered: 2,
            errors: 1,
            ..report_of("partial")
        });
        assert!(text.contains("unanswered 2, errors 1"), "{text}");
        assert!(text.lines().count() == 3, "a hint for `partial`: {text}");
    }

    /// Every push here goes through the test transport to a loopback stub:
    /// whatever token the developer's environment holds, nothing can leave
    /// the machine.
    #[test]
    fn push_now_reports_and_the_report_reads_as_text() {
        let stub = accepting_stub();
        let store = SqliteStore::in_memory().unwrap();
        let off = push_now_with(&store, &with_token(), false, None, test_settings()).unwrap();
        assert_eq!(off.result, "disabled");
        assert_eq!(
            render_push(&off),
            "hub push: disabled\n  upserted 0, withdrawn 0, forgotten 0, unchanged 0, rejected 0, \
             stale 0, unanswered 0, errors 0, deferred 0, remaining 0\n  hub sync is off; `rein \
             hub enable --hub <url>` switches it on\n"
        );

        // A dry run sends nothing; the limit is passed on.
        enable(&store, &with_token(), &opts(&stub.url)).unwrap();
        for n in 0..3 {
            ltm(&store, &format!("memory {n}"));
        }
        let dry = push_now_with(&store, &with_token(), true, Some(2), test_settings()).unwrap();
        assert_eq!((dry.result, dry.upserted, dry.remaining), ("dry_run", 2, 3));
        assert_eq!(
            render_push(&dry),
            "hub push: dry_run\n  would send: 2 upserts, 0 withdrawals, 0 forgets; deferred 0; \
             outbox 3\n"
        );
        assert_eq!(outbox::pending_count(&store).unwrap(), 3);
        assert!(stub.requests().is_empty());

        // The hint for a refused or missing token.
        let refused = PushReport {
            remaining: 3,
            ..report_of("unauthorized")
        };
        assert!(render_push(&refused).contains("rein keys set REIN_HUB_TOKEN"));
        // A real run with the limit.
        let sent = push_now_with(&store, &with_token(), false, Some(2), test_settings()).unwrap();
        assert_eq!((sent.result, sent.upserted, sent.remaining), ("ok", 2, 1));
    }

    // ── after gc ────────────────────────────────────────────────────────

    #[test]
    fn a_push_follows_gc_only_on_the_cli_for_a_real_run_when_enabled_and_asked_for() {
        let store = SqliteStore::in_memory().unwrap();
        assert!(!wants_push_after_gc(&store, true, false), "never enabled");
        enable(&store, &with_token(), &opts("https://hub.example")).unwrap();
        assert!(wants_push_after_gc(&store, true, false));
        assert!(!wants_push_after_gc(&store, false, false), "not the cli");
        assert!(!wants_push_after_gc(&store, true, true), "a dry run");
        let quiet = EnableOptions {
            push_after_gc: false,
            ..opts("https://hub.example")
        };
        enable(&store, &with_token(), &quiet).unwrap();
        assert!(!wants_push_after_gc(&store, true, false), "switched off");
        enable(&store, &with_token(), &opts("https://hub.example")).unwrap();
        disable(&store).unwrap();
        assert!(!wants_push_after_gc(&store, true, false), "disabled");
    }

    #[test]
    fn the_push_after_gc_sends_at_most_five_hundred_items() {
        let stub = accepting_stub();
        let store = SqliteStore::in_memory().unwrap();
        enable(&store, &with_token(), &opts(&stub.url)).unwrap();
        for n in 0..GC_PUSH_MAX_ITEMS + 1 {
            ltm(&store, &format!("memory number {n}"));
        }
        assert_eq!(
            push_after_gc_with(&store, &with_token(), test_settings()),
            "ok"
        );
        let sent: usize = stub.requests().iter().map(|r| items(r).len()).sum();
        assert_eq!(sent, 500);
        assert_eq!(outbox::pending_count(&store).unwrap(), 1);
    }

    #[test]
    fn a_push_after_gc_that_does_not_complete_warns_with_the_result_word_and_nothing_else() {
        let stub = StubServer::start_with(|_| (401, "hub-supplied-text".to_string()));
        let captured = Captured::default();
        let capture = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::INFO)
                .with_ansi(false)
                .with_writer(captured.clone())
                .finish(),
        );
        // See the note in the push tests: a second dispatcher keeps the
        // statements enabled for this thread.
        let _second = tracing::Dispatch::new(tracing_subscriber::registry());
        let dir = tempfile::tempdir().unwrap();
        let results = tracing::dispatcher::with_default(&capture, || {
            let store = file_store(&dir);
            enable(&store, &with_token(), &opts(&stub.url)).unwrap();
            ltm(&store, "secret-memory-text");
            let refused = push_after_gc_with(&store, &with_token(), test_settings());
            // A hub that answers every item and accepts none.
            let deaf = StubServer::start_with(|req| {
                let results: Vec<serde_json::Value> = req.json()["items"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|item| {
                        serde_json::json!({"origin_id": item["origin_id"], "status": "rejected"})
                    })
                    .collect();
                (
                    200,
                    serde_json::json!({"protocol": 1, "results": results}).to_string(),
                )
            });
            state::set(store.conn(), state::KEY_HUB_URL, &deaf.url).unwrap();
            let not_accepted = push_after_gc_with(&store, &with_token(), test_settings());
            let diagnosis = diagnose(&store, &with_token()).unwrap();
            assert_eq!(
                diagnosis.warnings,
                ["the last push ended with `not_accepted`"]
            );
            // A local failure: the outbox table is gone.
            store.conn().execute_batch("DROP TABLE hub_outbox").unwrap();
            let failed = push_after_gc_with(&store, &with_token(), test_settings());
            assert_eq!(not_accepted, "not_accepted");
            [refused, failed]
        });
        assert_eq!(results, ["unauthorized", "error"]);
        let log = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
        // A push the hub stopped is two WARN lines: the push's own, where
        // it stopped, and the one after gc. A push that failed locally
        // never got that far and is the one after gc alone.
        let warns: Vec<&str> = log.lines().filter(|line| line.contains(" WARN ")).collect();
        assert_eq!(warns.len(), 4, "captured: {log}");
        assert!(
            warns[0].ends_with("hub push stopped result=\"unauthorized\""),
            "{}",
            warns[0]
        );
        assert!(
            warns[1].ends_with("hub push after gc did not complete result=\"unauthorized\""),
            "{}",
            warns[1]
        );
        assert!(
            warns[2].ends_with("hub push after gc did not complete result=\"not_accepted\""),
            "{}",
            warns[2]
        );
        assert!(
            warns[3].ends_with("hub push after gc did not complete result=\"error\""),
            "{}",
            warns[3]
        );
        let dir_name = dir.path().file_name().unwrap().to_str().unwrap();
        for secret in [
            TOKEN,
            stub.url.as_str(),
            "127.0.0.1",
            "http",
            "secret-memory-text",
            "hub-supplied-text",
            "hub_outbox",
            "memories.db",
            dir_name,
        ] {
            assert!(!log.contains(secret), "{secret:?} in a log line: {log}");
        }
    }

    /// `hub_state` values that are not text do not fail `rein hub status`
    /// or the doctor's reading, and `rein hub enable` writes over them. A
    /// recorded hub URL that cannot be read is not taken for "none
    /// recorded": the choice between `--moved` and `--reset` is asked for.
    #[test]
    fn settings_that_are_not_text_do_not_wedge_status_or_enable() {
        let store = SqliteStore::in_memory().unwrap();
        enable(&store, &with_token(), &opts("https://hub.example")).unwrap();
        state::set(store.conn(), state::KEY_LAST_PUSH_AT, "t").unwrap();
        state::set(store.conn(), state::KEY_LAST_PUSH_RESULT, "ok").unwrap();
        store
            .conn()
            .execute(
                "UPDATE hub_state SET value = x'ff00' WHERE key NOT IN ('enabled', 'ever_enabled', 'rev')",
                [],
            )
            .unwrap();
        let shown = status(&store, &with_token()).unwrap();
        assert_eq!(
            (
                shown.hub_host,
                shown.push_after_gc,
                shown.last_push_at,
                shown.last_push_result,
                shown.last_reconcile_at
            ),
            (None, false, None, None, None)
        );
        let diagnosis = diagnose(&store, &with_token()).unwrap();
        assert!(
            diagnosis
                .warnings
                .iter()
                .any(|w| w.contains("no usable hub URL")),
            "{:?}",
            diagnosis.warnings
        );

        let refused = enable(&store, &with_token(), &opts("https://hub.example"));
        assert!(
            matches!(&refused, Err(ReinError::Config(text)) if text == CHOOSE_MOVED_OR_RESET),
            "{refused:?}"
        );
        enable(&store, &with_token(), &moved("https://hub.example")).unwrap();
        let shown = status(&store, &with_token()).unwrap();
        assert_eq!(shown.hub_host.as_deref(), Some("hub.example"));
        assert!(shown.push_after_gc);
        assert!(shown.last_reconcile_at.is_some());
    }

    /// `rein hub enable` removes the marker an open left when it recreated
    /// a hub table, and the diagnosis warns for as long as it is there,
    /// whatever the switch says.
    #[test]
    fn the_recreated_marker_warns_until_enable_clears_it() {
        let warned = |store: &SqliteStore| {
            diagnose(store, &with_token())
                .unwrap()
                .warnings
                .iter()
                .any(|w| w == HUB_TABLES_RECREATED)
        };
        // Never enabled, then enabled, then disabled.
        let store = SqliteStore::in_memory().unwrap();
        assert!(!warned(&store));
        state::set(
            store.conn(),
            state::KEY_HEALED_AT,
            "2026-12-10T00:00:00+00:00",
        )
        .unwrap();
        assert!(warned(&store), "never enabled");
        enable(&store, &with_token(), &opts("https://hub.example")).unwrap();
        assert_eq!(get(&store, state::KEY_HEALED_AT), None, "enable clears it");
        assert!(!warned(&store));
        state::set(
            store.conn(),
            state::KEY_HEALED_AT,
            "2026-12-10T00:00:00+00:00",
        )
        .unwrap();
        assert!(warned(&store), "enabled");
        disable(&store).unwrap();
        assert!(warned(&store), "disabled");
        // A refused enable changes nothing, the marker included.
        assert!(enable(&store, &with_token(), &opts("https://other.example")).is_err());
        assert!(warned(&store));
        enable(&store, &with_token(), &reset("https://other.example")).unwrap();
        assert!(!warned(&store));
        // A marker that is not text is one all the same.
        store
            .conn()
            .execute(
                "INSERT INTO hub_state (key, value) VALUES ('healed_at', x'ff00')",
                [],
            )
            .unwrap();
        assert!(warned(&store), "not text");
    }

    /// A database opened after one of its hub tables went missing: the
    /// open recreates the table and leaves the marker, the diagnosis says
    /// so, and `rein hub enable` ends it.
    #[test]
    fn a_table_recreated_by_an_open_is_reported_until_the_next_enable() {
        for table in ["hub_state", "hub_outbox", "hub_sent"] {
            let dir = tempfile::tempdir().unwrap();
            {
                let store = file_store(&dir);
                enable(&store, &with_token(), &opts("https://hub.example")).unwrap();
                store
                    .conn()
                    .execute_batch(&format!("DROP TABLE {table}"))
                    .unwrap();
            }
            let store = file_store(&dir);
            let diagnosis = diagnose(&store, &with_token()).unwrap();
            assert!(
                diagnosis.warnings.iter().any(|w| w == HUB_TABLES_RECREATED),
                "{table}: {:?}",
                diagnosis.warnings
            );
            assert_eq!(diagnosis.status.enabled, table != "hub_state", "{table}");
            enable(&store, &with_token(), &opts("https://hub.example")).unwrap();
            let diagnosis = diagnose(&store, &with_token()).unwrap();
            assert!(diagnosis.warnings.is_empty(), "{table}: {diagnosis:?}");
        }
    }

    /// Rows in `hub_sent` or `hub_outbox` while no setting says the hub
    /// was ever used: the settings were lost. Either setting ends it.
    #[test]
    fn hub_rows_without_a_setting_that_says_the_hub_was_used_are_a_warning() {
        let warned = |store: &SqliteStore| {
            diagnose(store, &with_token())
                .unwrap()
                .warnings
                .iter()
                .any(|w| w == HUB_ROWS_WITHOUT_SETTINGS)
        };
        for rows in [
            "INSERT INTO hub_sent (memory_id, content_hash, sent_at) VALUES ('m', 'h', 't')",
            "INSERT INTO hub_outbox (memory_id, seq, enqueued_at) VALUES ('m', 1, 't')",
        ] {
            let store = SqliteStore::in_memory().unwrap();
            assert!(!warned(&store), "empty tables");
            store.conn().execute_batch(rows).unwrap();
            assert!(warned(&store), "{rows}");
            state::set(store.conn(), state::KEY_EVER_ENABLED, "1").unwrap();
            assert!(!warned(&store), "ever enabled: {rows}");
            store
                .conn()
                .execute("DELETE FROM hub_state WHERE key = 'ever_enabled'", [])
                .unwrap();
            state::set(store.conn(), state::KEY_ENABLED, "1").unwrap();
            assert!(!warned(&store), "switched on: {rows}");
            state::set(store.conn(), state::KEY_ENABLED, "0").unwrap();
            assert!(warned(&store), "switched off and never enabled: {rows}");
        }
        // The message names nothing of the database.
        assert!(!HUB_ROWS_WITHOUT_SETTINGS.contains("memories.db"));
    }

    /// A local failure of `enable`, `disable` or `status` is shown like a
    /// push's: a fixed sentence and a kind, never the error's own text.
    /// What `enable` refuses with by its own decision is shown as it is.
    #[test]
    fn a_local_failure_of_another_hub_command_is_reported_without_the_error_text() {
        let path = "/Users/somebody/.rein/memories.db";
        for command in ["enable", "disable", "status"] {
            let cases = [
                (
                    ReinError::Database(rusqlite::Error::SqliteFailure(
                        rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_CANTOPEN),
                        Some(format!("unable to open database file: {path}")),
                    )),
                    "database (CannotOpen)",
                ),
                (
                    ReinError::Io(std::io::Error::other(format!("cannot write {path}"))),
                    "io",
                ),
                (
                    ReinError::Config(format!("bad setting in {path}")),
                    "config",
                ),
            ];
            for (error, kind) in cases {
                assert_eq!(
                    render_failure(command, &error),
                    format!(
                        "hub {command} failed with a local {kind} error. `rein doctor` checks \
                         the hub tables"
                    )
                );
            }
        }
        for refusal in ENABLE_REFUSALS {
            let error = ReinError::Config(refusal.to_string());
            assert_eq!(
                render_failure("enable", &error),
                format!("config error: {refusal}")
            );
            // Only for `enable`, and only as the whole text.
            assert!(render_failure("status", &error).starts_with("hub status failed"));
            let longer = ReinError::Config(format!("{refusal} {path}"));
            assert!(render_failure("enable", &longer).starts_with("hub enable failed"));
        }
        // What the refusals of a real `enable` are.
        let store = SqliteStore::in_memory().unwrap();
        let config = with_token();
        let both = EnableOptions {
            moved: true,
            ..reset("https://hub.example")
        };
        for refused in [
            enable(&store, &config, &both),
            enable(&store, &config, &opts("ftp://hub.example")),
        ] {
            let error = refused.unwrap_err();
            assert_eq!(render_failure("enable", &error), error.to_string());
        }
        enable(&store, &config, &opts("https://hub.example")).unwrap();
        let error = enable(&store, &config, &opts("https://other.example")).unwrap_err();
        assert_eq!(
            render_failure("enable", &error),
            format!("config error: {CHOOSE_MOVED_OR_RESET}")
        );
        // And a database failure inside it.
        store.conn().execute_batch("DROP TABLE hub_outbox").unwrap();
        let error = enable(&store, &config, &opts("https://hub.example")).unwrap_err();
        assert!(error.to_string().contains("hub_outbox"), "{error}");
        assert_eq!(
            render_failure("enable", &error),
            "hub enable failed with a local database (Unknown) error. `rein doctor` checks the \
             hub tables"
        );
    }

    /// A local failure is shown as a fixed sentence and a kind. Its own
    /// text, which can quote the database path, is not.
    #[test]
    fn a_local_push_failure_is_reported_without_the_error_text() {
        let path = "/Users/somebody/.rein/memories.db";
        let cases = [
            (
                ReinError::Database(rusqlite::Error::SqliteFailure(
                    rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_CANTOPEN),
                    Some(format!("unable to open database file: {path}")),
                )),
                "database (CannotOpen)",
            ),
            (
                ReinError::Database(rusqlite::Error::InvalidPath(path.into())),
                "database",
            ),
            (
                ReinError::Io(std::io::Error::other(format!("cannot write {path}"))),
                "io",
            ),
            (
                ReinError::Config(format!("bad setting in {path}")),
                "config",
            ),
            (
                ReinError::Config(format!("bad setting in {path}"))
                    .with_kind(crate::types::OpsErrorKind::Conflict),
                "config",
            ),
        ];
        for (error, kind) in cases {
            assert!(
                error.to_string().contains(path),
                "the raw text has the path"
            );
            assert_eq!(
                render_push_failure(&error),
                format!(
                    "hub push failed with a local {kind} error before it could finish; what it \
                     had settled stays settled, and the rest is still pending. `rein doctor` \
                     checks the hub tables"
                )
            );
        }
    }
}
