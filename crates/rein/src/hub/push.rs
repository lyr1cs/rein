//! The push loop: walks the outbox once, sends what each entry resolves to
//! and records what the hub answered. When it settled at least one row and
//! was not stopped, it then takes a second look at the rows the walk left
//! deferred, and at those only: a row that listed them may be gone by then
//! ([`Pusher::walk`]). Last, every id the hub named in `not_removed` in
//! this push is sent an item of its own, without the defer rule
//! ([`Pusher::withdraw_unremoved`]).
//!
//! No database transaction is open while a request is in flight: an entry
//! is resolved (reads, plus one short transaction for its `rev`), the
//! request is sent, and each answered item is then settled in a transaction
//! of its own. The entries of a page that need no item are settled
//! together, in one transaction for the page ([`Pusher::settle_waiting`]).
//! An entry that changes while its request is in flight keeps its outbox
//! row, because settling deletes by the `seq` that was read.
//!
//! Before the walk, a push whose last reconciliation is more than a day
//! back runs the one `rein hub enable` runs ([`reconcile_if_due`]).
//!
//! What was forgotten, deleted or edited after an item was resolved must
//! not go out with it. So no resolved item waits behind a request it is not
//! part of ([`Pusher::look`]), and immediately before a request leaves,
//! every item in it is checked against the database once more
//! ([`Pusher::last_look`]); a withdraw is also checked there against the
//! rows that list ids now, because the walk works that out only once.
//! What remains is a request already on the wire.

use crate::config::ReinConfig;
use crate::hub::client::{self, HubClient, PushError, Transport};
use crate::hub::outbox::{self, Drawn, Mark, Pending, Resolution};
use crate::hub::protocol::{PushItem, PushResponse, PushStatus, HUB_PROTOCOL_VERSION};
use crate::hub::state;
use crate::store::SqliteStore;
use crate::types::error::{ReinError, ReinResult};

/// The secret holding the device's bearer token for the hub.
pub const HUB_TOKEN_SECRET: &str = "REIN_HUB_TOKEN";

/// A request body stays under this size; one larger item is sent alone.
/// After a request got no answer in time a push holds its requests to
/// less ([`RequestLimit`]).
pub const MAX_REQUEST_BYTES: usize = 512 * 1024;

/// A request holds at most this many items. The hub applies each item in a
/// transaction of its own, so the time a request takes grows with its
/// items and not with its bytes: a request of this many is answered well
/// inside the time a device waits for it. The hub refuses a request with
/// more than `hub::server::ingest::MAX_REQUEST_ITEMS`, which is far above
/// this and above what fits into [`MAX_REQUEST_BYTES`].
pub const MAX_REQUEST_ITEMS: usize = 500;

/// Suffix of the single-flight lock file next to the database.
pub(crate) const PUSH_LOCK_SUFFIX: &str = ".hub_push.lock";

const PAGE_SIZE: usize = 200;

/// How much one request may hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RequestLimit {
    pub bytes: usize,
    pub items: usize,
}

impl RequestLimit {
    /// What a request holds while none has timed out.
    pub(crate) const FULL: Self = Self {
        bytes: MAX_REQUEST_BYTES,
        items: MAX_REQUEST_ITEMS,
    };

    /// The limit recorded on this device: [`Self::FULL`] without a
    /// record, and for one that cannot be read. What is read is brought
    /// into the range a request can have.
    pub(crate) fn read(conn: &rusqlite::Connection) -> Self {
        let stored = state::get(conn, state::KEY_REQUEST_LIMIT).ok().flatten();
        let parsed = stored.as_deref().and_then(|stored| {
            let (bytes, items) = stored.split_once(':')?;
            Some((bytes.parse::<usize>().ok()?, items.parse::<usize>().ok()?))
        });
        match parsed {
            Some((bytes, items)) => Self {
                bytes: bytes.clamp(1, MAX_REQUEST_BYTES),
                items: items.clamp(1, MAX_REQUEST_ITEMS),
            },
            None => Self::FULL,
        }
    }

    /// Records this limit; the full size is no record.
    fn store(self, conn: &rusqlite::Connection) -> ReinResult<()> {
        if self == Self::FULL {
            state::remove(conn, state::KEY_REQUEST_LIMIT)
        } else {
            state::set(
                conn,
                state::KEY_REQUEST_LIMIT,
                &format!("{}:{}", self.bytes, self.items),
            )
        }
    }

    /// The limit after a request of `bytes` and `items` (two or more) got
    /// no answer in time under this one: half of the items that request
    /// held, and half of the bytes its items took (what every request
    /// carries around its items is not halved), so the next is smaller
    /// whatever the limit was, down to one item.
    fn after_timeout(self, bytes: usize, items: usize) -> Self {
        let around = envelope_start().len() + ENVELOPE_END.len();
        Self {
            bytes: (around + bytes.saturating_sub(around) / 2).clamp(1, self.bytes),
            items: (items / 2).clamp(1, self.items),
        }
    }

    /// The limit after a push that ran to its end: twice as much, up to
    /// the full size.
    fn grown(self) -> Self {
        Self {
            bytes: self.bytes.saturating_mul(2).min(MAX_REQUEST_BYTES),
            items: self.items.saturating_mul(2).min(MAX_REQUEST_ITEMS),
        }
    }
}

/// The entry that last got no answer in time in a request of its own
/// ([`Pusher::timed_out`]), and when it is tried again. Kept in
/// `hub_state` ([`state::KEY_SLOW_ITEM`]) as
/// `<skip>:<left>:<seq>:<memory id>`.
///
/// Sending it with every push would end every push at its timeout. So
/// it is left out of the next push, then tried again alone; each further
/// try that gets no answer leaves it out of twice as many pushes as the
/// one before. Nothing else spaces the tries: no clock, and no number
/// that was chosen. An entry that was marked again since (its memory
/// changed, so the item may be another size) has another `seq` and is not
/// left out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SlowItem {
    /// How many pushes leave the entry out after its last try.
    pub skip: u64,
    /// How many of them are still to come. At zero the next push sends
    /// it, in a request of its own.
    pub left: u64,
    /// The entry's `seq` as that try left it, at the tail.
    seq: i64,
    memory_id: String,
}

impl SlowItem {
    /// The recorded entry; `None` without a record and for one that
    /// cannot be read, which leaves nothing out.
    pub(crate) fn read(conn: &rusqlite::Connection) -> Option<Self> {
        let stored = state::get(conn, state::KEY_SLOW_ITEM).ok().flatten()?;
        let mut parts = stored.splitn(4, ':');
        Some(Self {
            skip: parts.next()?.parse().ok()?,
            left: parts.next()?.parse().ok()?,
            seq: parts.next()?.parse().ok()?,
            memory_id: parts.next().filter(|id| !id.is_empty())?.to_string(),
        })
    }

    fn store(&self, conn: &rusqlite::Connection) -> ReinResult<()> {
        state::set(
            conn,
            state::KEY_SLOW_ITEM,
            &format!(
                "{}:{}:{}:{}",
                self.skip, self.left, self.seq, self.memory_id
            ),
        )
    }

    /// Whether `pending` is the entry as the try left it.
    fn is(&self, pending: &Pending) -> bool {
        self.memory_id == pending.memory_id && self.seq == pending.seq
    }

    /// Takes the record and the time of the try away.
    fn forget(conn: &rusqlite::Connection) -> ReinResult<()> {
        state::remove(conn, state::KEY_SLOW_ITEM_AT)?;
        state::remove(conn, state::KEY_SLOW_ITEM)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PushOptions {
    /// Resolve and count, send nothing, change nothing.
    pub dry_run: bool,
    /// Stop after this many items have been sent. Entries that resolve to
    /// nothing or are deferred do not count.
    pub max_items: Option<usize>,
}

/// What one push did.
///
/// `upserted`, `withdrawn` and `forgotten` count the items of each kind the
/// hub accepted (`stored` or `removed`); `unchanged` counts the upserts it
/// answered with `unchanged`; `rejected` the items it refused; `stale` the
/// items it answered with `stale`, which stay pending and are sent again
/// with a higher `rev`.
/// `deferred` is how many entries were left waiting for a successor's
/// upsert, `remaining` how many rows the outbox holds afterwards. In a dry
/// run the first three count what would be sent and `unchanged` and
/// `rejected` stay 0. A dry run and a push report the same `deferred` only
/// while no row that lists a deferred id settles in that push: a push
/// resolves the deferred rows again after it settled something and counts
/// those still waiting; a dry run settles nothing and counts them all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushReport {
    pub upserted: usize,
    pub withdrawn: usize,
    pub forgotten: usize,
    pub unchanged: usize,
    pub rejected: usize,
    pub stale: usize,
    /// Items that were sent and got no usable answer: left out of the
    /// results, answered with a status their op cannot have, with
    /// contradicting statuses or for another `rev`. They stay pending, at
    /// the tail.
    pub unanswered: usize,
    /// Entries skipped because of a local error while they were resolved,
    /// and outbox rows that could not be read. They stay pending, at the
    /// tail (a row without a usable `memory_id` is deleted).
    pub errors: usize,
    pub deferred: usize,
    pub remaining: usize,
    /// `ok`, `not_accepted` (ran to its end and sent at least one item, and
    /// the hub accepted none), `partial` (ran to its end, but `errors`
    /// entries were skipped), `unauthorized`, `forbidden`, `unreachable`
    /// (also a request that got no answer in time), `protocol`, `config`, `busy`,
    /// `lock_error`, `disabled`, `wrong_database` or `dry_run`. A push that
    /// fails with a local error returns no report; `hub_state` then records
    /// `error`.
    pub result: &'static str,
}

impl PushReport {
    fn new(result: &'static str) -> Self {
        Self {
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
}

/// Where the hub token is taken from. Everything in the hub code that
/// needs the token, or needs to know whether there is one, asks this, so a
/// test can pin the answer: `ReinConfig::secret` reads the process
/// environment first, and a `REIN_HUB_TOKEN` exported in a developer's
/// shell must neither reach a stub nor make a "token missing" test pass or
/// fail.
#[derive(Debug, Clone, Default)]
pub(crate) enum TokenSource {
    /// `ReinConfig::secret`: the process environment, then the secrets
    /// file. What every command uses.
    #[default]
    Config,
    /// Exactly this, whatever the environment and the config hold; `None`
    /// is a missing token. Only tests pin the token.
    #[cfg(test)]
    Fixed(Option<String>),
}

impl TokenSource {
    pub(crate) fn token(&self, config: &ReinConfig) -> Option<String> {
        match self {
            Self::Config => config.secret(HUB_TOKEN_SECRET),
            #[cfg(test)]
            Self::Fixed(token) => token.clone(),
        }
    }
}

/// What a test may vary: how the client connects, how many outbox rows one
/// page reads, and where the token comes from.
#[derive(Debug, Clone)]
pub(crate) struct Settings {
    pub transport: Transport,
    pub page_size: usize,
    pub token: TokenSource,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            transport: Transport::default(),
            page_size: PAGE_SIZE,
            token: TokenSource::Config,
        }
    }
}

/// Pushes pending outbox entries to the hub.
///
/// Checks, in this order, each ending the push with the named result and
/// without a request: the switch (`disabled`); that this database is the one
/// hub sync was enabled for (`wrong_database`; an in-memory database is
/// exempt); the hub URL (`config`) and the token (`unauthorized`); the
/// single-flight lock (`busy` when another push holds it, `lock_error` when
/// it cannot be taken; an in-memory database takes none). A dry run passes
/// the same checks.
///
/// A push that got as far as the URL check records its result and the time
/// in `hub_state`, except for `busy`, `lock_error` and a dry run. An `Err`
/// is a local database failure; what was settled before it stays settled,
/// and `error` is recorded as the last result before it is returned (when
/// this is the database hub sync is enabled for, and not for a dry run).
///
/// A local error while one entry is resolved does not end the push: the
/// entry moves to the tail, `errors` counts it and the result is `partial`
/// unless something else stopped the push. The same holds for an outbox
/// row that cannot be read ([`Pusher::set_aside`]; one without a usable
/// `memory_id` is deleted).
///
/// Sync on purpose. Inside a tokio runtime it must be a multi-thread one
/// (`block_in_place`).
///
/// `settings` is [`Settings::default`] for every command; tests vary it.
pub(crate) fn run_push_with(
    store: &SqliteStore,
    config: &ReinConfig,
    opts: PushOptions,
    settings: Settings,
) -> ReinResult<PushReport> {
    // Looked up once, here: nothing below reads the environment.
    let token = settings.token.token(config).unwrap_or_default();
    let outcome = push_checked(store, &token, opts, &settings);
    if outcome.is_err()
        && !opts.dry_run
        && state::is_enabled(store.conn())
        && state::is_enabled_database(store).unwrap_or(false)
    {
        // Best effort: the failure that is being returned may well be one
        // that keeps this from being written too.
        let _ = record(store, "error");
    }
    outcome
}

fn push_checked(
    store: &SqliteStore,
    token: &str,
    opts: PushOptions,
    settings: &Settings,
) -> ReinResult<PushReport> {
    let conn = store.conn();
    if !state::is_enabled(conn) {
        return Ok(PushReport::new("disabled"));
    }
    let remaining = outbox::pending_count(store)?;
    let ended = |result: &'static str| PushReport {
        remaining,
        ..PushReport::new(result)
    };

    let in_memory = state::is_in_memory(store);
    if !state::is_enabled_database(store)? {
        return Ok(ended("wrong_database"));
    }

    // The URL before the token: `HubClient` checks them in that order.
    let hub_url = state::get(conn, state::KEY_HUB_URL)?.unwrap_or_default();
    let allow_http = state::get(conn, state::KEY_ALLOW_HTTP)?.as_deref() == Some("1");
    let client = if hub_url.trim().is_empty() {
        Err(PushError::Config)
    } else if let Err(refused) = client::endpoint(&hub_url, allow_http) {
        Err(refused)
    } else {
        HubClient::with_transport(&hub_url, token, allow_http, settings.transport)
    };
    let client = match client {
        Ok(client) => client,
        Err(error) => {
            let report = ended(result_of(error));
            if !opts.dry_run {
                record(store, report.result)?;
            }
            return Ok(report);
        }
    };

    let _lock = if in_memory {
        None
    } else {
        let path = crate::ops::adaptive::database_lock_path(store.db_path(), PUSH_LOCK_SUFFIX);
        match crate::ops::adaptive::SingleFlightLock::try_acquire(
            &path,
            std::time::SystemTime::now(),
        ) {
            Ok(Some(lock)) => Some(lock),
            Ok(None) => return Ok(ended("busy")),
            Err(error) => {
                tracing::warn!(kind = ?error.kind(), "hub push lock could not be taken");
                return Ok(ended("lock_error"));
            }
        }
    };

    let max_items = opts.max_items.unwrap_or(usize::MAX);
    let page_size = settings.page_size.max(1);
    if opts.dry_run {
        return dry_run(store, max_items, page_size);
    }

    let bridge = Bridge::new()?;
    let mut pusher = Pusher::new(store, &client, &bridge, max_items);
    // First: a `seq` that is not a number breaks the `seq` of every mark
    // made after it, the reconciliation's included.
    pusher.set_aside_unpaged()?;

    // Under the lock, like `rein hub enable`, and before the walk reads how
    // far the outbox goes: what this marks is walked by this push.
    reconcile_if_due(store, chrono::Utc::now());

    pusher.run(page_size)?;
    // Every request of this push was answered in time, or the one that
    // was not held a single item, which says nothing about how much a
    // request can hold. Not after any other stop: a request that got no
    // answer, a hub that could not take the push or answered only a part
    // of a request.
    if (pusher.stopped.is_none() || pusher.stopped_at_a_slow_item)
        && pusher.sent_any
        && pusher.limit != RequestLimit::FULL
    {
        pusher.limit.grown().store(conn)?;
    }
    if pusher.slow_left_out {
        // One of the pushes that leave the slow entry out has passed it.
        if let Some(mut slow) = pusher.slow.take() {
            slow.left = slow.left.saturating_sub(1);
            slow.store(conn)?;
        }
    } else if pusher.stopped.is_none() && pusher.queued < pusher.max_items {
        // It went through the whole queue and left nothing out: whatever
        // entry once got no answer alone is not waiting any more.
        SlowItem::forget(conn)?;
    }
    let mut report = pusher.report;
    report.result = outcome(pusher.stopped, pusher.sent_any, &report);
    report.remaining = outbox::pending_count(store)?;
    record(store, report.result)?;
    tracing::info!(
        result = report.result,
        upserted = report.upserted,
        withdrawn = report.withdrawn,
        forgotten = report.forgotten,
        unchanged = report.unchanged,
        rejected = report.rejected,
        stale = report.stale,
        unanswered = report.unanswered,
        errors = report.errors,
        deferred = report.deferred,
        remaining = report.remaining,
        "hub push finished"
    );
    Ok(report)
}

/// The safety net under the outbox: when the last reconciliation is more
/// than a day back ([`state::reconcile_due`]; never run counts as due, and
/// so does a stored time that is not text or not a time),
/// runs the reconciliation `rein hub enable` runs ([`outbox::reconcile`]),
/// which stores `now` as its time in the same transaction. What `rein hub
/// enable` would find (a change made while the switch was off, a
/// short-term successor of a superseded long-term memory whose note was
/// lost) is then found by this push without the user running it again;
/// what an enable would not find stays unfound
/// ([`outbox::mark_for_reconciliation`]).
///
/// Called with the push lock held, which the marking relies on. It moves
/// no row that is already pending: what it adds goes to the tail, behind
/// everything that was waiting.
///
/// It sends nothing itself and does not count against `max_items`: the walk
/// that follows settles an added row that needs nothing without a request,
/// as far as it gets. A push that reaches its item limit or is stopped
/// leaves the rows behind it pending for a later push.
/// A dry run does not get here.
///
/// Never fails the push. When the reconciliation fails, its transaction is
/// rolled back (no rows, no time), one WARN line says so, and the push goes
/// on with what was pending; the next push tries again. The error is not
/// logged: its text can quote what is stored.
fn reconcile_if_due(store: &SqliteStore, now: chrono::DateTime<chrono::Utc>) {
    let reconciled = (|| -> ReinResult<()> {
        let last = state::get(store.conn(), state::KEY_LAST_RECONCILE_AT)?;
        if state::reconcile_due(last.as_deref(), now) {
            outbox::reconcile(store, &now.to_rfc3339())?;
        }
        Ok(())
    })();
    if reconciled.is_err() {
        tracing::warn!("hub outbox reconciliation failed; the push goes on without it");
    }
}

/// The result word of a push that got as far as walking the outbox: what
/// stopped it, if anything did; otherwise `not_accepted` when it sent at
/// least one item and the hub accepted none (no `stored`, `unchanged` or
/// `removed` was settled); otherwise `partial` when entries were skipped
/// locally; otherwise `ok`. A push that sent nothing is never
/// `not_accepted`.
fn outcome(stopped: Option<&'static str>, sent_any: bool, report: &PushReport) -> &'static str {
    let accepted = report.upserted + report.withdrawn + report.forgotten + report.unchanged;
    match stopped {
        Some(result) => result,
        None if sent_any && accepted == 0 => "not_accepted",
        None if report.errors > 0 => "partial",
        None => "ok",
    }
}

fn result_of(error: PushError) -> &'static str {
    match error {
        PushError::Config => "config",
        PushError::Unauthorized => "unauthorized",
        PushError::Forbidden => "forbidden",
        PushError::Unreachable | PushError::Timeout => "unreachable",
        PushError::Protocol => "protocol",
        // Handled where it occurs; a refusal that reaches here is the
        // hub's, not the network's.
        PushError::Status(_) => "protocol",
    }
}

fn record(store: &SqliteStore, result: &str) -> ReinResult<()> {
    let conn = store.conn();
    state::set(
        conn,
        state::KEY_LAST_PUSH_AT,
        &chrono::Utc::now().to_rfc3339(),
    )?;
    state::set(conn, state::KEY_LAST_PUSH_RESULT, result)
}

/// Walks the outbox the way a push does and counts what it would send.
/// Reads only: no `rev` is drawn and no row is settled, not even one that
/// resolves to nothing. An entry that cannot be resolved is counted in
/// `errors`, and so is a row that cannot be read (one a push would move to
/// the tail or delete, [`Pusher::set_aside`]).
fn dry_run(store: &SqliteStore, max_items: usize, page_size: usize) -> ReinResult<PushReport> {
    let mut report = PushReport::new("dry_run");
    // Rows no page reaches: a push would set them aside first.
    report.errors += outbox::unpaged(store)?.len();
    let bound = outbox::max_seq(store)?;
    // One walk, one record of which ids live rows list.
    let listed = outbox::Listed::new();
    let mut after: Option<outbox::Cursor> = None;
    let mut counted = 0usize;
    'walk: loop {
        let page = outbox::pending_after(store, after.as_ref(), bound, page_size)?;
        let last_page = page.len() < page_size;
        for row in page {
            if counted >= max_items {
                break 'walk;
            }
            after = Some(row.cursor());
            let Some(p) = row.entry() else {
                // A row that cannot be read: a push would set it aside.
                report.errors += 1;
                continue;
            };
            match outbox::resolve_listed(store, &p, false, &listed) {
                Ok(Resolution::Upsert { .. }) => report.upserted += 1,
                Ok(Resolution::Withdraw { .. }) => report.withdrawn += 1,
                Ok(Resolution::Forget { .. }) => report.forgotten += 1,
                Ok(Resolution::Defer) => report.deferred += 1,
                Ok(Resolution::Nothing) => {}
                Err(_) => report.errors += 1,
            }
            counted = report.upserted + report.withdrawn + report.forgotten;
        }
        if last_page {
            break;
        }
    }
    report.remaining = outbox::pending_count(store)?;
    Ok(report)
}

/// How the sync push loop waits for the async client: on the caller's
/// runtime when there is one, otherwise on a runtime of its own that lives
/// as long as the push (the client keeps connections between requests).
enum Bridge {
    Current(tokio::runtime::Handle),
    Own(tokio::runtime::Runtime),
}

impl Bridge {
    fn new() -> ReinResult<Self> {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            return Ok(Self::Current(handle));
        }
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map(Self::Own)
            .map_err(|e| ReinError::Config(format!("failed to build tokio runtime: {e}")))
    }

    fn block_on<F: std::future::Future>(&self, future: F) -> F::Output {
        match self {
            Self::Current(handle) => tokio::task::block_in_place(|| handle.block_on(future)),
            Self::Own(runtime) => runtime.block_on(future),
        }
    }
}

/// One entry waiting in the current request.
struct Queued {
    pending: Pending,
    resolution: Resolution,
    /// The item, serialized.
    item: Vec<u8>,
    /// What drawing the item's `rev` changed in `hub_sent`; put back if the
    /// item is not sent (a real hash only while the counter was not
    /// repaired in this push: [`outbox::restore_marks`]).
    marks: Vec<Mark>,
    /// Resolved without the defer rule, for an id the hub named in
    /// `not_removed` in this push ([`Pusher::withdraw_unremoved`]). The
    /// last look does not hold its withdraw back either.
    undeferred: bool,
}

impl Queued {
    /// The ids whose `hub_sent` row the item's request can change at the
    /// hub: its own, and for an upsert those it replaces.
    fn touches(&self) -> impl Iterator<Item = &str> {
        let replaced: &[String] = match &self.resolution {
            Resolution::Upsert { replaced, .. } => replaced,
            _ => &[],
        };
        std::iter::once(self.pending.memory_id.as_str()).chain(replaced.iter().map(String::as_str))
    }

    /// Whether the item may only be sent while its memory is live.
    fn needs_live(&self) -> bool {
        matches!(self.resolution, Resolution::Upsert { .. })
    }

    /// The `rev` the item went out with.
    fn rev(&self) -> Option<u64> {
        match &self.resolution {
            Resolution::Upsert { item, .. } => match &**item {
                PushItem::Upsert { rev, .. }
                | PushItem::Withdraw { rev, .. }
                | PushItem::Forget { rev, .. } => Some(*rev),
            },
            Resolution::Withdraw { rev } | Resolution::Forget { rev } => Some(*rev),
            Resolution::Nothing | Resolution::Defer => None,
        }
    }
}

/// Whether `status` is one the hub can give for what was sent: an upsert is
/// `stored` or `unchanged`, a withdraw or a forget is `removed`, and any of
/// them can be `stale` (not applied: the hub has a `rev` at or above the
/// item's) or `rejected`.
fn can_answer(resolution: &Resolution, status: PushStatus) -> bool {
    match (resolution, status) {
        (Resolution::Nothing | Resolution::Defer, _) => false,
        (_, PushStatus::Stale | PushStatus::Rejected) => true,
        (Resolution::Upsert { .. }, PushStatus::Stored | PushStatus::Unchanged) => true,
        (Resolution::Withdraw { .. } | Resolution::Forget { .. }, PushStatus::Removed) => true,
        _ => false,
    }
}

/// Statuses that say the URL is not a hub's push endpoint at all: a
/// redirect (never followed), no such resource, or no POST there.
fn names_no_endpoint(status: u16) -> bool {
    matches!(status, 300..=399 | 404 | 405)
}

fn envelope_start() -> String {
    format!("{{\"protocol\":{HUB_PROTOCOL_VERSION},\"items\":[")
}

const ENVELOPE_END: &str = "]}";

/// The body of a `PushRequest` holding these items: the same bytes
/// `serde_json` gives for the struct.
fn request_body(items: &[&Queued]) -> Vec<u8> {
    let mut body = envelope_start().into_bytes();
    for (n, queued) in items.iter().enumerate() {
        if n > 0 {
            body.push(b',');
        }
        body.extend_from_slice(&queued.item);
    }
    body.extend_from_slice(ENVELOPE_END.as_bytes());
    body
}

struct Pusher<'a> {
    store: &'a SqliteStore,
    client: &'a HubClient,
    bridge: &'a Bridge,
    report: PushReport,
    max_items: usize,
    /// Items handed to a request so far; what `max_items` limits.
    queued: usize,
    /// Whether any entry was settled, sent or not.
    settled_any: bool,
    /// Whether any request left for the hub.
    sent_any: bool,
    /// Set when the push must stop: the result to report.
    stopped: Option<&'static str>,
    /// How much one request of this push holds: read once, when the push
    /// starts ([`RequestLimit::read`]).
    limit: RequestLimit,
    batch: Vec<Queued>,
    /// Size of the request body the batch makes.
    batch_bytes: usize,
    /// Which ids live rows list, for the walk that is running: worked out
    /// when an entry first needs it and replaced before the second look.
    listed: outbox::Listed,
    /// Set once a draw of this push repaired the `rev` counter. From then
    /// on no real hash is put back for an item that is not sent
    /// ([`outbox::restore_marks`]).
    repaired: std::cell::Cell<bool>,
    /// Entries that need no item and are not settled yet: those of the
    /// page being walked ([`Pusher::settle_waiting`]).
    nothing: Vec<Pending>,
    /// The ids this push's own settles re-marked because the hub named
    /// them in `not_removed` ([`outbox::settle_with`]), in the order they
    /// were heard of, each once.
    unremoved: Vec<String>,
    /// The entry that last got no answer in time alone, as recorded when
    /// the push started or by this push ([`SlowItem`]).
    slow: Option<SlowItem>,
    /// Whether the walk passed that entry and left it out.
    slow_left_out: bool,
    /// Whether what stopped the push was a request of one item that got
    /// no answer in time.
    stopped_at_a_slow_item: bool,
}

impl<'a> Pusher<'a> {
    fn new(
        store: &'a SqliteStore,
        client: &'a HubClient,
        bridge: &'a Bridge,
        max_items: usize,
    ) -> Self {
        Self {
            store,
            client,
            bridge,
            report: PushReport::new("ok"),
            max_items,
            queued: 0,
            settled_any: false,
            sent_any: false,
            stopped: None,
            limit: RequestLimit::read(store.conn()),
            batch: Vec::new(),
            batch_bytes: 0,
            listed: outbox::Listed::new(),
            repaired: std::cell::Cell::new(false),
            nothing: Vec::new(),
            unremoved: Vec::new(),
            slow: SlowItem::read(store.conn()),
            slow_left_out: false,
            stopped_at_a_slow_item: false,
        }
    }

    fn run(&mut self, page_size: usize) -> ReinResult<()> {
        let walked = self.walk(page_size);
        if walked.is_err() {
            // Best effort: the failure that is being returned may well keep
            // this from being written too. A mark that stays only makes a
            // later push say more than it must.
            let unsent = std::mem::take(&mut self.batch);
            let _ = self.abandon(&unsent);
        }
        walked
    }

    fn walk(&mut self, page_size: usize) -> ReinResult<()> {
        // Rows above this were marked, or moved to the tail, after the
        // push began; they wait for the next one. (All but the rows of ids
        // the hub names in `not_removed`: `withdraw_unremoved`, below.)
        let bound = outbox::max_seq(self.store)?;
        let mut deferred: Vec<Pending> = Vec::new();
        let mut after: Option<outbox::Cursor> = None;
        'walk: loop {
            // The page is read into memory: no statement stays open while
            // a request is in flight.
            let page = outbox::pending_after(self.store, after.as_ref(), bound, page_size)?;
            let last_page = page.len() < page_size;
            for row in page {
                if self.stopped.is_some() || self.queued >= self.max_items {
                    break 'walk;
                }
                after = Some(row.cursor());
                let p = match row {
                    outbox::PendingRow::Entry(p) => p,
                    outbox::PendingRow::Damaged(damaged) => {
                        self.set_aside(&damaged)?;
                        continue;
                    }
                };
                // The entry that last got no answer alone: left out while
                // pushes are still to pass it, and in a request of its own
                // when its turn has come, so that no other item shares its
                // fate.
                let slow_turn = match &self.slow {
                    Some(slow) if slow.is(&p) && slow.left > 0 => {
                        self.slow_left_out = true;
                        continue;
                    }
                    Some(slow) => slow.is(&p),
                    None => false,
                };
                if slow_turn {
                    self.flush()?;
                    if self.stopped.is_some() {
                        break 'walk;
                    }
                }
                if let Some(waiting) = self.look(p, false)? {
                    deferred.push(waiting);
                }
                if slow_turn {
                    self.flush()?;
                    if self.stopped.is_none() {
                        // Answered in time, or no longer to be sent.
                        SlowItem::forget(self.store.conn())?;
                        self.slow = None;
                    }
                }
            }
            // Before the next page is read: what is settled is not on it.
            self.settle_waiting()?;
            if last_page {
                break;
            }
        }
        // A walk that broke off in the middle of a page.
        self.settle_waiting()?;
        self.flush()?;

        // A second look at the deferred rows, once: a row that listed them
        // may have been settled in this push (a survivor's upsert that was
        // accepted, or a lister that needed no upsert), and then they are
        // resolved like any other entry. Nothing this push does frees them
        // otherwise: a survivor that was rejected, unanswered or not sent
        // keeps its row, and they keep waiting for it.
        //
        // Without a settled row this push has changed nothing for them, and
        // the look is skipped. Another connection can have: it can
        // deprecate, delete or supersede a lister while this push runs,
        // after which the id no longer has to wait. That is not looked for
        // here; the id stays deferred in this push and the next one
        // resolves it. The same holds for a change made after the second
        // look worked out which ids are listed. The opposite change, an
        // id that comes to be listed after a walk worked that out, is
        // caught for a withdraw by the last look.
        if self.stopped.is_some() || !self.settled_any {
            self.report.deferred = deferred.len();
            return Ok(());
        }
        // Rows were settled since the walk worked out which ids are listed.
        self.listed = outbox::Listed::new();
        for earlier in deferred {
            if self.stopped.is_some() {
                self.report.deferred += 1;
                continue;
            }
            let p = match outbox::pending_entry(self.store, &earlier.memory_id)? {
                Some(p) if p.seq == earlier.seq => p,
                // Settled by someone else, or marked again: not this push's.
                _ => continue,
            };
            // At the item limit a row is only looked at, without a `rev`:
            // it is settled when it needs no send and left otherwise.
            let may_send = self.queued < self.max_items;
            if !may_send {
                match outbox::resolve_listed(self.store, &p, false, &self.listed) {
                    Ok(Resolution::Defer) => self.report.deferred += 1,
                    Ok(Resolution::Nothing) => self.settle_unsent(p),
                    Ok(_) => {}
                    Err(_) => self.skip(&p)?,
                }
                continue;
            }
            if self.look(p, false)?.is_some() {
                self.report.deferred += 1;
            }
        }
        self.settle_waiting()?;
        self.flush()?;
        self.withdraw_unremoved()
    }

    /// An item of its own for every id the hub named in `not_removed` in
    /// this push, sent before the push ends and resolved from the id's
    /// outbox row as it is now, without the defer rule
    /// ([`outbox::resolve_undeferred`], which says why this one kind of id
    /// does not wait). Normally a `withdraw`; a `forget` when the id was
    /// forgotten meanwhile, an upsert when its memory is live again.
    ///
    /// Without it such an id could wait for ever. The settle that heard
    /// `not_removed` gave its row a fresh `seq`, so neither the walk (the
    /// row is past its bound) nor the second look (the `seq` it read is
    /// gone) sends anything for it; and when a later push reconciles
    /// first, the survivor lists the id again, the id is deferred again,
    /// and the survivor's upsert gets the same answer. The id's own item
    /// is what the hub answers `stale` with the `rev` it has, which raises
    /// the counter ([`Pusher::apply`]); the entry then moves to the tail
    /// like any stale one.
    ///
    /// Each id once per push, also when a request of this pass brings
    /// more of them. Nothing is sent once the push has stopped or reached
    /// its item limit: the id stays pending and "may hold", and the next
    /// push resolves it like any entry.
    fn withdraw_unremoved(&mut self) -> ReinResult<()> {
        let mut done: std::collections::HashSet<String> = std::collections::HashSet::new();
        loop {
            let waiting: Vec<String> = self
                .unremoved
                .iter()
                .filter(|id| !done.contains(*id))
                .cloned()
                .collect();
            if waiting.is_empty() {
                return Ok(());
            }
            for id in waiting {
                if self.stopped.is_none() && self.queued < self.max_items {
                    // Its row as it is now: the settle gave it a new `seq`.
                    if let Some(p) = outbox::pending_entry(self.store, &id)? {
                        self.look(p, true)?;
                    }
                }
                done.insert(id);
            }
            self.settle_waiting()?;
            self.flush()?;
        }
    }

    /// An entry that could not be resolved: one damaged row must not end
    /// the push, nor stay at the head of the queue. If moving it fails too,
    /// the database is at fault and that error ends the push. The error is
    /// not logged: its text can quote what is stored.
    ///
    /// What fails a resolution is a read of the memory row, of `hub_sent`
    /// or of the provenance rows that fails (a column of the wrong type,
    /// for example), or a write (the draw of a `rev`, the repair of a
    /// list). An unreadable `supersedes` does not: it is read as empty.
    /// The entry's list was read all the same, so the ids it names keep
    /// waiting for the entry while its memory is live.
    fn skip(&mut self, pending: &Pending) -> ReinResult<()> {
        outbox::reseq(self.store, pending)?;
        self.report.errors += 1;
        tracing::warn!("hub push skipped an entry it could not resolve");
        Ok(())
    }

    /// An outbox row that cannot be read (a `memory_id`, `seq` or
    /// `forgotten` of the wrong type, or a `seq` above
    /// `outbox::SEQ_CEILING`): one such row must not end the push, nor keep
    /// the rows on its page from being read. It is moved to the tail with
    /// values that can be read, or deleted when it has no usable
    /// `memory_id` ([`outbox::set_aside`]), and counted in `errors`, once:
    /// the walk that follows reads it as any other row. If that write
    /// fails, the database is at fault and the error ends the push. The
    /// WARN line names nothing.
    fn set_aside(&mut self, damaged: &outbox::Damaged) -> ReinResult<()> {
        outbox::set_aside(self.store, damaged)?;
        self.report.errors += 1;
        if damaged.nameless {
            tracing::warn!("hub push deleted an outbox entry without a usable memory id");
        } else {
            tracing::warn!("hub push moved an outbox entry it could not read to the tail");
        }
        Ok(())
    }

    /// Sets aside the rows no page of the walk reaches
    /// ([`outbox::unpaged`]). Before anything else in a push: while one of
    /// them is there, no mark gets a fresh `seq`.
    fn set_aside_unpaged(&mut self) -> ReinResult<()> {
        for damaged in outbox::unpaged(self.store)? {
            self.set_aside(&damaged)?;
        }
        Ok(())
    }

    /// An entry that needs no send is done; it is settled with the others
    /// of its page ([`Pusher::settle_waiting`]).
    fn settle_unsent(&mut self, pending: Pending) {
        self.nothing.push(pending);
    }

    /// Settles the entries that needed no send and are still waiting for
    /// it, in one transaction ([`outbox::settle_nothing`]): after a
    /// reconciliation the outbox holds a row for every long-term memory,
    /// nearly all of which need nothing. Called at the end of every page,
    /// before the next one is read, and wherever the walk goes on to
    /// something that asks whether anything was settled. Which entries are
    /// examined, in which order, and what each resolves to are as if each
    /// had been settled at once: no resolution reads another entry's
    /// outbox row except through the walk's record of listed ids, and an
    /// entry that needs nothing lists no id the hub holds.
    ///
    /// When the page's transaction fails, its rows are settled one by one
    /// and those that still fail are moved to the tail and counted in
    /// `errors` ([`outbox::settle_nothing`]): one row that cannot be
    /// settled does not end the push. A database that is locked by another
    /// connection does, as before: that error is returned.
    fn settle_waiting(&mut self) -> ReinResult<()> {
        if self.nothing.is_empty() {
            return Ok(());
        }
        let rows = std::mem::take(&mut self.nothing);
        let failed = outbox::settle_nothing(self.store, &rows)?;
        if failed.len() < rows.len() {
            self.settled_any = true;
        }
        // Normally none. A row that cannot be settled goes to the tail
        // like one that cannot be resolved; if that fails too, the
        // database is at fault and the error ends the push.
        for pending in failed {
            outbox::reseq(self.store, pending)?;
            self.report.errors += 1;
            tracing::warn!("hub push skipped an entry it could not settle");
        }
        Ok(())
    }

    /// Hands an entry that needs no send to the page's settle; queues any
    /// other. Returns the entry when it is deferred. With `undeferred` the
    /// entry is resolved without the defer rule
    /// ([`Pusher::withdraw_unremoved`]) and is never deferred.
    ///
    /// No resolved item waits behind a request it is not part of: when the
    /// item would not fit into the request that is being filled, what its
    /// draw wrote is taken back and the item is discarded, that request is
    /// sent, and the entry is resolved again from what the database holds
    /// then. An item larger than the limit thus ends up alone. ("Taken
    /// back" has one exception, here and in [`Pusher::last_look`] and
    /// [`Pusher::abandon`]: once the `rev` counter was repaired in this
    /// push a real hash is not put back, see [`outbox::restore_marks`].)
    fn look(&mut self, pending: Pending, undeferred: bool) -> ReinResult<Option<Pending>> {
        loop {
            let drawn = if undeferred {
                outbox::resolve_undeferred(self.store, &pending)
            } else {
                outbox::resolve_to_send(self.store, &pending, &self.listed)
            };
            let Drawn {
                resolution,
                marks,
                repaired,
            } = match drawn {
                Ok(drawn) => drawn,
                Err(_) => {
                    self.skip(&pending)?;
                    return Ok(None);
                }
            };
            if repaired {
                self.repaired.set(true);
            }
            let item = match &resolution {
                Resolution::Defer => return Ok(Some(pending)),
                Resolution::Nothing => {
                    self.settle_unsent(pending);
                    return Ok(None);
                }
                Resolution::Upsert { item, .. } => serde_json::to_vec(&**item)?,
                Resolution::Withdraw { rev } => serde_json::to_vec(&PushItem::Withdraw {
                    origin_id: pending.memory_id.clone(),
                    rev: *rev,
                })?,
                Resolution::Forget { rev } => serde_json::to_vec(&PushItem::Forget {
                    origin_id: pending.memory_id.clone(),
                    rev: *rev,
                })?,
            };
            // The request being filled ends here: this item would take it
            // past its bytes, or it holds as many items as a request may.
            if !self.batch.is_empty()
                && (self.batch_bytes + 1 + item.len() > self.limit.bytes
                    || self.batch.len() >= self.limit.items)
            {
                let conn = self.store.conn();
                let repaired = self.repaired.get();
                outbox::in_transaction(conn, || {
                    outbox::restore_marks(conn, &marks, &std::collections::HashSet::new(), repaired)
                })?;
                drop(item);
                self.flush()?;
                // Marked again, or settled by someone else, while that
                // request was in flight: a later walk's.
                let unchanged = outbox::pending_entry(self.store, &pending.memory_id)?
                    .is_some_and(|now| now.seq == pending.seq);
                if self.stopped.is_some() || !unchanged {
                    return Ok(None);
                }
                // The request being filled is empty now: this ends.
                continue;
            }
            self.batch_bytes = if self.batch.is_empty() {
                envelope_start().len() + ENVELOPE_END.len() + item.len()
            } else {
                self.batch_bytes + 1 + item.len()
            };
            self.batch.push(Queued {
                pending,
                resolution,
                item,
                marks,
                undeferred,
            });
            self.queued += 1;
            return Ok(None);
        }
    }

    fn send(&mut self, items: &[&Queued]) -> Result<PushResponse, PushError> {
        self.sent_any = true;
        self.bridge
            .block_on(self.client.push_body(request_body(items)))
    }

    /// The last look before a request leaves, in one short transaction
    /// whose commit is synced ([`state::with_full_sync`]).
    ///
    /// Every queued item is checked against the database
    /// ([`outbox::still_current`]). One that may no longer be sent is
    /// dropped from the request, with what its draw wrote to `hub_sent`
    /// taken back ([`outbox::restore_marks`]; not a real hash once the
    /// counter was repaired in this push); its outbox row has a newer
    /// `seq` (or its memory is no longer live) and is left for a later
    /// walk.
    ///
    /// The sync is what makes the marks of the items that do go durable
    /// before the hub can act on them: without it a power failure could
    /// lose a committed `?` after the hub applied the request, and a later
    /// forget of that memory would send nothing. One sync per request. The
    /// transaction draws a `rev` it does not use, so that it always writes.
    ///
    /// A withdraw is checked once more against the rows that list ids
    /// ([`outbox::listed_by_live_rows`], worked out here once per request
    /// that carries a withdraw: one read of the outbox). The walk's record
    /// is as old as the walk, and an id a live row has come to list since
    /// (superseded by another connection, which after `rein hub disable`
    /// does not even move its `seq`) must wait for that row's upsert. Such
    /// a withdraw is dropped like any other item that may no longer be
    /// sent. A `forget` is never held back by this, and neither is the
    /// withdraw of an id whose own entry is flagged forgotten (its row
    /// still exists, so it resolved to a withdraw and not a `forget`), nor
    /// the withdraw of an id the hub named in `not_removed` in this push
    /// ([`Pusher::withdraw_unremoved`]): neither was deferred when it was
    /// resolved, and the request that carries only such withdraws does not
    /// work the set out.
    ///
    /// With `sent_before` the items already went out once in this push (in
    /// a request the hub refused as a whole): one that is dropped now keeps
    /// its mark, because the hub may hold it.
    ///
    /// Returns, for each item, whether it is to be sent.
    fn last_look(&self, batch: &[Queued], sent_before: bool) -> ReinResult<Vec<bool>> {
        let conn = self.store.conn();
        state::with_full_sync(conn, || {
            // If the transaction is rolled back the repair is undone with
            // it and the flag stays set: that only keeps a `?` too many.
            if state::next_rev_noting_repair(conn)?.1 {
                self.repaired.set(true);
            }
            let mut current = Vec::with_capacity(batch.len());
            for queued in batch {
                current.push(outbox::still_current(
                    conn,
                    &queued.pending,
                    queued.needs_live(),
                )?);
            }
            // A withdraw was resolved from the walk's record of which ids
            // live rows list. That record is as old as the walk: here it
            // is worked out again, once for the request and only when the
            // request carries a withdraw.
            let is_withdraw =
                |queued: &Queued| matches!(queued.resolution, Resolution::Withdraw { .. });
            // A withdraw whose entry is flagged forgotten, and one for an id
            // the hub said it did not remove, were resolved without the
            // deferral and are not held back here either.
            let can_wait = |queued: &Queued| {
                is_withdraw(queued) && !queued.pending.forgotten && !queued.undeferred
            };
            if batch
                .iter()
                .zip(&current)
                .any(|(queued, current)| *current && can_wait(queued))
            {
                let listed = outbox::listed_by_live_rows(conn)?;
                for (queued, current) in batch.iter().zip(current.iter_mut()) {
                    if can_wait(queued) && listed.contains(&queued.pending.memory_id) {
                        *current = false;
                    }
                }
            }
            let keep: std::collections::HashSet<&str> = batch
                .iter()
                .zip(&current)
                .filter(|(_, current)| **current)
                .flat_map(|(queued, _)| queued.touches())
                .collect();
            for (queued, current) in batch.iter().zip(&current) {
                if !current && !sent_before {
                    outbox::restore_marks(conn, &queued.marks, &keep, self.repaired.get())?;
                }
            }
            Ok(current)
        })
    }

    /// Items that were resolved and will not be sent by this push: what
    /// their draws wrote to `hub_sent` is taken back in one transaction, so
    /// that no id is left saying the hub may hold what never left. Their
    /// outbox rows stay as they are. Once the counter was repaired in this
    /// push an id that had a real hash is left saying so after all, and is
    /// marked dirty ([`outbox::restore_marks`]).
    fn abandon(&self, unsent: &[Queued]) -> ReinResult<()> {
        if unsent.is_empty() {
            return Ok(());
        }
        let conn = self.store.conn();
        let keep = std::collections::HashSet::new();
        outbox::in_transaction(conn, || {
            for queued in unsent {
                outbox::restore_marks(conn, &queued.marks, &keep, self.repaired.get())?;
            }
            Ok(())
        })
    }

    /// Sends what is waiting and records the answers. Once the push has
    /// stopped nothing is sent, and what was waiting is abandoned
    /// ([`Pusher::abandon`]).
    fn flush(&mut self) -> ReinResult<()> {
        let batch = std::mem::take(&mut self.batch);
        self.batch_bytes = 0;
        if batch.is_empty() {
            return Ok(());
        }
        if self.stopped.is_some() {
            return self.abandon(&batch);
        }
        let current = match self.last_look(&batch, false) {
            Ok(current) => current,
            Err(error) => {
                // Nothing left: see `run` for why this is best effort.
                let _ = self.abandon(&batch);
                return Err(error);
            }
        };
        // What the last look dropped stays pending, and so does whatever
        // waits for it.
        let batch: Vec<Queued> = batch
            .into_iter()
            .zip(current)
            .filter(|(_, current)| *current)
            .map(|(queued, _)| queued)
            .collect();
        if batch.is_empty() {
            return Ok(());
        }
        let all: Vec<&Queued> = batch.iter().collect();
        match self.send(&all) {
            Ok(answer) => self.apply(&all, &answer)?,
            Err(PushError::Status(status)) if names_no_endpoint(status) => {
                self.stop_not_an_endpoint(status);
            }
            Err(PushError::Status(status)) if all.len() > 1 => {
                tracing::warn!(
                    status,
                    items = all.len(),
                    "hub refused a push request; sending its items one by one"
                );
                let mut first = true;
                for queued in &all {
                    // Its text went out with the refused request; it does
                    // not go out again once it may no longer be sent.
                    // `hub_sent` keeps saying the hub may hold it.
                    if !self.last_look(std::slice::from_ref(*queued), true)?[0] {
                        continue;
                    }
                    let one = std::slice::from_ref(queued);
                    let was_first = std::mem::replace(&mut first, false);
                    match self.send(one) {
                        Ok(answer) => {
                            self.apply(one, &answer)?;
                            if self.stopped.is_some() {
                                break;
                            }
                        }
                        Err(PushError::Status(again)) if names_no_endpoint(again) => {
                            self.stop_not_an_endpoint(again);
                            break;
                        }
                        // The first item alone is refused exactly like the
                        // whole request: the refusal is not about the
                        // items. Stop here instead of going through all of
                        // them. That one item goes to the tail, so that if
                        // it is the cause after all, the next push gets
                        // past it and finds it out item by item.
                        Err(PushError::Status(again)) if was_first && again == status => {
                            self.unanswered(queued)?;
                            self.stop_not_an_endpoint(again);
                            break;
                        }
                        Err(PushError::Status(_)) => self.reject(queued)?,
                        Err(PushError::Timeout) => {
                            self.timed_out(one)?;
                            break;
                        }
                        Err(error) => {
                            self.stop(error);
                            break;
                        }
                    }
                }
            }
            Err(PushError::Status(_)) => self.reject(all[0])?,
            Err(PushError::Timeout) => self.timed_out(&all)?,
            Err(error) => self.stop(error),
        }
        Ok(())
    }

    /// A request that got no answer within the time one request is given
    /// ([`PushError::Timeout`]): the push stops, and what it leaves makes
    /// the next push able to get further.
    ///
    /// A request of several items: the next push holds its requests to
    /// half of what this one held, in bytes and in items
    /// ([`RequestLimit::after_timeout`]), recorded in `hub_state`. Its
    /// items stay where they are in the queue.
    ///
    /// A request of one item cannot be made smaller. The item goes to the
    /// tail like any that went out and got no usable answer
    /// ([`Pusher::unanswered`]), so the rest of the queue is not behind
    /// it; the time is recorded for `rein hub status`
    /// ([`state::KEY_SLOW_ITEM_AT`]), and the entry with how many pushes
    /// leave it out before it is tried again ([`SlowItem`]): one after a
    /// first try, twice as many as before after each further one. The
    /// size of the requests is not what kept this one from an answer, so
    /// the push counts as one that ran to its end for it
    /// (`stopped_at_a_slow_item`).
    fn timed_out(&mut self, sent: &[&Queued]) -> ReinResult<()> {
        let conn = self.store.conn();
        if let [alone] = sent {
            self.unanswered(alone)?;
            let id = &alone.pending.memory_id;
            let skip = match &self.slow {
                Some(slow) if slow.memory_id == *id => slow.skip.saturating_mul(2),
                _ => 1,
            };
            // Its row as the move to the tail left it.
            if let Some(now) = outbox::pending_entry(self.store, id)? {
                let slow = SlowItem {
                    skip,
                    left: skip,
                    seq: now.seq,
                    memory_id: id.clone(),
                };
                slow.store(conn)?;
                self.slow = Some(slow);
                // The note is this entry's now. If the walk left another
                // one out before, that one's note is gone with its count,
                // and this one's is not to be counted down for it.
                self.slow_left_out = false;
            }
            state::set(
                conn,
                state::KEY_SLOW_ITEM_AT,
                &chrono::Utc::now().to_rfc3339(),
            )?;
            self.stopped_at_a_slow_item = true;
        } else {
            self.limit
                .after_timeout(request_body(sent).len(), sent.len())
                .store(conn)?;
        }
        self.stop(PushError::Timeout);
        Ok(())
    }

    /// The URL does not behave like a hub's push endpoint.
    fn stop_not_an_endpoint(&mut self, status: u16) {
        tracing::warn!(status, result = "protocol", "hub push stopped");
        self.stopped = Some("protocol");
    }

    fn stop(&mut self, error: PushError) {
        let result = result_of(error);
        tracing::warn!(result, "hub push stopped");
        self.stopped = Some(result);
    }

    fn reject(&mut self, queued: &Queued) -> ReinResult<()> {
        outbox::reseq(self.store, &queued.pending)?;
        self.report.rejected += 1;
        Ok(())
    }

    /// An item that went out and got no usable answer: it stays pending
    /// (and `hub_sent` keeps saying the hub may hold it), at the tail, so
    /// it cannot keep the head of the queue.
    fn unanswered(&mut self, queued: &Queued) -> ReinResult<()> {
        outbox::reseq(self.store, &queued.pending)?;
        self.report.unanswered += 1;
        Ok(())
    }

    /// Records the hub's answer for each item of one request, and stops
    /// the push when the answer holds fewer results than the request held
    /// items: the hub stopped at an item that found its database held by
    /// someone else, or an item failed inside it. Either way a further
    /// request now would meet the same hub, so what was answered is
    /// recorded and the push ends as `unreachable`, like one the hub
    /// could not take at all; the rest goes with the next push.
    ///
    /// An item the
    /// answer does not name is unanswered ([`Pusher::unanswered`]); so is
    /// one it names twice with different statuses, and one answered with a
    /// status its op cannot have. Ids that were not in the request are
    /// ignored, and so is an answer that echoes a `rev` other than the one
    /// sent for its id in this request: it answers some other item and
    /// takes no part in the "named twice" rule.
    ///
    /// `stale` is the exception to the echo rule and is not success. Its
    /// `rev` is the one the hub already has for the id, not an echo: the
    /// counter is raised to it, the item is not settled, and its entry
    /// moves to the tail, so the next push sends it with a higher `rev`.
    ///
    /// The `not_removed` of every answer that counts for an id is passed on
    /// when the id's upsert is settled ([`outbox::settle_with`]): the
    /// listed ids the hub kept are remembered and get an item of their own
    /// before the push ends ([`Pusher::withdraw_unremoved`]).
    fn apply(&mut self, sent: &[&Queued], answer: &PushResponse) -> ReinResult<()> {
        let sent_revs: std::collections::HashMap<&str, Option<u64>> = sent
            .iter()
            .map(|queued| (queued.pending.memory_id.as_str(), queued.rev()))
            .collect();
        let mut statuses: std::collections::HashMap<&str, Option<PushStatus>> =
            std::collections::HashMap::new();
        let mut hub_rev: Option<u64> = None;
        // What the answers that count for an id say the hub did not
        // remove. Hub-supplied text: compared with ids, never logged.
        let mut not_removed: std::collections::HashMap<&str, Vec<String>> =
            std::collections::HashMap::new();
        for result in &answer.results {
            let Some(sent_rev) = sent_revs.get(result.origin_id.as_str()) else {
                continue;
            };
            if result.status == PushStatus::Stale {
                hub_rev = hub_rev.max(result.rev);
            } else if result.rev.is_some() && result.rev != *sent_rev {
                continue;
            }
            if !result.not_removed.is_empty() {
                not_removed
                    .entry(result.origin_id.as_str())
                    .or_default()
                    .extend(result.not_removed.iter().cloned());
            }
            statuses
                .entry(result.origin_id.as_str())
                .and_modify(|seen| {
                    if *seen != Some(result.status) {
                        *seen = None;
                    }
                })
                .or_insert(Some(result.status));
        }
        if let Some(rev) = hub_rev {
            state::raise_rev(self.store.conn(), rev)?;
        }
        for queued in sent {
            let status = statuses
                .get(queued.pending.memory_id.as_str())
                .copied()
                .flatten()
                .filter(|status| can_answer(&queued.resolution, *status));
            let Some(status) = status else {
                self.unanswered(queued)?;
                continue;
            };
            if status == PushStatus::Rejected {
                self.reject(queued)?;
                continue;
            }
            if status == PushStatus::Stale {
                outbox::reseq(self.store, &queued.pending)?;
                self.report.stale += 1;
                continue;
            }
            let kept = not_removed
                .get(queued.pending.memory_id.as_str())
                .map_or(&[][..], Vec::as_slice);
            let unremoved = outbox::settle_with(
                self.store,
                &queued.pending,
                &queued.resolution,
                Some(status),
                kept,
            )?;
            for id in unremoved {
                if !self.unremoved.contains(&id) {
                    self.unremoved.push(id);
                }
            }
            self.settled_any = true;
            match (&queued.resolution, status) {
                (Resolution::Upsert { .. }, PushStatus::Unchanged) => self.report.unchanged += 1,
                (Resolution::Upsert { .. }, _) => self.report.upserted += 1,
                (Resolution::Withdraw { .. }, _) => self.report.withdrawn += 1,
                (Resolution::Forget { .. }, _) => self.report.forgotten += 1,
                (Resolution::Nothing | Resolution::Defer, _) => {}
            }
        }
        if answer.results.len() < sent.len() {
            self.stop(PushError::Unreachable);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub::tests::memory;
    use crate::ops::adaptive::{database_lock_path, SingleFlightLock};
    use crate::stub_http::{StubRequest, StubServer};
    use crate::types::traits::MemoryStore;
    use crate::types::MemoryLayer;
    use rusqlite::OptionalExtension;
    use serde_json::{json, Value};
    use std::sync::{Arc, Mutex};

    const TOKEN: &str = "test-hub-token-3f2a";

    fn config() -> ReinConfig {
        let mut config = ReinConfig::default();
        config
            .secrets
            .insert(HUB_TOKEN_SECRET.to_string(), TOKEN.to_string());
        config
    }

    /// The token is pinned: whatever `REIN_HUB_TOKEN` the environment of
    /// the test run holds, the stubs see this one.
    fn settings() -> Settings {
        Settings {
            transport: Transport::for_test(),
            page_size: PAGE_SIZE,
            token: TokenSource::Fixed(Some(TOKEN.to_string())),
        }
    }

    fn settings_without_a_token() -> Settings {
        Settings {
            token: TokenSource::Fixed(None),
            ..settings()
        }
    }

    /// An in-memory store with the switch on and `url` as its hub.
    fn hub_store(url: &str) -> SqliteStore {
        let store = SqliteStore::in_memory().unwrap();
        state::set(store.conn(), state::KEY_ENABLED, "1").unwrap();
        state::set(store.conn(), state::KEY_EVER_ENABLED, "1").unwrap();
        state::set(store.conn(), state::KEY_HUB_URL, url).unwrap();
        reconciled_now(&store);
        store
    }

    /// What `rein hub enable` leaves behind: the outbox was reconciled just
    /// now, so the pushes of a test do not begin with a reconciliation
    /// unless the test asks for one ([`reconcile_is_due`]).
    fn reconciled_now(store: &SqliteStore) {
        state::set(
            store.conn(),
            state::KEY_LAST_RECONCILE_AT,
            &chrono::Utc::now().to_rfc3339(),
        )
        .unwrap();
    }

    /// A store on a file in `dir`, enabled for exactly that file.
    fn file_store(dir: &tempfile::TempDir, url: &str) -> SqliteStore {
        let path = dir.path().join("memories.db");
        let store = SqliteStore::new(&path, "test-model", 3072).unwrap();
        let canonical = std::fs::canonicalize(&path).unwrap();
        state::set(store.conn(), state::KEY_ENABLED, "1").unwrap();
        state::set(store.conn(), state::KEY_EVER_ENABLED, "1").unwrap();
        state::set(store.conn(), state::KEY_HUB_URL, url).unwrap();
        state::set(
            store.conn(),
            state::KEY_DB_PATH,
            canonical.to_str().unwrap(),
        )
        .unwrap();
        reconciled_now(&store);
        store
    }

    fn push(store: &SqliteStore) -> PushReport {
        run_push_with(store, &config(), PushOptions::default(), settings()).unwrap()
    }

    fn push_limited(store: &SqliteStore, max_items: usize) -> PushReport {
        let opts = PushOptions {
            dry_run: false,
            max_items: Some(max_items),
        };
        run_push_with(store, &config(), opts, settings()).unwrap()
    }

    fn ltm(store: &SqliteStore, text: &str) -> String {
        store.store(memory("t", text, MemoryLayer::LTM)).unwrap()
    }

    fn stm(store: &SqliteStore, text: &str) -> String {
        store.store(memory("t", text, MemoryLayer::STM)).unwrap()
    }

    fn set_content(store: &SqliteStore, id: &str, text: &str) {
        let mut m = store.get(id).unwrap();
        m.content = text.to_string();
        store.update(&m).unwrap();
    }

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

    /// Held with the hash of an acknowledged upsert.
    fn held(store: &SqliteStore, id: &str) -> bool {
        sent(store, id).is_some_and(|hash| !hash.is_empty() && hash != outbox::MAYBE_HASH)
    }

    /// Sent to the hub, with no answer recorded for it.
    fn maybe(store: &SqliteStore, id: &str) -> bool {
        sent(store, id).as_deref() == Some(outbox::MAYBE_HASH)
    }

    /// Rows that record an acknowledged upsert.
    fn held_rows(store: &SqliteStore) -> i64 {
        store
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM hub_sent WHERE content_hash NOT IN ('', ?1)",
                rusqlite::params![outbox::MAYBE_HASH],
                |r| r.get(0),
            )
            .unwrap()
    }

    fn sent_rows(store: &SqliteStore) -> i64 {
        store
            .conn()
            .query_row("SELECT COUNT(*) FROM hub_sent", [], |r| r.get(0))
            .unwrap()
    }

    fn outbox_ids(store: &SqliteStore) -> Vec<String> {
        outbox::pending(store, 10_000)
            .unwrap()
            .into_iter()
            .map(|p| p.memory_id)
            .collect()
    }

    fn seq_of(store: &SqliteStore, id: &str) -> Option<i64> {
        outbox::pending(store, 10_000)
            .unwrap()
            .into_iter()
            .find(|p| p.memory_id == id)
            .map(|p| p.seq)
    }

    fn last_result(store: &SqliteStore) -> Option<String> {
        state::get(store.conn(), state::KEY_LAST_PUSH_RESULT).unwrap()
    }

    /// Every row of the three hub tables, as text.
    fn hub_tables(store: &SqliteStore) -> Vec<String> {
        let mut rows = Vec::new();
        for sql in [
            "SELECT 'state', key, value, '', '' FROM hub_state ORDER BY key",
            "SELECT 'outbox', memory_id, seq, forgotten, supersedes FROM hub_outbox ORDER BY memory_id",
            "SELECT 'sent', memory_id, content_hash, sent_at, '' FROM hub_sent ORDER BY memory_id",
        ] {
            let mut stmt = store.conn().prepare(sql).unwrap();
            let found = stmt
                .query_map([], |r| {
                    let cells: Vec<String> = (0..5)
                        // As stored: text that is not UTF-8 included.
                        .map(|i| r.get_ref(i).map(|v| format!("{v:?}")))
                        .collect::<Result<_, _>>()?;
                    Ok(cells.join("|"))
                })
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            rows.extend(found);
        }
        rows
    }

    fn items(req: &StubRequest) -> Vec<Value> {
        req.json()["items"].as_array().cloned().unwrap_or_default()
    }

    fn all_items(stub: &StubServer) -> Vec<Value> {
        stub.requests().iter().flat_map(items).collect()
    }

    /// An answer with the status `status_for` gives each item; `None` leaves
    /// the item out of the answer.
    fn answer(
        req: &StubRequest,
        status_for: impl Fn(&Value) -> Option<&'static str>,
    ) -> (u16, String) {
        let results: Vec<Value> = items(req)
            .iter()
            .filter_map(|item| {
                status_for(item).map(|s| json!({"origin_id": item["origin_id"], "status": s}))
            })
            .collect();
        (200, json!({"protocol": 1, "results": results}).to_string())
    }

    fn accept(req: &StubRequest) -> (u16, String) {
        answer(req, |item| {
            Some(if item["op"] == "upsert" {
                "stored"
            } else {
                "removed"
            })
        })
    }

    fn accepting_stub() -> StubServer {
        StubServer::start_with(accept)
    }

    // ── the plain path ──────────────────────────────────────────────────

    #[test]
    fn three_memories_go_out_in_one_request_and_a_second_push_sends_nothing() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let ids = [ltm(&store, "one"), ltm(&store, "two"), ltm(&store, "three")];

        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!(
            (report.upserted, report.remaining, report.rejected),
            (3, 0, 0)
        );

        let seen = stub.requests();
        assert_eq!(seen.len(), 1, "one request");
        let req = &seen[0];
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/api/sync/push");
        assert_eq!(
            req.header("authorization"),
            Some(format!("Bearer {TOKEN}").as_str())
        );
        assert_eq!(req.header("x-rein-action"), Some("1"));
        assert_eq!(req.header("content-type"), Some("application/json"));
        assert!(req.body.len() < MAX_REQUEST_BYTES);
        // The body is exactly a serialized PushRequest.
        let parsed: crate::hub::protocol::PushRequest = serde_json::from_str(&req.body).unwrap();
        assert_eq!(parsed.protocol, HUB_PROTOCOL_VERSION);
        assert_eq!(serde_json::to_string(&parsed).unwrap(), req.body);
        let sent_ids: Vec<String> = items(req)
            .iter()
            .map(|i| i["origin_id"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(sent_ids, ids, "in outbox order");
        assert!(items(req).iter().all(|i| i["op"] == "upsert"));

        assert!(outbox_ids(&store).is_empty());
        assert_eq!(sent_rows(&store), 3);
        assert!(ids.iter().all(|id| held(&store, id)));
        assert_eq!(last_result(&store).as_deref(), Some("ok"));
        let at = state::get(store.conn(), state::KEY_LAST_PUSH_AT)
            .unwrap()
            .expect("the time of the push is recorded");
        assert!(chrono::DateTime::parse_from_rfc3339(&at).is_ok());

        let again = push(&store);
        assert_eq!(again.result, "ok");
        assert_eq!(again.upserted, 0);
        assert_eq!(stub.requests().len(), 1, "nothing to send, no request");
    }

    #[test]
    fn an_edit_a_delete_and_a_forget_each_send_their_item() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let edited = ltm(&store, "to edit");
        let deleted = ltm(&store, "to delete");
        let forgotten = ltm(&store, "to forget");
        push(&store);
        let first = all_items(&stub);
        let first_rev = |id: &str| {
            first
                .iter()
                .find(|i| i["origin_id"] == id)
                .and_then(|i| i["rev"].as_u64())
                .unwrap()
        };
        let old_hash = sent(&store, &edited).unwrap();

        set_content(&store, &edited, "edited text");
        store.delete(&deleted).unwrap();
        store.delete_forgetting(&forgotten).unwrap();

        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!(
            (report.upserted, report.withdrawn, report.forgotten),
            (1, 1, 1)
        );
        let seen = stub.requests();
        assert_eq!(seen.len(), 2);
        let second = items(&seen[1]);
        let item = |id: &str| {
            second
                .iter()
                .find(|i| i["origin_id"] == id)
                .unwrap()
                .clone()
        };
        assert_eq!(item(&edited)["op"], "upsert");
        assert_eq!(item(&edited)["content"], "edited text");
        assert!(item(&edited)["rev"].as_u64().unwrap() > first_rev(&edited));
        assert_eq!(item(&deleted)["op"], "withdraw");
        assert!(item(&deleted)["rev"].as_u64().unwrap() > first_rev(&deleted));
        assert_eq!(item(&forgotten)["op"], "forget");

        assert!(outbox_ids(&store).is_empty());
        assert_ne!(sent(&store, &edited).unwrap(), old_hash);
        assert_eq!(sent(&store, &deleted), None);
        assert_eq!(sent(&store, &forgotten), None);
    }

    #[test]
    fn an_unchanged_answer_settles_and_is_counted_apart() {
        let stub = StubServer::start_with(|req| answer(req, |_| Some("unchanged")));
        let store = hub_store(&stub.url);
        let id = ltm(&store, "the hub has this already");
        let report = push(&store);
        assert_eq!((report.upserted, report.unchanged), (0, 1));
        assert!(outbox_ids(&store).is_empty());
        assert!(held(&store, &id));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_push_runs_inside_a_multi_thread_runtime() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let id = ltm(&store, "pushed from a runtime");
        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!(report.upserted, 1);
        assert!(held(&store, &id));
    }

    // ── answers the hub can give ────────────────────────────────────────

    #[test]
    fn a_rejected_item_moves_to_the_tail_and_the_others_settle() {
        let bad = Arc::new(Mutex::new(String::new()));
        let bad_in_stub = Arc::clone(&bad);
        let stub = StubServer::start_with(move |req| {
            let bad = bad_in_stub.lock().unwrap().clone();
            let (status, body) = answer(req, |item| {
                Some(if item["origin_id"] == bad.as_str() {
                    "rejected"
                } else {
                    "stored"
                })
            });
            // A reason this build may not know must not break parsing.
            (
                status,
                body.replace("\"rejected\"", "\"rejected\",\"reason\":\"too_large\""),
            )
        });
        let store = hub_store(&stub.url);
        let a = ltm(&store, "first");
        let b = ltm(&store, "second, refused");
        let c = ltm(&store, "third");
        *bad.lock().unwrap() = b.clone();
        let seq_before = seq_of(&store, &b).unwrap();
        let top_before = seq_of(&store, &c).unwrap();

        // One row per page: the rejected row gets a seq above every other
        // and must not be met again by the same push.
        let small_pages = Settings {
            page_size: 1,
            ..settings()
        };
        let report = run_push_with(&store, &config(), PushOptions::default(), small_pages).unwrap();
        assert_eq!(report.result, "ok");
        assert_eq!(
            (report.upserted, report.rejected, report.remaining),
            (2, 1, 1)
        );
        assert_eq!(stub.requests().len(), 1, "sent once");
        assert_eq!(outbox_ids(&store), [b.clone()]);
        let seq_after = seq_of(&store, &b).unwrap();
        assert!(seq_after > seq_before && seq_after > top_before);
        assert!(held(&store, &a) && held(&store, &c));
        assert!(maybe(&store, &b), "refused, yet it was on the wire");
    }

    fn assert_nothing_settled(
        store: &SqliteStore,
        ids: &[String],
        report: &PushReport,
        result: &str,
    ) {
        assert_eq!(report.result, result);
        assert_eq!(
            (
                report.upserted,
                report.withdrawn,
                report.forgotten,
                report.unchanged,
                report.rejected
            ),
            (0, 0, 0, 0, 0)
        );
        assert_eq!(report.remaining, ids.len());
        assert_eq!(outbox_ids(store), ids);
        assert_eq!(held_rows(store), 0);
        assert!(
            ids.iter().all(|id| maybe(store, id)),
            "every item handed to a request may have reached the hub"
        );
        assert_eq!(last_result(store).as_deref(), Some(result));
    }

    #[test]
    fn a_refused_token_or_an_unavailable_hub_stops_the_push_with_nothing_settled() {
        for (status, result) in [
            (401, "unauthorized"),
            (403, "forbidden"),
            (503, "unreachable"),
            (429, "unreachable"),
        ] {
            let stub = StubServer::start_with(move |req| (status, accept(req).1));
            let store = hub_store(&stub.url);
            let ids = [ltm(&store, "one"), ltm(&store, "two"), ltm(&store, "three")];
            let report = push(&store);
            assert_nothing_settled(&store, &ids, &report, result);
            assert_eq!(stub.requests().len(), 1, "HTTP {status}: stopped at once");
        }
    }

    // ── a request that gets no answer in time ───────────────────────────

    /// The time one request is given in these tests.
    const REQUEST_TIME: std::time::Duration = std::time::Duration::from_millis(1000);

    fn impatient() -> Settings {
        Settings {
            transport: Transport {
                timeout: REQUEST_TIME,
                ..Transport::for_test()
            },
            ..settings()
        }
    }

    fn push_impatiently(store: &SqliteStore) -> PushReport {
        run_push_with(store, &config(), PushOptions::default(), impatient()).unwrap()
    }

    /// The longest a stub holds an answer back. Never reached by a test
    /// that passes: it lets the stub's thread end after one that failed.
    const HELD_AT_MOST: std::time::Duration = std::time::Duration::from_secs(60);

    /// For a stub that is too slow for a request: `hold` keeps the answer
    /// back until the test lets one go through the sender, however long
    /// the machine takes over anything. One send lets one held answer go,
    /// also when it is sent before the stub got as far as holding.
    fn held_answers() -> (std::sync::mpsc::Sender<()>, impl Fn() + Send + 'static) {
        let (let_go, held) = std::sync::mpsc::channel::<()>();
        (let_go, move || {
            let _ = held.recv_timeout(HELD_AT_MOST);
        })
    }

    /// A request of four items gets no answer in time. The push stops,
    /// and the next one sends requests of half as many items, which are
    /// answered: everything is delivered. A push that ran to its end lets
    /// the next request be twice as large again.
    #[test]
    fn after_a_request_timed_out_the_next_push_sends_smaller_requests() {
        let (let_go, hold) = held_answers();
        let stub = StubServer::start_with(move |req| {
            if items(req).len() > 2 {
                hold();
            }
            accept(req)
        });
        let store = hub_store(&stub.url);
        for n in 0..4 {
            ltm(&store, &format!("memory number {n}"));
        }
        let report = push_impatiently(&store);
        assert_eq!(report.result, "unreachable", "{report:?}");
        assert_eq!(report.remaining, 4);
        assert_eq!(RequestLimit::read(store.conn()).items, 2);
        let_go.send(()).unwrap();

        let report = push_impatiently(&store);
        assert_eq!(report.result, "ok", "{report:?}");
        assert_eq!(report.upserted, 4);
        let sizes: Vec<usize> = stub.requests().iter().map(|req| items(req).len()).collect();
        assert_eq!(sizes, [4, 2, 2]);
        assert_eq!(
            RequestLimit::read(store.conn()).items,
            4,
            "twice as many after a push that ran to its end"
        );
        // And back at the full size the record is gone.
        let mut pushes = 0;
        while RequestLimit::read(store.conn()) != RequestLimit::FULL {
            pushes += 1;
            assert!(pushes < 40, "the limit never came back to the full size");
            ltm(&store, &format!("one more, number {pushes}"));
            assert_eq!(push_impatiently(&store).result, "ok");
        }
        assert_eq!(RequestLimit::read(store.conn()), RequestLimit::FULL);
        assert_eq!(
            state::get(store.conn(), state::KEY_REQUEST_LIMIT).unwrap(),
            None
        );
    }

    /// An item that gets no answer in time even alone goes to the tail,
    /// is left out of the next push and tried again, alone, by the one
    /// after; each further try without an answer leaves it out of twice
    /// as many pushes. The pushes that leave it out deliver everything
    /// else, and their requests grow back to more than one item: one slow
    /// item does not hold every request to one. Once it gets through, the
    /// note goes.
    #[test]
    fn an_item_that_times_out_alone_is_left_out_of_more_and_more_pushes() {
        let slow = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let (let_go, hold) = held_answers();
        let is_heavy = |item: &Value| {
            item["content"]
                .as_str()
                .is_some_and(|c| c.contains("heavy"))
        };
        let stub = StubServer::start_with({
            let slow = slow.clone();
            move |req| {
                let heavy = items(req).iter().any(is_heavy);
                if heavy && slow.load(std::sync::atomic::Ordering::SeqCst) {
                    hold();
                }
                accept(req)
            }
        });
        let store = hub_store(&stub.url);
        let heavy = ltm(&store, "the heavy one");
        let light = ltm(&store, "the light one");
        let status = |store: &SqliteStore| {
            crate::hub::admin::diagnose_with(
                store,
                &config(),
                &TokenSource::Fixed(Some(TOKEN.to_string())),
            )
            .unwrap()
        };
        let limit = |store: &SqliteStore| RequestLimit::read(store.conn()).items;
        // The number of items of each request so far.
        let sizes = |stub: &StubServer| -> Vec<usize> {
            stub.requests().iter().map(|req| items(req).len()).collect()
        };

        // Both in one request: no answer in time; then one item each.
        assert_eq!(push_impatiently(&store).result, "unreachable");
        assert_eq!(limit(&store), 1);
        assert_eq!(status(&store).status.slow_item_at, None);
        let_go.send(()).unwrap();

        // The heavy one alone gets none either: to the tail, and noted.
        let report = push_impatiently(&store);
        assert_eq!(report.result, "unreachable", "{report:?}");
        assert_eq!(report.unanswered, 1);
        assert_eq!(outbox_ids(&store), [light.clone(), heavy.clone()]);
        let found = status(&store);
        assert!(found.status.slow_item_at.is_some());
        assert_eq!(found.status.slow_item_left_out_for, Some(1));
        assert!(
            found.warnings.iter().any(|w| w.contains("a single item")),
            "{:?}",
            found.warnings
        );
        let shown = found.status.render();
        assert!(shown.contains("slow item:"), "{shown}");
        assert!(shown.contains("the next push leaves it out"), "{shown}");
        assert!(!shown.contains(&heavy));
        // A request of one item that got no answer says nothing about how
        // much a request can hold: the limit grows as after a push that
        // ran to its end.
        assert_eq!(limit(&store), 2);
        let_go.send(()).unwrap();
        assert_eq!(sizes(&stub), [2, 1]);

        // The next push leaves it out and delivers the light one: no
        // request for the heavy one, and nothing to wait for.
        let report = push_impatiently(&store);
        assert_eq!(report.result, "ok", "{report:?}");
        assert_eq!(report.upserted, 1);
        assert!(held(&store, &light) && !held(&store, &heavy));
        assert_eq!(sizes(&stub), [2, 1, 1]);
        assert!(!stub.requests()[2].body.contains("heavy"));
        let found = status(&store).status;
        assert!(found.slow_item_at.is_some(), "still noted");
        assert_eq!(found.slow_item_left_out_for, Some(0));
        assert!(found.render().contains("the next push sends it again"));
        assert_eq!(limit(&store), 4);

        // Its turn: it goes alone, although others are pending and a
        // request may hold four. No answer again: left out of two pushes.
        let more = [ltm(&store, "light two"), ltm(&store, "light three")];
        let report = push_impatiently(&store);
        assert_eq!(report.result, "unreachable", "{report:?}");
        assert_eq!(sizes(&stub), [2, 1, 1, 1]);
        assert!(stub.requests()[3].body.contains("heavy"));
        assert_eq!(status(&store).status.slow_item_left_out_for, Some(2));
        let_go.send(()).unwrap();

        // Two pushes leave it out. The first delivers the others in one
        // request of two items.
        let report = push_impatiently(&store);
        assert_eq!(report.result, "ok", "{report:?}");
        assert_eq!(report.upserted, 2);
        assert!(more.iter().all(|id| held(&store, id)));
        assert_eq!(sizes(&stub), [2, 1, 1, 1, 2]);
        assert_eq!(status(&store).status.slow_item_left_out_for, Some(1));
        let report = push_impatiently(&store);
        assert_eq!(report.result, "ok", "{report:?}");
        assert_eq!(report.remaining, 1);
        assert_eq!(sizes(&stub), [2, 1, 1, 1, 2], "nothing was sent");
        assert_eq!(status(&store).status.slow_item_left_out_for, Some(0));

        // Its turn again, and now it gets through: the note goes.
        slow.store(false, std::sync::atomic::Ordering::SeqCst);
        let report = push_impatiently(&store);
        assert_eq!(report.result, "ok", "{report:?}");
        assert!(held(&store, &heavy));
        assert_eq!(sizes(&stub), [2, 1, 1, 1, 2, 1]);
        let found = status(&store).status;
        assert_eq!(found.slow_item_at, None);
        assert_eq!(found.slow_item_left_out_for, None);
        assert!(!found.render().contains("slow item:"));
        assert_eq!(
            state::get(store.conn(), state::KEY_SLOW_ITEM).unwrap(),
            None
        );
    }

    /// The note of a slow item leaves out the entry it was written for
    /// and nothing else: an entry that was marked again since (another
    /// `seq`), and a note that cannot be read, leave nothing out, and a
    /// push that went through the whole queue takes the note away.
    #[test]
    fn a_slow_item_note_for_another_seq_or_one_that_cannot_be_read_leaves_nothing_out() {
        for note in ["4:4:{other_seq}:{id}", "nonsense", "4:4:x:{id}", "4:4:7:"] {
            let stub = accepting_stub();
            let store = hub_store(&stub.url);
            let id = ltm(&store, "one");
            let other_seq = seq_of(&store, &id).unwrap() + 100;
            let note = note
                .replace("{other_seq}", &other_seq.to_string())
                .replace("{id}", &id);
            state::set(store.conn(), state::KEY_SLOW_ITEM, &note).unwrap();
            state::set(
                store.conn(),
                state::KEY_SLOW_ITEM_AT,
                "2026-01-01T00:00:00Z",
            )
            .unwrap();
            let report = push(&store);
            assert_eq!((report.result, report.upserted), ("ok", 1), "{note}");
            assert_eq!(
                state::get(store.conn(), state::KEY_SLOW_ITEM).unwrap(),
                None,
                "{note}"
            );
            assert_eq!(
                state::get(store.conn(), state::KEY_SLOW_ITEM_AT).unwrap(),
                None,
                "{note}"
            );
        }
        // The note as written for the entry does leave it out, once.
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let id = ltm(&store, "one");
        let seq = seq_of(&store, &id).unwrap();
        state::set(
            store.conn(),
            state::KEY_SLOW_ITEM,
            &format!("1:1:{seq}:{id}"),
        )
        .unwrap();
        let report = push(&store);
        assert_eq!((report.upserted, report.remaining), (0, 1));
        assert!(stub.requests().is_empty());
        assert_eq!(push(&store).upserted, 1);
    }

    /// There is one note. When the walk has left the noted entry out and
    /// another entry then gets no answer alone, the note becomes that
    /// one's, with one push to leave it out: it is not counted down for
    /// the entry that was left out before.
    #[test]
    fn a_second_slow_item_takes_the_note_with_its_own_count() {
        let (let_go, hold) = held_answers();
        let stub = StubServer::start_with(move |req| {
            hold();
            accept(req)
        });
        let store = hub_store(&stub.url);
        let earlier = ltm(&store, "left out by the note");
        let seq = seq_of(&store, &earlier).unwrap();
        state::set(
            store.conn(),
            state::KEY_SLOW_ITEM,
            &format!("4:3:{seq}:{earlier}"),
        )
        .unwrap();
        let other = ltm(&store, "gets no answer alone");
        let report = push_impatiently(&store);
        let_go.send(()).unwrap();
        assert_eq!(report.result, "unreachable", "{report:?}");
        assert_eq!(stub.requests().len(), 1);
        assert_eq!(
            state::get(store.conn(), state::KEY_SLOW_ITEM).unwrap(),
            Some(format!("1:1:{}:{other}", seq_of(&store, &other).unwrap()))
        );
    }

    /// A hub that answers 200 with fewer results than the request held
    /// items has stopped in the middle of it (its database was held by
    /// someone else) or failed an item. What it answered is recorded, and
    /// the push ends there as `unreachable`: no further request, no
    /// larger requests afterwards, and a note of a slow item stays.
    #[test]
    fn an_answer_that_covers_only_a_part_of_a_request_ends_the_push() {
        // The hub answers the first item of every request and no other.
        let stub = StubServer::start_with(|req| {
            let first = items(req)[0]["origin_id"].clone();
            answer(req, |item| (item["origin_id"] == first).then_some("stored"))
        });
        let store = hub_store(&stub.url);
        let two_items = format!("{MAX_REQUEST_BYTES}:2");
        state::set(store.conn(), state::KEY_REQUEST_LIMIT, &two_items).unwrap();
        state::set(
            store.conn(),
            state::KEY_SLOW_ITEM_AT,
            "2026-01-01T00:00:00Z",
        )
        .unwrap();
        let ids: Vec<String> = (0..6)
            .map(|n| ltm(&store, &format!("number {n}")))
            .collect();

        let report = push(&store);
        assert_eq!(report.result, "unreachable", "{report:?}");
        assert_eq!((report.upserted, report.unanswered), (1, 1));
        assert_eq!(report.remaining, 5);
        assert_eq!(
            stub.requests().len(),
            1,
            "no request after the short answer"
        );
        assert!(held(&store, &ids[0]));
        assert_eq!(last_result(&store).as_deref(), Some("unreachable"));
        assert_eq!(
            state::get(store.conn(), state::KEY_REQUEST_LIMIT).unwrap(),
            Some(two_items),
            "the limit did not grow"
        );
        assert!(
            state::get(store.conn(), state::KEY_SLOW_ITEM_AT)
                .unwrap()
                .is_some(),
            "the note of a slow item stays"
        );
    }

    /// What is not about the time a transfer takes leaves the size of a
    /// request alone: a hub that cannot take a push now, a refusal, a
    /// connection that is refused. Nor does a hub's own 408 (it gave up
    /// reading the request), or its 500: neither says the device waited
    /// the time it gives a request.
    #[test]
    fn only_a_timeout_makes_requests_smaller() {
        for status in [503, 429, 408, 500, 401, 403] {
            let stub = StubServer::start_with(move |req| (status, accept(req).1));
            let store = hub_store(&stub.url);
            ltm(&store, "one");
            ltm(&store, "two");
            push_impatiently(&store);
            assert_eq!(
                state::get(store.conn(), state::KEY_REQUEST_LIMIT).unwrap(),
                None,
                "HTTP {status}"
            );
        }
        let store = hub_store(REFUSING_URL);
        ltm(&store, "one");
        ltm(&store, "two");
        assert_eq!(push_impatiently(&store).result, "unreachable");
        assert_eq!(
            state::get(store.conn(), state::KEY_REQUEST_LIMIT).unwrap(),
            None
        );
    }

    /// A recorded limit that cannot be read, or is out of range, is the
    /// full size or the nearest size a request can have.
    #[test]
    fn a_damaged_request_limit_is_read_as_a_usable_one() {
        let store = SqliteStore::in_memory().unwrap();
        let conn = store.conn();
        assert_eq!(RequestLimit::read(conn), RequestLimit::FULL);
        for (stored, bytes, items) in [
            ("1000:7", 1000, 7),
            ("0:0", 1, 1),
            ("99999999999:99999", MAX_REQUEST_BYTES, MAX_REQUEST_ITEMS),
            ("nonsense", MAX_REQUEST_BYTES, MAX_REQUEST_ITEMS),
            ("12", MAX_REQUEST_BYTES, MAX_REQUEST_ITEMS),
        ] {
            state::set(conn, state::KEY_REQUEST_LIMIT, stored).unwrap();
            assert_eq!(
                RequestLimit::read(conn),
                RequestLimit { bytes, items },
                "{stored}"
            );
        }
    }

    /// A loopback URL that refuses connections. Port 1 is never what a
    /// stub of a test running beside this one gets: those bind port 0,
    /// which the system answers from its ephemeral range. (A listener
    /// that is bound and dropped frees a port of that range, which the
    /// next stub to start can be given.) Nothing listens on it unless the
    /// machine runs the `tcpmux` service.
    const REFUSING_URL: &str = "http://127.0.0.1:1";

    #[test]
    fn a_refused_connection_is_unreachable_with_nothing_settled() {
        let store = hub_store(REFUSING_URL);
        let ids = [ltm(&store, "one"), ltm(&store, "two"), ltm(&store, "three")];
        let report = push(&store);
        assert_nothing_settled(&store, &ids, &report, "unreachable");
    }

    #[test]
    fn a_refused_three_item_request_is_resent_item_by_item() {
        let bad = Arc::new(Mutex::new(String::new()));
        let bad_in_stub = Arc::clone(&bad);
        let stub = StubServer::start_with(move |req| {
            let sent = items(req);
            let bad = bad_in_stub.lock().unwrap().clone();
            if sent.len() > 1 || sent[0]["origin_id"] == bad.as_str() {
                (413, "too large".to_string())
            } else {
                accept(req)
            }
        });
        let store = hub_store(&stub.url);
        let a = ltm(&store, "first");
        let b = ltm(&store, "second, always refused");
        let c = ltm(&store, "third");
        *bad.lock().unwrap() = b.clone();
        let seq_before = seq_of(&store, &b).unwrap();

        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!(
            (report.upserted, report.rejected, report.remaining),
            (2, 1, 1)
        );
        let seen = stub.requests();
        assert_eq!(seen.len(), 4, "the batch, then its three items singly");
        assert_eq!(items(&seen[0]).len(), 3);
        let singles: Vec<Value> = seen[1..].iter().flat_map(items).collect();
        assert_eq!(singles.len(), 3);
        assert_eq!(singles, items(&seen[0]), "the same items, the same revs");
        assert!(held(&store, &a) && held(&store, &c));
        assert!(maybe(&store, &b));
        assert_eq!(outbox_ids(&store), [b.clone()]);
        assert!(seq_of(&store, &b).unwrap() > seq_before);
    }

    #[test]
    fn a_refused_single_item_request_counts_as_rejected() {
        // Statuses that say something about the item. 3xx, 404 and 405 say
        // the URL is no push endpoint and stop the push instead
        // (`a_status_that_names_no_push_endpoint_stops_the_push_as_protocol`).
        for status in [400, 413, 422] {
            let stub = StubServer::start_with(move |_| (status, String::new()));
            let store = hub_store(&stub.url);
            let id = ltm(&store, "only one");
            let seq_before = seq_of(&store, &id).unwrap();
            let report = push(&store);
            // The push ran to its end, and nothing it sent was accepted.
            assert_eq!(report.result, "not_accepted", "HTTP {status}");
            assert_eq!(last_result(&store).as_deref(), Some("not_accepted"));
            assert_eq!((report.rejected, report.remaining), (1, 1));
            assert_eq!(stub.requests().len(), 1);
            assert!(seq_of(&store, &id).unwrap() > seq_before);
            assert!(maybe(&store, &id));
            assert!(!crate::hub::admin::push_succeeded(&report), "HTTP {status}");
        }
    }

    #[test]
    fn a_hub_that_fails_during_the_single_resends_stops_the_push() {
        let calls = Arc::new(Mutex::new(0u32));
        let calls_in_stub = Arc::clone(&calls);
        let stub = StubServer::start_with(move |req| {
            let mut n = calls_in_stub.lock().unwrap();
            *n += 1;
            match *n {
                1 => (413, String::new()),
                2 => accept(req),
                _ => (503, String::new()),
            }
        });
        let store = hub_store(&stub.url);
        let a = ltm(&store, "first");
        let b = ltm(&store, "second");
        let c = ltm(&store, "third");
        let report = push(&store);
        assert_eq!(report.result, "unreachable");
        assert_eq!((report.upserted, report.rejected), (1, 0));
        assert_eq!(stub.requests().len(), 3, "nothing after the failure");
        assert!(held(&store, &a));
        assert_eq!(outbox_ids(&store), [b, c]);
        assert_eq!(last_result(&store).as_deref(), Some("unreachable"));
    }

    #[test]
    fn an_answer_that_is_not_the_protocol_stops_the_push() {
        for body in ["<html>gateway</html>", r#"{"protocol":2,"results":[]}"#] {
            let stub = StubServer::start_with(move |_| (200, body.to_string()));
            let store = hub_store(&stub.url);
            let ids = [ltm(&store, "one"), ltm(&store, "two")];
            let report = push(&store);
            assert_nothing_settled(&store, &ids, &report, "protocol");
        }
    }

    #[test]
    fn an_item_missing_from_the_answer_stays_pending_at_the_tail() {
        let skip = Arc::new(Mutex::new(String::new()));
        let skip_in_stub = Arc::clone(&skip);
        let stub = StubServer::start_with(move |req| {
            let skip = skip_in_stub.lock().unwrap().clone();
            answer(req, |item| {
                (item["origin_id"] != skip.as_str()).then_some("stored")
            })
        });
        let store = hub_store(&stub.url);
        let a = ltm(&store, "answered");
        let b = ltm(&store, "not answered");
        *skip.lock().unwrap() = b.clone();
        let seq_before = seq_of(&store, &b).unwrap();

        let report = push(&store);
        // The answer was short of an item: what it held is recorded, and
        // the push ends there.
        assert_eq!(report.result, "unreachable");
        assert_eq!(
            (report.upserted, report.rejected, report.remaining),
            (1, 0, 1)
        );
        assert_eq!(report.unanswered, 1);
        assert_eq!(stub.requests().len(), 1, "not sent again in the same push");
        assert!(held(&store, &a));
        assert!(maybe(&store, &b));
        assert!(
            seq_of(&store, &b).unwrap() > seq_before,
            "still pending, moved to the tail"
        );

        // The next push offers it again, with a new rev.
        skip.lock().unwrap().clear();
        assert_eq!(push(&store).upserted, 1);
        let all = all_items(&stub);
        assert_eq!(all[2]["origin_id"], b.as_str());
        assert!(all[2]["rev"].as_u64() > all[1]["rev"].as_u64());
        assert!(held(&store, &b));
    }

    #[test]
    fn contradicting_answers_for_one_item_and_answers_for_unknown_ids_settle_nothing() {
        let stub = StubServer::start_with(|req| {
            let id = items(req)[0]["origin_id"].clone();
            let body = json!({"protocol": 1, "results": [
                {"origin_id": "never-sent", "status": "stored"},
                {"origin_id": id, "status": "stored"},
                {"origin_id": id, "status": "rejected"},
            ]});
            (200, body.to_string())
        });
        let store = hub_store(&stub.url);
        let id = ltm(&store, "answered twice");
        let seq_before = seq_of(&store, &id).unwrap();
        let report = push(&store);
        assert_eq!(report.result, "not_accepted");
        assert_eq!(
            (report.upserted, report.rejected, report.remaining),
            (0, 0, 1)
        );
        assert_eq!(report.unanswered, 1);
        assert!(seq_of(&store, &id).unwrap() > seq_before);
        assert!(maybe(&store, &id));
    }

    // ── an answer must be for the item and the op that were sent ────────

    /// Answers every item with `status`, echoing the item's `rev` plus
    /// `rev_offset`.
    fn echoing_stub(status: &'static str, rev_offset: u64) -> StubServer {
        StubServer::start_with(move |req| {
            let results: Vec<Value> = items(req)
                .iter()
                .map(|item| {
                    json!({
                        "origin_id": item["origin_id"],
                        "status": status,
                        "rev": item["rev"].as_u64().unwrap() + rev_offset,
                    })
                })
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        })
    }

    /// Not settled, not rejected: counted as unanswered and moved to the
    /// tail.
    fn assert_left_unanswered(store: &SqliteStore, id: &str, seq_before: i64, report: &PushReport) {
        assert_eq!(report.result, "not_accepted");
        assert_eq!(
            (
                report.upserted,
                report.withdrawn,
                report.forgotten,
                report.unchanged,
                report.rejected
            ),
            (0, 0, 0, 0, 0)
        );
        assert!(report.unanswered > 0);
        assert!(
            seq_of(store, id).unwrap() > seq_before,
            "not settled; moved to the tail"
        );
    }

    #[test]
    fn an_answer_echoing_the_rev_that_was_sent_settles() {
        let stub = echoing_stub("stored", 0);
        let store = hub_store(&stub.url);
        let id = ltm(&store, "answered for this rev");
        let report = push(&store);
        assert_eq!((report.upserted, report.remaining), (1, 0));
        assert!(held(&store, &id));
    }

    #[test]
    fn an_answer_for_another_rev_leaves_the_item_unanswered() {
        // `stale` is not in this list: its `rev` is the hub's own.
        for status in ["stored", "unchanged", "rejected"] {
            let stub = echoing_stub(status, 1);
            let store = hub_store(&stub.url);
            let id = ltm(&store, "answered for another rev");
            let seq_before = seq_of(&store, &id).unwrap();
            let report = push(&store);
            assert_left_unanswered(&store, &id, seq_before, &report);
            assert_eq!(report.remaining, 1, "{status}");
            assert!(maybe(&store, &id), "{status}");
            assert_eq!(stub.requests().len(), 1, "{status}: not sent again");
        }
    }

    #[test]
    fn an_answer_for_another_rev_does_not_spoil_the_one_for_this_rev() {
        let stub = StubServer::start_with(|req| {
            let item = &items(req)[0];
            let rev = item["rev"].as_u64().unwrap();
            let body = json!({"protocol": 1, "results": [
                {"origin_id": item["origin_id"], "status": "rejected", "rev": rev + 7},
                {"origin_id": item["origin_id"], "status": "stored", "rev": rev},
            ]});
            (200, body.to_string())
        });
        let store = hub_store(&stub.url);
        let id = ltm(&store, "answered twice, once for this rev");
        let report = push(&store);
        assert_eq!((report.upserted, report.rejected), (1, 0));
        assert!(held(&store, &id));
    }

    #[test]
    fn a_status_that_cannot_answer_an_upsert_leaves_it_unanswered() {
        let stub = StubServer::start_with(|req| answer(req, |_| Some("removed")));
        let store = hub_store(&stub.url);
        let id = ltm(&store, "an upsert answered with removed");
        let seq_before = seq_of(&store, &id).unwrap();
        let report = push(&store);
        assert_left_unanswered(&store, &id, seq_before, &report);
        assert!(maybe(&store, &id));
    }

    #[test]
    fn a_status_that_cannot_answer_a_withdraw_or_a_forget_leaves_it_unanswered() {
        for status in ["stored", "unchanged"] {
            let wrong = Arc::new(Mutex::new(false));
            let wrong_in_stub = Arc::clone(&wrong);
            let stub = StubServer::start_with(move |req| {
                if *wrong_in_stub.lock().unwrap() {
                    answer(req, |_| Some(status))
                } else {
                    accept(req)
                }
            });
            let store = hub_store(&stub.url);
            let deleted = ltm(&store, "to delete");
            let forgotten = ltm(&store, "to forget");
            assert_eq!(push(&store).upserted, 2);
            store.delete(&deleted).unwrap();
            store.delete_forgetting(&forgotten).unwrap();
            let seqs = [
                seq_of(&store, &deleted).unwrap(),
                seq_of(&store, &forgotten).unwrap(),
            ];
            let hashes = [sent(&store, &deleted), sent(&store, &forgotten)];

            *wrong.lock().unwrap() = true;
            let report = push(&store);
            assert_left_unanswered(&store, &deleted, seqs[0], &report);
            assert_left_unanswered(&store, &forgotten, seqs[1], &report);
            assert_eq!(report.remaining, 2, "{status}");
            assert_eq!(
                [sent(&store, &deleted), sent(&store, &forgotten)],
                hashes,
                "{status}: what the hub holds is still recorded"
            );

            // The right answers still settle them.
            *wrong.lock().unwrap() = false;
            let report = push(&store);
            assert_eq!((report.withdrawn, report.forgotten), (1, 1), "{status}");
            assert!(outbox_ids(&store).is_empty());
        }
    }

    #[test]
    fn rejected_and_stale_answer_any_op_and_neither_settles() {
        let status = Arc::new(Mutex::new("stored"));
        let status_in_stub = Arc::clone(&status);
        let stub = StubServer::start_with(move |req| {
            let status = *status_in_stub.lock().unwrap();
            answer(req, |_| Some(status))
        });
        let store = hub_store(&stub.url);
        let deleted = ltm(&store, "to delete");
        let forgotten = ltm(&store, "to forget");
        assert_eq!(push(&store).upserted, 2);
        store.delete(&deleted).unwrap();
        store.delete_forgetting(&forgotten).unwrap();

        *status.lock().unwrap() = "rejected";
        let report = push(&store);
        assert_eq!((report.rejected, report.remaining), (2, 2));
        *status.lock().unwrap() = "stale";
        let report = push(&store);
        assert_eq!((report.withdrawn, report.forgotten), (0, 0));
        assert_eq!((report.stale, report.rejected, report.remaining), (2, 0, 2));
        assert!(held(&store, &deleted) && held(&store, &forgotten));
        *status.lock().unwrap() = "removed";
        let report = push(&store);
        assert_eq!((report.withdrawn, report.forgotten), (1, 1));
        assert!(outbox_ids(&store).is_empty());
    }

    // ── batching, paging and the item limit ─────────────────────────────

    #[test]
    fn items_past_the_size_limit_go_out_in_several_requests() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let size = 200 * 1024;
        let ids = [
            ltm(&store, &"a".repeat(size)),
            ltm(&store, &"b".repeat(size)),
            ltm(&store, &"c".repeat(size)),
        ];
        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!(report.upserted, 3);
        let seen = stub.requests();
        assert_eq!(seen.len(), 2, "two fit in one request, the third does not");
        assert_eq!(items(&seen[0]).len(), 2);
        assert_eq!(items(&seen[1]).len(), 1);
        for req in &seen {
            assert!(req.body.len() <= MAX_REQUEST_BYTES, "{}", req.body.len());
            assert!(req.body.len() > size, "the text went out whole");
        }
        assert!(ids.iter().all(|id| held(&store, id)));
    }

    /// A request also ends at an item count, however small the items.
    #[test]
    fn items_past_the_item_limit_go_out_in_several_requests() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let count = MAX_REQUEST_ITEMS * 2 + 7;
        let ids: Vec<String> = (0..count)
            .map(|n| ltm(&store, &format!("a short fact, number {n}")))
            .collect();
        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!(report.upserted, count);
        let sizes: Vec<usize> = stub.requests().iter().map(|req| items(req).len()).collect();
        assert_eq!(sizes, [MAX_REQUEST_ITEMS, MAX_REQUEST_ITEMS, 7]);
        assert!(ids.iter().all(|id| held(&store, id)));
    }

    #[test]
    fn one_oversized_item_goes_alone() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let before = ltm(&store, "small before");
        let big = ltm(&store, &"x".repeat(600 * 1024));
        let after = ltm(&store, "small after");
        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!(report.upserted, 3);
        let seen = stub.requests();
        assert_eq!(seen.len(), 3);
        for req in &seen {
            let sent = items(req);
            if sent.iter().any(|i| i["origin_id"] == big.as_str()) {
                assert_eq!(sent.len(), 1, "the oversized item is alone");
                assert!(req.body.len() > MAX_REQUEST_BYTES);
            } else {
                assert!(req.body.len() <= MAX_REQUEST_BYTES);
            }
        }
        assert!(held(&store, &before) && held(&store, &big) && held(&store, &after));
    }

    #[test]
    fn a_row_moved_to_the_tail_mid_walk_is_not_met_again_by_the_same_push() {
        let bad = Arc::new(Mutex::new(String::new()));
        let bad_in_stub = Arc::clone(&bad);
        let stub = StubServer::start_with(move |req| {
            let bad = bad_in_stub.lock().unwrap().clone();
            answer(req, |item| {
                Some(if item["origin_id"] == bad.as_str() {
                    "rejected"
                } else {
                    "stored"
                })
            })
        });
        let store = hub_store(&stub.url);
        // Too large to share a request: the first is answered, and moved
        // to the tail, while the walk still has rows to read.
        let refused = ltm(&store, &"r".repeat(300 * 1024));
        let big = ltm(&store, &"s".repeat(300 * 1024));
        let small = ltm(&store, "small");
        *bad.lock().unwrap() = refused.clone();
        let small_pages = Settings {
            page_size: 1,
            ..settings()
        };
        let report = run_push_with(&store, &config(), PushOptions::default(), small_pages).unwrap();
        assert_eq!(report.result, "ok");
        assert_eq!(
            (report.upserted, report.rejected, report.remaining),
            (2, 1, 1)
        );
        let seen = stub.requests();
        assert_eq!(seen.len(), 2, "the refused item was sent once");
        assert_eq!(all_items(&stub).len(), 3);
        assert_eq!(outbox_ids(&store), [refused]);
        assert!(held(&store, &big) && held(&store, &small));
    }

    #[test]
    fn the_outbox_is_walked_in_pages() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let ids: Vec<String> = (0..5)
            .map(|n| ltm(&store, &format!("memory {n}")))
            .collect();
        // A short-term memory in between resolves to nothing.
        let short = stm(&store, "short term");
        let small_pages = Settings {
            page_size: 2,
            ..settings()
        };
        let report = run_push_with(&store, &config(), PushOptions::default(), small_pages).unwrap();
        assert_eq!(report.result, "ok");
        assert_eq!((report.upserted, report.remaining), (5, 0));
        assert_eq!(stub.requests().len(), 1, "pages do not split a request");
        assert_eq!(all_items(&stub).len(), 5);
        assert!(ids.iter().all(|id| held(&store, id)));
        assert_eq!(sent(&store, &short), None);
    }

    #[test]
    fn the_item_limit_stops_a_push_and_the_next_one_continues() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let ids: Vec<String> = (0..5)
            .map(|n| ltm(&store, &format!("memory {n}")))
            .collect();
        let first = push_limited(&store, 2);
        assert_eq!(first.result, "ok");
        assert_eq!((first.upserted, first.remaining), (2, 3));
        assert_eq!(outbox_ids(&store), ids[2..]);
        let second = push_limited(&store, 2);
        assert_eq!((second.upserted, second.remaining), (2, 1));
        assert_eq!(outbox_ids(&store), ids[4..]);
        assert_eq!(all_items(&stub).len(), 4);
    }

    /// A held memory superseded by a short-term one, then one more
    /// long-term memory. Returns `(old, new, extra)`.
    fn superseded_setup(store: &SqliteStore) -> (String, String, String) {
        let old = ltm(store, "old");
        assert_eq!(push(store).upserted, 1);
        let new = stm(store, "new");
        store.mark_superseded(&old, &new).unwrap();
        let extra = ltm(store, "extra");
        (old, new, extra)
    }

    #[test]
    fn a_deferred_row_at_the_head_does_not_stall_a_limited_push() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let (old, new, extra) = superseded_setup(&store);
        assert_eq!(
            outbox_ids(&store),
            [old.clone(), new.clone(), extra.clone()],
            "the deferred row comes first"
        );
        let head = outbox::pending_entry(&store, &old).unwrap().unwrap();
        assert!(matches!(
            outbox::resolve(&store, &head, false).unwrap(),
            Resolution::Defer
        ));

        let report = push_limited(&store, 1);
        assert_eq!(report.result, "ok");
        assert_eq!(report.upserted, 1);
        let seen = stub.requests();
        assert_eq!(seen.len(), 2, "the setup push and this one");
        let sent_now = items(&seen[1]);
        assert_eq!(sent_now.len(), 1, "the limit is one item");
        assert_eq!(sent_now[0]["origin_id"], new.as_str());
        assert_eq!(sent_now[0]["supersedes"], json!([old]));
        // The deferred row was settled by the second look, without a send.
        assert_eq!(sent(&store, &old).as_deref(), Some(""));
        assert_eq!(outbox_ids(&store), [extra]);
        assert_eq!((report.deferred, report.remaining), (0, 1));
    }

    #[test]
    fn a_second_look_settles_a_row_deferred_earlier_in_the_same_push() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let (old, new, extra) = superseded_setup(&store);
        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!((report.upserted, report.withdrawn), (2, 0));
        assert_eq!((report.deferred, report.remaining), (0, 0));
        assert_eq!(stub.requests().len(), 2, "no request for the deferred row");
        assert!(outbox_ids(&store).is_empty(), "one push was enough");
        assert_eq!(sent(&store, &old).as_deref(), Some(""));
        assert!(held(&store, &new) && held(&store, &extra));
    }

    fn dry(store: &SqliteStore) -> PushReport {
        let opts = PushOptions {
            dry_run: true,
            max_items: None,
        };
        run_push_with(store, &config(), opts, settings()).unwrap()
    }

    fn withdrawals(stub: &StubServer) -> Vec<Value> {
        all_items(stub)
            .into_iter()
            .filter(|item| item["op"] == "withdraw")
            .collect()
    }

    fn is_deferred(store: &SqliteStore, id: &str) -> bool {
        let entry = outbox::pending_entry(store, id).unwrap().unwrap();
        matches!(
            outbox::resolve(store, &entry, false).unwrap(),
            Resolution::Defer
        )
    }

    /// A replaced id waits for its successor, also when the successor's
    /// upsert went unanswered: withdrawing it would leave the hub with
    /// neither text if that upsert never arrived.
    #[test]
    fn a_replaced_id_whose_successor_went_unanswered_keeps_waiting_for_it() {
        let fail = Arc::new(Mutex::new(false));
        let fail_in_stub = Arc::clone(&fail);
        let stub = StubServer::start_with(move |req| {
            if *fail_in_stub.lock().unwrap() {
                (200, r#"{"protocol":1,"results":[]}"#.to_string())
            } else {
                accept(req)
            }
        });
        let store = hub_store(&stub.url);
        let (old, new, extra) = superseded_setup(&store);
        *fail.lock().unwrap() = true;
        assert_eq!(dry(&store).deferred, 1);
        let report = push(&store);
        assert_eq!(report.result, "unreachable", "an answer without results");
        assert_eq!(
            (report.upserted, report.withdrawn, report.unanswered),
            (0, 0, 2)
        );
        assert_eq!((report.deferred, report.remaining), (1, 3));
        assert_eq!(stub.requests().len(), 2, "the setup push and the walk");
        assert!(withdrawals(&stub).is_empty());
        assert!(is_deferred(&store, &old));
        assert!(
            maybe(&store, &old),
            "the unanswered upsert named it: the hub may have dropped it"
        );
        assert_eq!(outbox_ids(&store), [old.clone(), new.clone(), extra]);

        // Once the hub answers, the survivor takes the old id out. (The old
        // id was `?` when the survivor was resolved, so it also sends a
        // withdraw of its own after the survivor is acknowledged.)
        *fail.lock().unwrap() = false;
        let next = push(&store);
        assert_eq!(next.result, "ok");
        assert_eq!((next.upserted, next.deferred, next.remaining), (2, 0, 0));
        let upsert = all_items(&stub)
            .into_iter()
            .rfind(|item| item["origin_id"] == new.as_str())
            .unwrap();
        assert_eq!(upsert["supersedes"], json!([old]));
        assert_eq!(sent(&store, &old).as_deref(), Some(""), "a tombstone");
        assert!(held(&store, &new));
    }

    /// A survivor the hub refuses keeps the id it replaces at the hub: the
    /// older text is better than neither.
    #[test]
    fn a_replaced_id_whose_successor_is_rejected_keeps_waiting_for_it() {
        let bad = Arc::new(Mutex::new(String::new()));
        let bad_in_stub = Arc::clone(&bad);
        let stub = StubServer::start_with(move |req| {
            let bad = bad_in_stub.lock().unwrap().clone();
            answer(req, |item| {
                Some(if item["origin_id"] == bad.as_str() {
                    "rejected"
                } else if item["op"] == "upsert" {
                    "stored"
                } else {
                    "removed"
                })
            })
        });
        let store = hub_store(&stub.url);
        let (old, new, extra) = superseded_setup(&store);
        *bad.lock().unwrap() = new.clone();

        for round in 0..2 {
            let dry_run = dry(&store);
            let report = push(&store);
            // Something was accepted in the first round only.
            let (result, upserted) = if round == 0 {
                ("ok", 1)
            } else {
                ("not_accepted", 0)
            };
            assert_eq!(report.result, result, "round {round}");
            assert_eq!(
                (report.upserted, report.rejected, report.withdrawn),
                (upserted, 1, 0),
                "round {round}"
            );
            assert_eq!((report.deferred, report.remaining), (1, 2), "round {round}");
            assert_eq!(
                dry_run.deferred, report.deferred,
                "a dry run agrees about what waits"
            );
            assert!(withdrawals(&stub).is_empty(), "round {round}");
            assert!(is_deferred(&store, &old), "round {round}");
            assert!(
                sent(&store, &old).is_some_and(|hash| !hash.is_empty()),
                "round {round}: still held"
            );
            assert_eq!(outbox_ids(&store), [old.clone(), new.clone()]);
            // The survivor is offered again and still names the old id.
            let last = all_items(&stub)
                .into_iter()
                .rfind(|item| item["origin_id"] == new.as_str())
                .unwrap();
            assert_eq!(last["supersedes"], json!([old]));
        }
        assert!(held(&store, &extra));

        // The hub takes the survivor after all.
        bad.lock().unwrap().clear();
        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!(
            (report.upserted, report.deferred, report.remaining),
            (1, 0, 0)
        );
        assert_eq!(sent(&store, &old).as_deref(), Some(""), "a tombstone");
        assert!(held(&store, &new));
    }

    /// A lister that is no longer live sends no upsert, so nothing waits
    /// for it: the id it lists resolves on its own.
    #[test]
    fn a_replaced_id_does_not_wait_for_a_successor_that_is_no_longer_live() {
        for how in ["deprecated", "superseded"] {
            let stub = accepting_stub();
            let store = hub_store(&stub.url);
            let (old, new, extra) = superseded_setup(&store);
            assert!(is_deferred(&store, &old), "while the survivor is live");
            let change = if how == "deprecated" {
                "UPDATE memories SET status = 'deprecated' WHERE id = ?1 AND ?2 IS NOT NULL"
            } else {
                // Superseded in turn, and nobody lists it further.
                "UPDATE memories SET superseded_by = ?2 WHERE id = ?1"
            };
            store
                .conn()
                .execute(change, rusqlite::params![new, extra])
                .unwrap();
            let listed: String = store
                .conn()
                .query_row(
                    "SELECT supersedes FROM hub_outbox WHERE memory_id = ?1",
                    rusqlite::params![new],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(listed, json!([old]).to_string(), "{how}: still listed");

            assert!(!is_deferred(&store, &old), "{how}");
            let dry_run = dry(&store);
            assert_eq!((dry_run.deferred, dry_run.withdrawn), (0, 1), "{how}");
            let report = push(&store);
            assert_eq!(report.result, "ok", "{how}");
            assert_eq!(
                (report.upserted, report.withdrawn, report.deferred),
                (1, 1, 0),
                "{how}"
            );
            let sent_withdrawals = withdrawals(&stub);
            assert_eq!(sent_withdrawals.len(), 1, "{how}");
            assert_eq!(sent_withdrawals[0]["origin_id"], old.as_str());
            assert_eq!(sent(&store, &old).as_deref(), Some(""), "{how}");
            assert!(outbox_ids(&store).is_empty(), "{how}");
        }
    }

    /// A replaced by B replaced by C: C's row lists both, and B's row
    /// still lists A. B is not live, so A and B wait for C and for nothing
    /// else.
    #[test]
    fn a_chain_of_replacements_waits_for_its_live_end_only() {
        let reject = Arc::new(Mutex::new(true));
        let reject_in_stub = Arc::clone(&reject);
        let stub = StubServer::start_with(move |req| {
            let reject = *reject_in_stub.lock().unwrap();
            answer(req, |item| {
                Some(if item["op"] != "upsert" {
                    "removed"
                } else if reject && item["content"] == "c" {
                    "rejected"
                } else {
                    "stored"
                })
            })
        });
        let store = hub_store(&stub.url);
        let a = ltm(&store, "a");
        let b = ltm(&store, "b");
        assert_eq!(push(&store).upserted, 2);
        store.mark_superseded(&a, &b).unwrap();
        let c = stm(&store, "c");
        store.mark_superseded(&b, &c).unwrap();
        let listed = |id: &str| {
            outbox::pending_entry(&store, id)
                .unwrap()
                .unwrap()
                .supersedes
        };
        assert_eq!(listed(&b), [a.clone()], "the first hop is still noted");
        let mut on_c = listed(&c);
        on_c.sort();
        let mut both = vec![a.clone(), b.clone()];
        both.sort();
        assert_eq!(on_c, both);
        assert!(is_deferred(&store, &a) && is_deferred(&store, &b));

        // While the hub refuses C, both keep waiting.
        let report = push(&store);
        assert_eq!(
            (report.rejected, report.withdrawn, report.deferred),
            (1, 0, 2)
        );
        assert!(withdrawals(&stub).is_empty());
        assert!(is_deferred(&store, &a) && is_deferred(&store, &b));

        // B's own list does not count: with A taken off C's list, A no
        // longer waits, although B's row still names it.
        let c_list: String = store
            .conn()
            .query_row(
                "SELECT supersedes FROM hub_outbox WHERE memory_id = ?1",
                rusqlite::params![c],
                |r| r.get(0),
            )
            .unwrap();
        store
            .conn()
            .execute(
                "UPDATE hub_outbox SET supersedes = ?2 WHERE memory_id = ?1",
                rusqlite::params![c, json!([b]).to_string()],
            )
            .unwrap();
        assert_eq!(listed(&b), [a.clone()]);
        assert!(!is_deferred(&store, &a), "a dead lister defers nothing");
        assert!(is_deferred(&store, &b));
        store
            .conn()
            .execute(
                "UPDATE hub_outbox SET supersedes = ?2 WHERE memory_id = ?1",
                rusqlite::params![c, c_list],
            )
            .unwrap();

        // C is accepted: one upsert takes both out.
        *reject.lock().unwrap() = false;
        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!(
            (report.upserted, report.deferred, report.remaining),
            (1, 0, 0)
        );
        // (Both were `?` after the refused upserts that named them, so
        // each also sends a withdraw of its own after this one.)
        let upsert = all_items(&stub)
            .into_iter()
            .rfind(|item| item["origin_id"] == c.as_str())
            .unwrap();
        let mut named: Vec<String> = upsert["supersedes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        named.sort();
        assert_eq!(named, both);
        assert_eq!(sent(&store, &a).as_deref(), Some(""));
        assert_eq!(sent(&store, &b).as_deref(), Some(""));
        assert!(held(&store, &c));
    }

    /// A survivor that is dropped before it is sent (here: edited while the
    /// request before its own is in flight) stays pending with a newer
    /// `seq`. The id it replaces keeps waiting for it: withdrawing it now
    /// would leave the hub with neither the old nor the new text.
    #[test]
    fn a_replaced_id_whose_successor_was_dropped_before_sending_keeps_waiting_for_it() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("memories.db");
        let target = Arc::new(Mutex::new(String::new()));
        let target_in_stub = Arc::clone(&target);
        let stub = StubServer::start_with(move |req| {
            let id = target_in_stub.lock().unwrap().clone();
            if !id.is_empty() && items(req).iter().any(|i| i["content"] == "extra") {
                // The survivor changes while the request before its own is
                // in flight.
                let other = SqliteStore::new(&db, "test-model", 3072).unwrap();
                set_content(&other, &id, "the survivor, edited");
                target_in_stub.lock().unwrap().clear();
            }
            accept(req)
        });
        let store = file_store(&dir, &stub.url);
        let old = ltm(&store, "old");
        assert_eq!(push(&store).upserted, 1);
        let old_hash = sent(&store, &old).unwrap();
        let extra = ltm(&store, "extra");
        // Too large to share a request with `extra`.
        let new = stm(&store, &"n".repeat(520 * 1024));
        store.mark_superseded(&old, &new).unwrap();
        assert_eq!(outbox_ids(&store), [extra, old.clone(), new.clone()]);
        *target.lock().unwrap() = new.clone();

        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!((report.upserted, report.withdrawn), (1, 0));
        assert_eq!(report.deferred, 1, "the replaced id still waits");
        assert!(
            all_items(&stub).iter().all(|item| item["op"] != "withdraw"),
            "no withdraw while the survivor is pending"
        );
        assert!(all_items(&stub)
            .iter()
            .all(|item| item["origin_id"] != new.as_str()));
        assert_eq!(
            sent(&store, &old),
            Some(old_hash),
            "still held, as before the survivor's draw"
        );
        assert_eq!(outbox_ids(&store), [old.clone(), new.clone()]);
        let waiting = outbox::pending_entry(&store, &old).unwrap().unwrap();
        assert!(matches!(
            outbox::resolve(&store, &waiting, false).unwrap(),
            Resolution::Defer
        ));

        // The next push sends the survivor, which takes the old id out.
        let next = push(&store);
        assert_eq!(next.result, "ok");
        assert_eq!((next.upserted, next.withdrawn, next.deferred), (1, 0, 0));
        let last = all_items(&stub).pop().unwrap();
        assert_eq!(last["origin_id"], new.as_str());
        assert_eq!(last["content"], "the survivor, edited");
        assert_eq!(last["supersedes"], json!([old]));
        assert!(all_items(&stub).iter().all(|item| item["op"] != "withdraw"));
        assert_eq!(sent(&store, &old).as_deref(), Some(""), "a tombstone");
        assert!(held(&store, &new));
        assert!(outbox_ids(&store).is_empty());
    }

    /// The same for a survivor the last look takes out of its request, and
    /// for one dropped before its single resend: neither lets the id it
    /// replaces down.
    #[test]
    fn a_survivor_dropped_by_the_last_look_lets_nothing_down() {
        for refuse_batches in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let db = dir.path().join("memories.db");
            let target = Arc::new(Mutex::new(String::new()));
            let target_in_stub = Arc::clone(&target);
            let stub = StubServer::start_with(move |req| {
                if refuse_batches && items(req).len() > 1 {
                    // Edited after the refused request, before the resend.
                    let id = target_in_stub.lock().unwrap().clone();
                    let other = SqliteStore::new(&db, "test-model", 3072).unwrap();
                    set_content(&other, &id, "the survivor, edited");
                    return (413, String::new());
                }
                accept(req)
            });
            let store = file_store(&dir, &stub.url);
            let old = ltm(&store, "old");
            assert_eq!(push(&store).upserted, 1);
            let new = stm(&store, "new");
            store.mark_superseded(&old, &new).unwrap();
            let extra = ltm(&store, "extra");
            *target.lock().unwrap() = new.clone();

            with_pusher(&store, |pusher| {
                for p in outbox::pending(&store, 10_000).unwrap() {
                    pusher.look(p, false).unwrap();
                }
                assert_eq!(pusher.batch.len(), 2, "the survivor and one more");
                if !refuse_batches {
                    set_content(&store, &new, "the survivor, edited");
                }
                pusher.flush().unwrap();
            });
            assert!(is_deferred(&store, &old), "refused batch: {refuse_batches}");
            assert!(held(&store, &extra));
            assert!(outbox_ids(&store).contains(&new));
            assert!(all_items(&stub).iter().all(|item| item["op"] != "withdraw"));
            let report = push(&store);
            // The survivor goes first and names the old id. After a refused
            // request the old id is `?` (the request that named it was on
            // the wire), so it also sends a withdraw of its own once the
            // survivor is acknowledged.
            let own_withdraw = usize::from(refuse_batches);
            assert_eq!((report.upserted, report.withdrawn), (1, own_withdraw));
            let sent_now: Vec<Value> = all_items(&stub).into_iter().rev().take(2).collect();
            let upsert = &sent_now[own_withdraw];
            assert_eq!(upsert["origin_id"], new.as_str());
            assert_eq!(upsert["supersedes"], json!([old]));
            assert_eq!(sent(&store, &old).as_deref(), Some(""));
            assert!(outbox_ids(&store).is_empty());
        }
    }

    // ── checks before anything is sent ──────────────────────────────────

    #[test]
    fn the_token_comes_from_the_source_the_settings_name() {
        let with = config();
        let without = ReinConfig::default();
        let fixed = TokenSource::Fixed(Some("pinned".to_string()));
        assert_eq!(fixed.token(&with).as_deref(), Some("pinned"));
        assert_eq!(fixed.token(&without).as_deref(), Some("pinned"));
        assert_eq!(TokenSource::Fixed(None).token(&with), None);
        // The production source is `ReinConfig::secret`, whatever that
        // gives in this process.
        assert_eq!(
            TokenSource::Config.token(&with),
            with.secret(HUB_TOKEN_SECRET)
        );
        assert!(matches!(Settings::default().token, TokenSource::Config));

        // A pinned token is the one the stub sees, also when the config
        // holds another.
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        ltm(&store, "pending");
        let mut other = ReinConfig::default();
        other
            .secrets
            .insert(HUB_TOKEN_SECRET.to_string(), "another-token".to_string());
        run_push_with(&store, &other, PushOptions::default(), settings()).unwrap();
        assert_eq!(
            stub.requests()[0].header("authorization"),
            Some(format!("Bearer {TOKEN}").as_str())
        );
    }

    #[test]
    fn a_disabled_hub_sends_nothing() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        ltm(&store, "pending");
        state::set(store.conn(), state::KEY_ENABLED, "0").unwrap();
        let report = push(&store);
        assert_eq!(report.result, "disabled");
        assert!(stub.requests().is_empty());
        assert_eq!(last_result(&store), None);
    }

    #[test]
    fn plain_http_to_another_host_is_refused_before_any_request() {
        let stub = accepting_stub();
        let store = hub_store("http://hub.invalid");
        let id = ltm(&store, "pending");
        let report = push(&store);
        assert_eq!(report.result, "config");
        assert_eq!(report.remaining, 1);
        assert!(stub.requests().is_empty());
        assert_eq!(outbox_ids(&store), [id]);
        assert_eq!(last_result(&store).as_deref(), Some("config"));
    }

    #[test]
    fn a_missing_url_is_config_and_a_missing_token_is_unauthorized() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let id = ltm(&store, "pending");

        // A config that has a token does not matter: the source decides.
        let report = run_push_with(
            &store,
            &config(),
            PushOptions::default(),
            settings_without_a_token(),
        )
        .unwrap();
        assert_eq!(report.result, "unauthorized");
        assert_eq!(last_result(&store).as_deref(), Some("unauthorized"));

        store
            .conn()
            .execute("DELETE FROM hub_state WHERE key = 'hub_url'", [])
            .unwrap();
        assert_eq!(push(&store).result, "config");
        // The URL is looked at before the token.
        let report = run_push_with(
            &store,
            &config(),
            PushOptions::default(),
            settings_without_a_token(),
        )
        .unwrap();
        assert_eq!(report.result, "config");

        assert!(stub.requests().is_empty());
        assert_eq!(outbox_ids(&store), [id]);
    }

    #[test]
    fn a_database_other_than_the_enabled_one_is_refused() {
        let stub = accepting_stub();
        let dir = tempfile::tempdir().unwrap();
        let store = file_store(&dir, &stub.url);
        let id = ltm(&store, "pending");

        state::set(
            store.conn(),
            state::KEY_DB_PATH,
            "/somewhere/else/memories.db",
        )
        .unwrap();
        let report = push(&store);
        assert_eq!(report.result, "wrong_database");
        assert_eq!(report.remaining, 1);

        store
            .conn()
            .execute("DELETE FROM hub_state WHERE key = 'db_path'", [])
            .unwrap();
        assert_eq!(push(&store).result, "wrong_database", "no recorded path");

        assert!(stub.requests().is_empty());
        assert_eq!(outbox_ids(&store), [id]);
        assert_eq!(
            last_result(&store),
            None,
            "nothing is written to this database"
        );
        assert!(!database_lock_path(store.db_path(), PUSH_LOCK_SUFFIX).exists());
    }

    #[test]
    fn a_file_database_pushes_under_its_lock() {
        let stub = accepting_stub();
        let dir = tempfile::tempdir().unwrap();
        let store = file_store(&dir, &stub.url);
        let id = ltm(&store, "on disk");
        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert!(held(&store, &id));
        let lock = database_lock_path(store.db_path(), PUSH_LOCK_SUFFIX);
        assert!(lock.exists());
        // Released: the next push takes it again.
        set_content(&store, &id, "edited on disk");
        assert_eq!(push(&store).upserted, 1);
    }

    #[test]
    fn a_push_while_another_holds_the_lock_is_busy() {
        let stub = accepting_stub();
        let dir = tempfile::tempdir().unwrap();
        let store = file_store(&dir, &stub.url);
        let id = ltm(&store, "pending");
        let lock = database_lock_path(store.db_path(), PUSH_LOCK_SUFFIX);
        let holder = SingleFlightLock::try_acquire(&lock, std::time::SystemTime::now())
            .unwrap()
            .expect("the test takes the lock first");

        let report = push(&store);
        assert_eq!(report.result, "busy");
        assert_eq!(report.remaining, 1);
        assert!(stub.requests().is_empty());
        assert_eq!(outbox_ids(&store), [id.clone()]);
        assert_eq!(last_result(&store), None);

        drop(holder);
        assert_eq!(push(&store).result, "ok");
        assert!(held(&store, &id));
    }

    #[test]
    fn a_lock_that_cannot_be_taken_is_a_lock_error() {
        let stub = accepting_stub();
        let dir = tempfile::tempdir().unwrap();
        let store = file_store(&dir, &stub.url);
        let id = ltm(&store, "pending");
        // A directory where the lock file should be: it cannot be opened.
        std::fs::create_dir(database_lock_path(store.db_path(), PUSH_LOCK_SUFFIX)).unwrap();

        let report = push(&store);
        assert_eq!(report.result, "lock_error");
        assert!(stub.requests().is_empty());
        assert_eq!(outbox_ids(&store), [id]);
        assert_eq!(sent_rows(&store), 0);
        assert_eq!(last_result(&store), None);
    }

    #[test]
    fn an_in_memory_database_pushes_without_a_lock_file() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let id = ltm(&store, "in memory");
        // No `db_path` is recorded either: the check does not apply.
        assert_eq!(state::get(store.conn(), state::KEY_DB_PATH).unwrap(), None);
        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert!(held(&store, &id));
        assert!(!database_lock_path(store.db_path(), PUSH_LOCK_SUFFIX).exists());
    }

    // ── a request in flight ─────────────────────────────────────────────

    #[test]
    fn a_memory_edited_while_its_request_is_in_flight_stays_in_the_outbox() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("memories.db");
        let edits = Arc::new(Mutex::new(Vec::<Result<usize, String>>::new()));
        let edits_in_stub = Arc::clone(&edits);
        let stub = StubServer::start_with(move |req| {
            // Another connection writes while the push waits for its
            // answer. With no busy timeout it fails at once if the push
            // holds a transaction.
            let mut log = edits_in_stub.lock().unwrap();
            if log.is_empty() {
                let id = items(req)[0]["origin_id"].as_str().unwrap().to_string();
                let edit = rusqlite::Connection::open(&db)
                    .and_then(|conn| {
                        conn.busy_timeout(std::time::Duration::ZERO)?;
                        conn.execute(
                            "UPDATE memories SET content = 'edited in flight' WHERE id = ?1",
                            rusqlite::params![id],
                        )
                    })
                    .map_err(|e| e.to_string());
                log.push(edit);
            }
            accept(req)
        });
        let store = file_store(&dir, &stub.url);
        let id = ltm(&store, "as first written");
        let seq_before = seq_of(&store, &id).unwrap();

        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!(*edits.lock().unwrap(), [Ok(1)], "the edit went through");
        assert_eq!(report.upserted, 1);
        assert_eq!(report.remaining, 1);
        assert_eq!(
            stub.requests().len(),
            1,
            "the new mark waits for the next push"
        );
        assert!(seq_of(&store, &id).unwrap() > seq_before);
        // `hub_sent` holds what the hub was given, not the newer text.
        let first_hash = sent(&store, &id).unwrap();
        assert_eq!(all_items(&stub)[0]["content_hash"], first_hash.as_str());

        assert_eq!(push(&store).upserted, 1);
        let all = all_items(&stub);
        assert_eq!(all[1]["content"], "edited in flight");
        assert_ne!(sent(&store, &id).unwrap(), first_hash);
        assert!(outbox_ids(&store).is_empty());
    }

    // ── between resolving an item and sending it ────────────────────────

    const SECOND_TEXT: &str = "second-marker";

    /// What a test sees of a push in which something happened to the second
    /// memory while the request carrying the first was in flight.
    struct InFlight {
        stub: StubServer,
        store: SqliteStore,
        second: String,
        /// `hub_sent` for the second memory as another connection saw it
        /// while the first request was in flight.
        sent_in_flight: Arc<Mutex<Vec<Option<String>>>>,
        _dir: tempfile::TempDir,
    }

    /// Two memories too large to share a request. While the request with
    /// the first is in flight, `act` runs for the second on a connection of
    /// its own. The stub accepts everything.
    fn in_flight(act: impl Fn(&SqliteStore, &str) + Send + 'static) -> InFlight {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("memories.db");
        let target = Arc::new(Mutex::new(String::new()));
        let target_in_stub = Arc::clone(&target);
        let sent_in_flight = Arc::new(Mutex::new(Vec::new()));
        let seen_in_stub = Arc::clone(&sent_in_flight);
        let mut acted = false;
        let stub = StubServer::start_with(move |req| {
            if !acted {
                acted = true;
                let id = target_in_stub.lock().unwrap().clone();
                let other = SqliteStore::new(&db, "test-model", 3072).unwrap();
                seen_in_stub.lock().unwrap().push(sent(&other, &id));
                act(&other, &id);
            }
            accept(req)
        });
        let store = file_store(&dir, &stub.url);
        ltm(&store, &"f".repeat(300 * 1024));
        let second = ltm(&store, &format!("{SECOND_TEXT} {}", "s".repeat(300 * 1024)));
        *target.lock().unwrap() = second.clone();
        InFlight {
            stub,
            store,
            second,
            sent_in_flight,
            _dir: dir,
        }
    }

    impl InFlight {
        fn assert_the_old_text_never_left(&self) {
            for req in self.stub.requests() {
                assert!(
                    !req.body.contains(SECOND_TEXT),
                    "the text as it was before the change went out"
                );
            }
            assert_eq!(
                *self.sent_in_flight.lock().unwrap(),
                [None],
                "nothing was drawn for an entry that waits behind a request"
            );
        }

        fn items_for_second(&self) -> Vec<Value> {
            all_items(&self.stub)
                .into_iter()
                .filter(|item| item["origin_id"] == self.second.as_str())
                .collect()
        }
    }

    #[test]
    fn a_memory_forgotten_while_an_earlier_request_is_in_flight_is_not_uploaded() {
        let t = in_flight(|other, id| other.delete_forgetting(id).unwrap());
        let report = push(&t.store);
        assert_eq!(report.result, "ok");
        assert_eq!(report.upserted, 1);
        t.assert_the_old_text_never_left();
        assert!(t.items_for_second().is_empty());
        assert_eq!(sent(&t.store, &t.second), None, "the hub cannot hold it");

        // The hub never got it, so there is nothing to forget there.
        let requests = t.stub.requests().len();
        let next = push(&t.store);
        assert_eq!(next.result, "ok");
        assert_eq!(t.stub.requests().len(), requests, "no forget is sent");
        assert!(outbox_ids(&t.store).is_empty());
        assert_eq!(sent(&t.store, &t.second), None);
        assert_eq!(sent_rows(&t.store), 1, "the first memory only");
    }

    #[test]
    fn a_memory_deleted_while_an_earlier_request_is_in_flight_is_not_uploaded() {
        let t = in_flight(|other, id| other.delete(id).unwrap());
        let report = push(&t.store);
        assert_eq!(report.result, "ok");
        t.assert_the_old_text_never_left();
        assert!(t.items_for_second().is_empty());

        let requests = t.stub.requests().len();
        push(&t.store);
        assert_eq!(t.stub.requests().len(), requests, "nothing to withdraw");
        assert!(outbox_ids(&t.store).is_empty());
        assert_eq!(sent(&t.store, &t.second), None);
    }

    #[test]
    fn a_memory_edited_while_an_earlier_request_is_in_flight_goes_out_with_the_new_text() {
        let t = in_flight(|other, id| {
            let mut m = other.get(id).unwrap();
            m.content = "edited-marker".to_string();
            m.summary = "edited".to_string();
            other.update(&m).unwrap();
        });
        push(&t.store);
        t.assert_the_old_text_never_left();
        push(&t.store);
        t.assert_the_old_text_never_left();
        let sent_for_it = t.items_for_second();
        assert_eq!(sent_for_it.len(), 1, "sent once, by this push or the next");
        assert_eq!(sent_for_it[0]["content"], "edited-marker");
        assert!(held(&t.store, &t.second));
        assert!(outbox_ids(&t.store).is_empty());
    }

    /// Runs `body` with a pusher on `store` that has nothing queued yet.
    fn with_pusher<T>(store: &SqliteStore, body: impl FnOnce(&mut Pusher<'_>) -> T) -> T {
        let url = state::get(store.conn(), state::KEY_HUB_URL)
            .unwrap()
            .unwrap();
        let client = HubClient::for_test(&url, TOKEN, false).unwrap();
        let bridge = Bridge::new().unwrap();
        let mut pusher = Pusher::new(store, &client, &bridge, usize::MAX);
        body(&mut pusher)
    }

    /// Resolves every pending entry into the pusher's request, as the walk
    /// does, without sending it.
    fn queue_everything(pusher: &mut Pusher<'_>) {
        for p in outbox::pending(pusher.store, 10_000).unwrap() {
            assert!(
                pusher.look(p, false).unwrap().is_none(),
                "nothing is deferred"
            );
        }
    }

    /// A withdraw for an id whose entry is flagged forgotten is not held
    /// back by a live row that lists the id: resolving it skipped the
    /// deferral for the flag, and the last look must not undo that.
    #[test]
    fn the_last_look_does_not_drop_the_withdraw_of_a_flagged_id_a_live_row_lists() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let (old, new, _extra) = superseded_setup(&store);
        assert!(is_deferred(&store, &old), "listed by a live row");
        // Flagged while its row exists and is not live.
        outbox::note_forgotten(store.conn(), &old).unwrap();
        let flagged = outbox::pending_entry(&store, &old).unwrap().unwrap();
        assert!(flagged.forgotten);
        assert!(store.get(&old).is_ok() && held(&store, &old));
        assert!(outbox::listed_by_live_rows(store.conn())
            .unwrap()
            .contains(&old));

        with_pusher(&store, |pusher| {
            assert!(
                pusher.look(flagged, false).unwrap().is_none(),
                "not deferred"
            );
            assert_eq!(pusher.batch.len(), 1);
            assert!(matches!(
                pusher.batch[0].resolution,
                Resolution::Withdraw { .. }
            ));
            assert_eq!(
                pusher.last_look(&pusher.batch, false).unwrap(),
                [true],
                "the withdraw is sent"
            );
            pusher.flush().unwrap();
            assert_eq!(pusher.report.withdrawn, 1);
        });
        let sent_withdraws = withdrawals(&stub);
        assert_eq!(sent_withdraws.len(), 1);
        assert_eq!(sent_withdraws[0]["origin_id"], old.as_str());
        assert_eq!(sent(&store, &old).as_deref(), Some(""), "taken out");
        assert_eq!(outbox_ids(&store).first(), Some(&new), "its row is done");

        // The same id without the flag is still held back.
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let (old, _new, _extra) = superseded_setup(&store);
        with_pusher(&store, |pusher| {
            let entry = outbox::pending_entry(&store, &old).unwrap().unwrap();
            assert!(!entry.forgotten);
            let queued = Queued {
                pending: entry,
                resolution: Resolution::Withdraw { rev: 1 },
                item: Vec::new(),
                marks: Vec::new(),
                undeferred: false,
            };
            assert_eq!(pusher.last_look(&[queued], false).unwrap(), [false]);
        });
    }

    /// The last look before a request leaves. The walk cannot be made to
    /// pause between resolving an item and sending it, so this drives the
    /// pusher directly: resolve, change the database, send.
    #[test]
    fn an_item_that_changed_after_it_was_resolved_is_dropped_before_the_request_leaves() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let held_before = ltm(&store, "held, edited, then forgotten");
        assert_eq!(push(&store).upserted, 1);
        let old_hash = sent(&store, &held_before).unwrap();
        set_content(&store, &held_before, "edited before the forget");
        let kept = ltm(&store, "kept");
        let forgotten = ltm(&store, "forgotten-marker");
        let deleted = ltm(&store, "deleted-marker");
        let edited = ltm(&store, "edited-old-marker");

        with_pusher(&store, |pusher| {
            queue_everything(pusher);
            assert_eq!(pusher.batch.len(), 5);
            for id in [&held_before, &kept, &forgotten, &deleted, &edited] {
                assert!(maybe(&store, id), "drawn: the hub may hold it");
            }
            store.delete_forgetting(&held_before).unwrap();
            store.delete_forgetting(&forgotten).unwrap();
            store.delete(&deleted).unwrap();
            set_content(&store, &edited, "edited-new");
            pusher.flush().unwrap();
        });

        let seen = stub.requests();
        assert_eq!(seen.len(), 2, "the setup push and one request");
        let went_out = items(&seen[1]);
        assert_eq!(went_out.len(), 1, "{}", seen[1].body);
        assert_eq!(went_out[0]["origin_id"], kept.as_str());
        for marker in ["forgotten-marker", "deleted-marker", "edited-old-marker"] {
            assert!(!seen[1].body.contains(marker), "{marker}");
        }
        assert!(held(&store, &kept));
        // What the draws wrote for the items that did not go is taken back.
        assert_eq!(sent(&store, &held_before), Some(old_hash));
        assert_eq!(sent(&store, &forgotten), None);
        assert_eq!(sent(&store, &deleted), None);
        assert_eq!(sent(&store, &edited), None);

        // The next push: a forget for the one the hub holds, the edited one
        // with its new text, nothing for the two the hub never got.
        let report = push(&store);
        assert_eq!((report.forgotten, report.upserted), (1, 1));
        let next = items(&stub.requests()[2]);
        assert_eq!(next.len(), 2);
        let of = |id: &str| next.iter().find(|i| i["origin_id"] == id).unwrap().clone();
        assert_eq!(of(&held_before)["op"], "forget");
        assert_eq!(of(&edited)["content"], "edited-new");
        assert!(outbox_ids(&store).is_empty());
        assert_eq!(sent_rows(&store), 2, "the kept and the edited memory");
    }

    #[test]
    fn an_item_forgotten_during_the_single_resends_is_not_sent_again() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("memories.db");
        let target = Arc::new(Mutex::new(String::new()));
        let target_in_stub = Arc::clone(&target);
        let mut singles = 0;
        let stub = StubServer::start_with(move |req| {
            if items(req).len() > 1 {
                return (413, String::new());
            }
            singles += 1;
            if singles == 1 {
                let other = SqliteStore::new(&db, "test-model", 3072).unwrap();
                let id = target_in_stub.lock().unwrap().clone();
                other.delete_forgetting(&id).unwrap();
            }
            accept(req)
        });
        let store = file_store(&dir, &stub.url);
        let a = ltm(&store, "first");
        let b = ltm(&store, "second");
        let c = ltm(&store, "third, forgotten meanwhile");
        *target.lock().unwrap() = c.clone();

        let report = push(&store);
        assert_eq!(report.upserted, 2);
        let seen = stub.requests();
        assert_eq!(seen.len(), 3, "the batch, then two of its items singly");
        let singly: Vec<Value> = seen[1..].iter().flat_map(items).collect();
        assert!(singly.iter().all(|i| i["origin_id"] != c.as_str()));
        assert!(held(&store, &a) && held(&store, &b));
        assert!(maybe(&store, &c), "it was in the refused request");

        let next = push(&store);
        assert_eq!(next.forgotten, 1, "the hub may hold it: it is told");
        assert_eq!(all_items(&stub).last().unwrap()["op"], "forget");
        assert!(outbox_ids(&store).is_empty());
        assert_eq!(sent(&store, &c), None);
    }

    // ── the mark is on disk before a request, and gone for what never left ──

    fn synced_commits() -> usize {
        state::SYNCED_COMMITS.with(std::cell::Cell::get)
    }

    #[test]
    fn every_request_is_preceded_by_one_synced_commit() {
        // One request for three items: one sync, not one per item.
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        for n in 0..3 {
            ltm(&store, &format!("memory {n}"));
        }
        let before = synced_commits();
        assert_eq!(push(&store).upserted, 3);
        assert_eq!(stub.requests().len(), 1);
        assert_eq!(synced_commits() - before, 1);

        // A refused request resent item by item: one sync per request.
        let stub = StubServer::start_with(|req| {
            if items(req).len() > 1 {
                (413, String::new())
            } else {
                accept(req)
            }
        });
        let store = hub_store(&stub.url);
        for n in 0..3 {
            ltm(&store, &format!("memory {n}"));
        }
        let before = synced_commits();
        assert_eq!(push(&store).upserted, 3);
        assert_eq!(stub.requests().len(), 4);
        assert_eq!(synced_commits() - before, 4);

        // Nothing to send: nothing to sync.
        let before = synced_commits();
        push(&store);
        assert_eq!(synced_commits(), before);
    }

    /// The order: the marks are committed, that commit is synced and the
    /// connection is back at its earlier `synchronous` setting, and only
    /// then does the request leave. The stub is the hub's side of that
    /// order: when a request arrives, another connection to the database
    /// file must already see `?` for every id the request can change, and
    /// exactly one sync per request so far must be complete.
    #[test]
    fn the_marks_are_committed_and_synced_before_each_request_arrives() {
        const NORMAL: i64 = 1;
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("memories.db");
        let syncs: Arc<Mutex<Vec<i64>>> = Arc::new(Mutex::new(Vec::new()));
        let syncs_in_stub = Arc::clone(&syncs);
        // Per request: the syncs complete on arrival, and `hub_sent` as
        // another connection reads it for each id the request touches.
        type Seen = Vec<(Vec<i64>, Vec<(String, Option<String>)>)>;
        let seen: Arc<Mutex<Seen>> = Arc::new(Mutex::new(Vec::new()));
        let seen_in_stub = Arc::clone(&seen);
        let stub = StubServer::start_with(move |req| {
            let other = SqliteStore::new(&db, "test-model", 3072).unwrap();
            let mut touched = Vec::new();
            for item in items(req) {
                let mut ids = vec![item["origin_id"].as_str().unwrap().to_string()];
                for replaced in item["supersedes"].as_array().into_iter().flatten() {
                    ids.push(replaced.as_str().unwrap().to_string());
                }
                for id in ids {
                    let state = sent(&other, &id);
                    touched.push((id, state));
                }
            }
            let complete = syncs_in_stub.lock().unwrap().clone();
            seen_in_stub.lock().unwrap().push((complete, touched));
            accept(req)
        });
        let store = file_store(&dir, &stub.url);
        let edited = ltm(&store, "held, then edited");
        let old = ltm(&store, "held, then replaced");
        assert_eq!(push(&store).upserted, 2);
        seen.lock().unwrap().clear();
        set_content(&store, &edited, "edited");
        let new = stm(&store, "replaces a held memory");
        store.mark_superseded(&old, &new).unwrap();
        // Two more, too large to share a request with anything.
        let big = [
            ltm(&store, &"f".repeat(300 * 1024)),
            ltm(&store, &"s".repeat(300 * 1024)),
        ];
        let synchronous = || -> i64 {
            store
                .conn()
                .query_row("PRAGMA synchronous", [], |r| r.get(0))
                .unwrap()
        };
        assert_eq!(synchronous(), NORMAL, "what the store sets");

        state::SYNC_LOG.with(|log| *log.borrow_mut() = Some(Arc::clone(&syncs)));
        let report = push(&store);
        state::SYNC_LOG.with(|log| *log.borrow_mut() = None);
        assert_eq!((report.result, report.upserted), ("ok", 4));
        assert_eq!(synchronous(), NORMAL);

        let seen = seen.lock().unwrap().clone();
        assert!(seen.len() >= 2, "several requests: {}", seen.len());
        let mut touched_ids = Vec::new();
        for (n, (complete, touched)) in seen.iter().enumerate() {
            assert_eq!(
                complete.len(),
                n + 1,
                "request {n}: one sync per request, complete before it arrives"
            );
            assert!(
                complete.iter().all(|setting| *setting == NORMAL),
                "request {n}: the connection was back at its earlier setting: {complete:?}"
            );
            assert!(!touched.is_empty());
            for (id, state) in touched {
                assert_eq!(
                    state.as_deref(),
                    Some(outbox::MAYBE_HASH),
                    "request {n}: the mark is visible to another connection"
                );
                touched_ids.push(id.clone());
            }
        }
        for id in [&edited, &old, &new, &big[0], &big[1]] {
            assert!(touched_ids.contains(id), "every id was checked");
        }
        assert_eq!(
            syncs.lock().unwrap().len(),
            seen.len(),
            "none after the last"
        );
    }

    /// The `keep` rule of the last look. Two queued items touch one id, and
    /// the one whose draw wrote that id's mark is dropped while the other
    /// is sent: the mark must stay, because the request that leaves can
    /// change the hub's copy of that id. The stub answers nothing, so the
    /// mark is still there to be seen afterwards.
    #[test]
    fn a_mark_shared_with_an_item_that_is_sent_stays_when_its_own_item_is_dropped() {
        for two_survivors in [false, true] {
            let silent = Arc::new(Mutex::new(false));
            let silent_in_stub = Arc::clone(&silent);
            let stub = StubServer::start_with(move |req| {
                if *silent_in_stub.lock().unwrap() {
                    (200, r#"{"protocol":1,"results":[]}"#.to_string())
                } else {
                    accept(req)
                }
            });
            let store = hub_store(&stub.url);
            let old = ltm(&store, "old");
            assert_eq!(push(&store).upserted, 1);
            let old_hash = sent(&store, &old).unwrap();
            let first = stm(&store, "the survivor that is dropped");
            // The other item that touches `old`: a second survivor that
            // lists it too, or `old`'s own upsert (it is live and edited,
            // and `first` is noted as replacing it all the same).
            let other = if two_survivors {
                store.mark_superseded(&old, &first).unwrap();
                let second = stm(&store, "another survivor of the same memory");
                outbox::note_superseded(store.conn(), &old, &second);
                second
            } else {
                set_content(&store, &old, "old, edited");
                outbox::note_superseded(store.conn(), &old, &first);
                old.clone()
            };
            *silent.lock().unwrap() = true;
            let entry = |id: &str| outbox::pending_entry(&store, id).unwrap().unwrap();

            with_pusher(&store, |pusher| {
                // The dropped item is resolved first: its draw is the one
                // that changes `old` from its hash to `?`.
                assert!(pusher.look(entry(&first), false).unwrap().is_none());
                assert_eq!(
                    pusher.batch[0].marks,
                    [
                        Mark {
                            memory_id: first.clone(),
                            previous: None
                        },
                        Mark {
                            memory_id: old.clone(),
                            previous: Some(old_hash.clone())
                        },
                    ]
                );
                assert!(pusher.look(entry(&other), false).unwrap().is_none());
                assert_eq!(pusher.batch.len(), 2);
                assert!(
                    pusher.batch[1].marks.iter().all(|m| m.memory_id != old),
                    "the second draw found `old` marked already"
                );
                assert!(pusher.batch[1].touches().any(|id| id == old));

                set_content(&store, &first, "edited: its item is dropped");
                pusher.flush().unwrap();
            });

            let went_out = items(stub.requests().last().unwrap());
            assert_eq!(went_out.len(), 1, "two survivors: {two_survivors}");
            assert_eq!(went_out[0]["origin_id"], other.as_str());
            assert_eq!(sent(&store, &first), None, "its own mark is taken back");
            assert_eq!(
                sent(&store, &old).as_deref(),
                Some(outbox::MAYBE_HASH),
                "two survivors: {two_survivors}: the request that left can remove it"
            );
        }
    }

    /// Makes `id`'s entry one that cannot be resolved: a column of its
    /// memory row that is read as text holds a BLOB.
    fn damage_row(store: &SqliteStore, id: &str) {
        store
            .conn()
            .execute(
                "UPDATE memories SET created_at = x'00ff' WHERE id = ?1",
                rusqlite::params![id],
            )
            .unwrap();
    }

    /// The other place a push gives up with items queued: the walk itself
    /// fails (here: an entry that cannot be resolved cannot be moved to the
    /// tail either). `run` takes the marks of what was queued back.
    #[test]
    fn a_walk_that_fails_with_items_queued_puts_their_marks_back() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let before = queued_over_every_state(&store);
        let broken = ltm(&store, "its row is damaged");
        damage_row(&store, &broken);
        assert_eq!(outbox_ids(&store).last(), Some(&broken), "met last");
        store
            .conn()
            .execute_batch(&format!(
                "CREATE TRIGGER test_refuse_reseq BEFORE UPDATE OF seq ON hub_outbox
                 WHEN old.memory_id = '{broken}'
                 BEGIN SELECT RAISE(ABORT, 'refused'); END"
            ))
            .unwrap();
        let requests = stub.requests().len();

        // Seen from inside: items are queued and marked when the walk fails.
        with_pusher(&store, |pusher| {
            assert!(pusher.walk(PAGE_SIZE).is_err());
            assert_eq!(pusher.batch.len(), 4, "queued when the walk failed");
            for (id, _) in &before {
                assert!(maybe(&store, id), "drawn: the hub may hold it");
            }
            let unsent = std::mem::take(&mut pusher.batch);
            pusher.abandon(&unsent).unwrap();
        });
        for (id, state) in &before {
            assert_eq!(&sent(&store, id), state, "as before the draw");
        }

        // And the push as a whole.
        let failed = run_push_with(&store, &config(), PushOptions::default(), settings());
        assert!(failed.is_err());
        assert_eq!(stub.requests().len(), requests, "nothing was sent");
        for (id, state) in &before {
            assert_eq!(&sent(&store, id), state, "as before the draw");
        }
        assert_eq!(sent(&store, &broken), None);
        assert_eq!(last_result(&store).as_deref(), Some("error"));
    }

    /// Ids in every state `hub_sent` can be in before a draw, each with an
    /// item queued for it: a held memory edited since, a new memory, a
    /// memory whose withdrawal was acknowledged and that is live again
    /// (tombstone), and a held memory replaced by a new one. Returns
    /// `(id, hub_sent before the draw)` for each id a draw touches.
    fn queued_over_every_state(store: &SqliteStore) -> Vec<(String, Option<String>)> {
        let edited = ltm(store, "held, then edited");
        let replaced = ltm(store, "held, then replaced");
        let back = ltm(store, "withdrawn, then live again");
        assert_eq!(push(store).upserted, 3);
        store
            .conn()
            .execute(
                "UPDATE memories SET status = 'deprecated' WHERE id = ?1",
                rusqlite::params![back],
            )
            .unwrap();
        assert_eq!(push(store).withdrawn, 1);
        store
            .conn()
            .execute(
                "UPDATE memories SET status = 'active' WHERE id = ?1",
                rusqlite::params![back],
            )
            .unwrap();
        set_content(store, &edited, "edited");
        let survivor = stm(store, "replaces a held memory");
        store.mark_superseded(&replaced, &survivor).unwrap();
        let new = ltm(store, "never sent");
        let before: Vec<(String, Option<String>)> = [edited, replaced, back, survivor, new]
            .into_iter()
            .map(|id| {
                let state = sent(store, &id);
                (id, state)
            })
            .collect();
        let states: Vec<Option<&str>> = before.iter().map(|(_, s)| s.as_deref()).collect();
        assert!(matches!(
            states[..],
            [Some(a), Some(b), Some(""), None, None] if a.len() == 64 && b.len() == 64
        ));
        before
    }

    /// With no resolved item ever waiting behind a request, a push cannot
    /// be stopped by the hub while a request is still queued; so this
    /// drives the pusher directly.
    #[test]
    fn a_push_that_stops_with_items_queued_puts_their_marks_back() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let before = queued_over_every_state(&store);
        let requests = stub.requests().len();
        with_pusher(&store, |pusher| {
            for p in outbox::pending(&store, 10_000).unwrap() {
                pusher.look(p, false).unwrap();
            }
            assert_eq!(pusher.batch.len(), 4, "the replaced id waits");
            for (id, _) in &before {
                assert!(maybe(&store, id), "drawn: the hub may hold it");
            }
            pusher.stopped = Some("unauthorized");
            pusher.flush().unwrap();
            assert!(pusher.batch.is_empty());
        });
        assert_eq!(stub.requests().len(), requests, "nothing was sent");
        for (id, state) in &before {
            assert_eq!(&sent(&store, id), state, "as before the draw");
        }
    }

    #[test]
    fn a_push_that_fails_locally_with_items_queued_puts_their_marks_back() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let before = queued_over_every_state(&store);
        let requests = stub.requests().len();
        with_pusher(&store, |pusher| {
            for p in outbox::pending(&store, 10_000).unwrap() {
                pusher.look(p, false).unwrap();
            }
            // The last look before sending cannot read the outbox.
            store
                .conn()
                .execute_batch("ALTER TABLE hub_outbox RENAME TO hub_outbox_gone")
                .unwrap();
            assert!(pusher.flush().is_err());
        });
        assert_eq!(stub.requests().len(), requests, "nothing was sent");
        for (id, state) in &before {
            assert_eq!(&sent(&store, id), state, "as before the draw");
        }
    }

    #[test]
    fn an_item_that_was_sent_keeps_its_mark_when_the_push_stops() {
        let stub = StubServer::start_with(|_| (401, String::new()));
        let store = hub_store(&stub.url);
        let first = ltm(&store, &"f".repeat(300 * 1024));
        let second = ltm(&store, &"s".repeat(300 * 1024));
        let report = push(&store);
        assert_eq!(report.result, "unauthorized");
        assert_eq!(stub.requests().len(), 1);
        assert!(maybe(&store, &first), "it was on the wire");
        assert_eq!(sent(&store, &second), None, "it never left");
        assert_eq!(outbox_ids(&store), [first, second]);
    }

    // ── dry run ─────────────────────────────────────────────────────────

    #[test]
    fn a_dry_run_counts_and_changes_nothing() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let gone = ltm(&store, "sent, then deleted");
        let forgotten = ltm(&store, "sent, then forgotten");
        let edited = ltm(&store, "sent, then edited");
        assert_eq!(push(&store).upserted, 3);
        store.delete(&gone).unwrap();
        store.delete_forgetting(&forgotten).unwrap();
        set_content(&store, &edited, "edited");
        ltm(&store, "new");
        // Resolves to nothing; a real push would drop its row.
        stm(&store, "short term");
        let requests_before = stub.requests().len();
        let before = hub_tables(&store);
        let rev_before = state::get(store.conn(), state::KEY_REV).unwrap();

        let opts = PushOptions {
            dry_run: true,
            max_items: None,
        };
        let report = run_push_with(&store, &config(), opts, settings()).unwrap();
        assert_eq!(report.result, "dry_run");
        assert_eq!(
            (report.upserted, report.withdrawn, report.forgotten),
            (2, 1, 1)
        );
        assert_eq!(
            (report.unchanged, report.rejected, report.deferred),
            (0, 0, 0)
        );
        assert_eq!(report.remaining, 5);
        assert_eq!(hub_tables(&store), before, "no table changed");
        assert_eq!(
            state::get(store.conn(), state::KEY_REV).unwrap(),
            rev_before
        );
        assert_eq!(stub.requests().len(), requests_before, "nothing was sent");

        let limited = PushOptions {
            dry_run: true,
            max_items: Some(3),
        };
        let report = run_push_with(&store, &config(), limited, settings()).unwrap();
        assert_eq!(report.upserted + report.withdrawn + report.forgotten, 3);
        assert_eq!(hub_tables(&store), before);
    }

    #[test]
    fn a_dry_run_counts_deferred_rows() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let (_old, _new, _extra) = superseded_setup(&store);
        let before = hub_tables(&store);
        let opts = PushOptions {
            dry_run: true,
            max_items: None,
        };
        let report = run_push_with(&store, &config(), opts, settings()).unwrap();
        assert_eq!(report.result, "dry_run");
        assert_eq!(
            (report.upserted, report.deferred, report.remaining),
            (2, 1, 3)
        );
        assert_eq!(hub_tables(&store), before);
    }

    // ── an answer that never came ───────────────────────────────────────

    /// Ways a request reaches the hub while the device learns nothing.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Lost {
        /// The hub answers after the client gave up.
        Timeout,
        /// 2xx with a body that is not an answer.
        Garbage,
        /// The item is not in the results.
        Missing,
        /// A status the item's op cannot have.
        WrongStatus,
        /// An answer echoing another `rev`.
        OtherRev,
    }

    const LOST: [Lost; 5] = [
        Lost::Timeout,
        Lost::Garbage,
        Lost::Missing,
        Lost::WrongStatus,
        Lost::OtherRev,
    ];

    /// A stub that loses the answer in the given way while `losing` is set
    /// and accepts everything otherwise.
    fn losing_stub(shape: Lost) -> (StubServer, Arc<Mutex<bool>>) {
        let losing = Arc::new(Mutex::new(false));
        let losing_in_stub = Arc::clone(&losing);
        let stub = StubServer::start_with(move |req| {
            if !*losing_in_stub.lock().unwrap() {
                return accept(req);
            }
            match shape {
                Lost::Timeout => {
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    accept(req)
                }
                Lost::Garbage => (200, "<html>gateway</html>".to_string()),
                Lost::Missing => (200, r#"{"protocol":1,"results":[]}"#.to_string()),
                Lost::WrongStatus => answer(req, |item| {
                    Some(if item["op"] == "upsert" {
                        "removed"
                    } else {
                        "stored"
                    })
                }),
                Lost::OtherRev => {
                    let results: Vec<Value> = items(req)
                        .iter()
                        .map(|item| {
                            json!({
                                "origin_id": item["origin_id"],
                                "status": "stored",
                                "rev": item["rev"].as_u64().unwrap() + 1,
                            })
                        })
                        .collect();
                    (200, json!({"protocol": 1, "results": results}).to_string())
                }
            }
        });
        (stub, losing)
    }

    /// One push whose answers are lost. Returns the items the stub received
    /// in it: one request, and a second one when an upsert that names ids
    /// in `supersedes` went unanswered without stopping the push (each of
    /// those ids then sends a withdraw of its own).
    fn lost_push(
        store: &SqliteStore,
        stub: &StubServer,
        losing: &Arc<Mutex<bool>>,
        shape: Lost,
    ) -> Vec<Value> {
        let before = stub.requests().len();
        *losing.lock().unwrap() = true;
        // Only the timeout shape needs a short one; under load any other
        // shape must not time out before the stub has the request.
        let transport = if shape == Lost::Timeout {
            Transport {
                timeout: std::time::Duration::from_millis(150),
                ..Transport::for_test()
            }
        } else {
            Transport::for_test()
        };
        let quick = Settings {
            transport,
            ..settings()
        };
        let report = run_push_with(store, &config(), PushOptions::default(), quick).unwrap();
        assert_eq!(
            (report.upserted, report.withdrawn, report.forgotten),
            (0, 0, 0),
            "{shape:?}: nothing was acknowledged"
        );
        *losing.lock().unwrap() = false;
        if shape == Lost::Timeout {
            // Let the stub finish its late answer: it serves one request
            // at a time.
            std::thread::sleep(std::time::Duration::from_millis(450));
        }
        let seen = stub.requests();
        assert!(seen.len() > before, "{shape:?}: the hub got the request");
        seen[before..].iter().flat_map(items).collect()
    }

    /// The items of every request after the first `skip` ones.
    fn items_after(stub: &StubServer, skip: usize) -> Vec<Value> {
        stub.requests()[skip..].iter().flat_map(items).collect()
    }

    fn rev_of(item: &Value) -> u64 {
        item["rev"].as_u64().unwrap()
    }

    /// A long-term memory whose first upsert reached the hub unanswered.
    /// Returns the store, the stub, the id and the `rev` of the lost upsert.
    fn unanswered_upsert(shape: Lost) -> (SqliteStore, StubServer, String, u64) {
        let (stub, losing) = losing_stub(shape);
        let store = hub_store(&stub.url);
        let m = ltm(&store, "sent, never acknowledged");
        let lost = lost_push(&store, &stub, &losing, shape);
        assert_eq!(lost.len(), 1, "{shape:?}");
        assert_eq!(
            (lost[0]["op"].as_str(), lost[0]["origin_id"].as_str()),
            (Some("upsert"), Some(m.as_str()))
        );
        assert_eq!(
            sent(&store, &m).as_deref(),
            Some(outbox::MAYBE_HASH),
            "{shape:?}: the hub may hold it"
        );
        assert_eq!(outbox_ids(&store), [m.clone()], "{shape:?}");
        let rev = rev_of(&lost[0]);
        (store, stub, m, rev)
    }

    #[test]
    fn a_memory_forgotten_after_a_lost_answer_is_forgotten_at_the_hub() {
        for shape in LOST {
            let (store, stub, m, lost_rev) = unanswered_upsert(shape);
            store.delete_forgetting(&m).unwrap();
            let report = push(&store);
            assert_eq!((report.result, report.forgotten), ("ok", 1), "{shape:?}");
            let now = items_after(&stub, 1);
            assert_eq!(now.len(), 1, "{shape:?}: {now:?}");
            assert_eq!(now[0]["op"], "forget", "{shape:?}");
            assert_eq!(now[0]["origin_id"], m.as_str());
            assert!(rev_of(&now[0]) > lost_rev, "{shape:?}");
            assert_eq!(sent(&store, &m), None);
            assert!(outbox_ids(&store).is_empty());
        }
    }

    #[test]
    fn a_memory_deleted_after_a_lost_answer_is_withdrawn() {
        for shape in LOST {
            let (store, stub, m, lost_rev) = unanswered_upsert(shape);
            store.delete(&m).unwrap();
            let report = push(&store);
            assert_eq!((report.result, report.withdrawn), ("ok", 1), "{shape:?}");
            let now = items_after(&stub, 1);
            assert_eq!(now.len(), 1, "{shape:?}: {now:?}");
            assert_eq!(now[0]["op"], "withdraw", "{shape:?}");
            assert_eq!(now[0]["origin_id"], m.as_str());
            assert!(rev_of(&now[0]) > lost_rev, "{shape:?}");
            assert_eq!(sent(&store, &m), None);
            assert!(outbox_ids(&store).is_empty());
        }
    }

    #[test]
    fn a_memory_superseded_after_a_lost_answer_is_listed_by_its_successor() {
        for shape in LOST {
            let (store, stub, m, lost_rev) = unanswered_upsert(shape);
            let n = stm(&store, "the successor");
            store.mark_superseded(&m, &n).unwrap();
            let report = push(&store);
            assert_eq!(report.result, "ok", "{shape:?}");
            let now = items_after(&stub, 1);
            let upsert = now
                .iter()
                .find(|i| i["op"] == "upsert")
                .unwrap_or_else(|| panic!("{shape:?}: no upsert in {now:?}"));
            assert_eq!(upsert["origin_id"], n.as_str(), "{shape:?}");
            assert_eq!(upsert["supersedes"], json!([m]), "{shape:?}");
            // The lost upsert may still arrive: the old id also gets an
            // item of its own, with a `rev` above the lost one.
            let own: Vec<&Value> = now
                .iter()
                .filter(|i| i["origin_id"] == m.as_str())
                .collect();
            assert_eq!(own.len(), 1, "{shape:?}: {now:?}");
            assert_eq!(own[0]["op"], "withdraw", "{shape:?}");
            assert!(rev_of(own[0]) > lost_rev, "{shape:?}");
            assert_eq!(now.len(), 2, "{shape:?}: {now:?}");
            assert!(held(&store, &n), "{shape:?}");
            assert_eq!(sent(&store, &m).as_deref(), Some(""), "{shape:?}");
            assert!(outbox_ids(&store).is_empty(), "{shape:?}");
        }
    }

    #[test]
    fn an_unchanged_memory_is_sent_again_after_a_lost_answer() {
        for shape in LOST {
            let (store, stub, m, lost_rev) = unanswered_upsert(shape);
            if shape == Lost::Timeout {
                // An item that got no answer in time alone is left out of
                // the next push, and sent by the one after.
                let left_out = push(&store);
                assert_eq!((left_out.upserted, left_out.remaining), (0, 1));
            }
            let report = push(&store);
            assert_eq!((report.result, report.upserted), ("ok", 1), "{shape:?}");
            let now = items_after(&stub, 1);
            assert_eq!(now.len(), 1, "{shape:?}: {now:?}");
            assert_eq!(now[0]["op"], "upsert", "{shape:?}");
            assert_eq!(now[0]["origin_id"], m.as_str());
            assert!(rev_of(&now[0]) > lost_rev, "{shape:?}");
            assert!(held(&store, &m), "{shape:?}");
            assert_eq!(
                sent(&store, &m).as_deref(),
                now[0]["content_hash"].as_str(),
                "{shape:?}: settled to the real hash"
            );
            assert!(outbox_ids(&store).is_empty());
        }
    }

    #[test]
    fn a_lost_upsert_that_replaced_another_gets_a_higher_rev_when_it_is_undone() {
        for shape in LOST {
            let (stub, losing) = losing_stub(shape);
            let store = hub_store(&stub.url);
            let m = ltm(&store, "held, then replaced");
            assert_eq!(push(&store).upserted, 1);
            let m_hash = sent(&store, &m).unwrap();
            let n = stm(&store, "the replacement");
            store.mark_superseded(&m, &n).unwrap();

            let lost = lost_push(&store, &stub, &losing, shape);
            let requests_before = stub.requests().len();
            assert_eq!(lost[0]["origin_id"], n.as_str());
            assert_eq!(lost[0]["supersedes"], json!([m]));
            // Where the push went on, the replaced id sent a withdraw of
            // its own, and that went unanswered too.
            assert!(lost.len() <= 2, "{shape:?}: {lost:?}");
            if let Some(own) = lost.get(1) {
                assert_eq!(
                    (&own["op"], &own["origin_id"]),
                    (&json!("withdraw"), &json!(m))
                );
            }
            let lost_rev = rev_of(&lost[0]);
            assert_eq!(sent(&store, &n).as_deref(), Some(outbox::MAYBE_HASH));
            assert_ne!(m_hash, outbox::MAYBE_HASH);
            assert!(
                maybe(&store, &m),
                "{shape:?}: the lost request may have dropped it at the hub"
            );

            // The replacement is deleted, the old memory is live again.
            store.delete(&n).unwrap();
            assert!(store.get(&m).unwrap().superseded_by.is_none());
            let report = push(&store);
            assert_eq!(report.result, "ok", "{shape:?}");
            let now = items_after(&stub, requests_before);
            let for_n: Vec<&Value> = now
                .iter()
                .filter(|i| i["origin_id"] == n.as_str())
                .collect();
            assert_eq!(for_n.len(), 1, "{shape:?}: {now:?}");
            assert_eq!(for_n[0]["op"], "withdraw", "{shape:?}");
            assert!(rev_of(for_n[0]) > lost_rev, "{shape:?}");
            let for_m: Vec<&Value> = now
                .iter()
                .filter(|i| i["origin_id"] == m.as_str())
                .collect();
            assert_eq!(for_m.len(), 1, "{shape:?}: {now:?}");
            assert_eq!(for_m[0]["op"], "upsert", "{shape:?}");
            assert!(rev_of(for_m[0]) > lost_rev, "{shape:?}");
            assert!(held(&store, &m), "{shape:?}");
            assert_eq!(sent(&store, &n), None, "{shape:?}");
            assert!(outbox_ids(&store).is_empty(), "{shape:?}");
        }
    }

    /// The lost request named another id in `supersedes`: the hub may have
    /// dropped that id. If the memory is live again it has to be sent
    /// again, whatever became of the successor.
    #[test]
    fn a_memory_a_lost_upsert_replaced_is_sent_again_when_its_successor_is_forgotten() {
        for shape in LOST {
            for one_item_per_push in [false, true] {
                let (stub, losing) = losing_stub(shape);
                let store = hub_store(&stub.url);
                let m = ltm(&store, "held, replaced by a request whose answer was lost");
                assert_eq!(push(&store).upserted, 1);
                let n = stm(&store, "the replacement, forgotten later");
                store.mark_superseded(&m, &n).unwrap();
                let lost = lost_push(&store, &stub, &losing, shape);
                assert_eq!(lost[0]["supersedes"], json!([m]), "{shape:?}");
                let requests_before = stub.requests().len();

                store.delete_forgetting(&n).unwrap();
                assert!(store.get(&m).unwrap().superseded_by.is_none());
                if one_item_per_push {
                    // The forget settles before the old memory is looked at.
                    for _ in 0..3 {
                        assert_eq!(push_limited(&store, 1).result, "ok");
                    }
                } else {
                    assert_eq!(push(&store).result, "ok");
                }
                let now = items_after(&stub, requests_before);
                let kinds: Vec<(&str, &str)> = now
                    .iter()
                    .map(|i| (i["op"].as_str().unwrap(), i["origin_id"].as_str().unwrap()))
                    .collect();
                assert!(
                    kinds.contains(&("forget", n.as_str())),
                    "{shape:?}/{one_item_per_push}: {kinds:?}"
                );
                assert!(
                    kinds.contains(&("upsert", m.as_str())),
                    "{shape:?}/{one_item_per_push}: the hub may have dropped it: {kinds:?}"
                );
                assert!(held(&store, &m));
                assert_eq!(sent(&store, &n), None);
                assert!(outbox_ids(&store).is_empty());
            }
        }
    }

    /// A withdraw whose answer was lost may have been applied. If the
    /// memory is live again afterwards it has to be sent again.
    #[test]
    fn a_memory_whose_withdraw_was_lost_is_sent_again_when_it_is_live_again() {
        for shape in LOST {
            let (stub, losing) = losing_stub(shape);
            let store = hub_store(&stub.url);
            let m = ltm(&store, "held, withdrawn, then live again");
            assert_eq!(push(&store).upserted, 1);
            let set_status = |status: &str| {
                store
                    .conn()
                    .execute(
                        "UPDATE memories SET status = ?2 WHERE id = ?1",
                        rusqlite::params![m, status],
                    )
                    .unwrap();
            };
            set_status("deprecated");
            let lost = lost_push(&store, &stub, &losing, shape);
            assert_eq!(lost[0]["op"], "withdraw", "{shape:?}");
            if shape == Lost::Timeout {
                // An item that got no answer in time alone is left out of
                // the next push.
                let left_out = push(&store);
                assert_eq!((left_out.withdrawn, left_out.remaining), (0, 1));
                assert_eq!(stub.requests().len(), 2, "nothing was sent");
            }
            // Still not live: the withdraw is simply sent again.
            let again = lost_push(&store, &stub, &losing, shape);
            assert_eq!(again[0]["op"], "withdraw", "{shape:?}");
            assert!(rev_of(&again[0]) > rev_of(&lost[0]));

            set_status("active");
            let report = push(&store);
            assert_eq!((report.result, report.upserted), ("ok", 1), "{shape:?}");
            let now = items_after(&stub, 3);
            assert_eq!(now.len(), 1, "{shape:?}: {now:?}");
            assert_eq!(now[0]["op"], "upsert");
            assert!(rev_of(&now[0]) > rev_of(&again[0]));
            assert!(held(&store, &m));
        }
    }

    #[test]
    fn an_unanswered_withdraw_or_forget_keeps_what_the_hub_holds() {
        for shape in LOST {
            let (stub, losing) = losing_stub(shape);
            let store = hub_store(&stub.url);
            let deleted = ltm(&store, "to delete");
            let forgotten = ltm(&store, "to forget");
            assert_eq!(push(&store).upserted, 2);
            let hashes = [sent(&store, &deleted), sent(&store, &forgotten)];
            store.delete(&deleted).unwrap();
            store.delete_forgetting(&forgotten).unwrap();

            let lost = lost_push(&store, &stub, &losing, shape);
            assert_eq!(lost.len(), 2, "{shape:?}");
            assert_eq!(
                [sent(&store, &deleted), sent(&store, &forgotten)],
                hashes,
                "{shape:?}: still recorded as held"
            );
            let report = push(&store);
            assert_eq!(
                (report.withdrawn, report.forgotten),
                (1, 1),
                "{shape:?}: both are sent again"
            );
            let again = items_after(&stub, 2);
            for item in &again {
                let before = lost
                    .iter()
                    .find(|i| i["origin_id"] == item["origin_id"])
                    .unwrap();
                assert_eq!(item["op"], before["op"], "{shape:?}");
                assert!(rev_of(item) > rev_of(before), "{shape:?}");
            }
            assert_eq!(sent_rows(&store), 0);
            assert!(outbox_ids(&store).is_empty());
        }
    }

    #[test]
    fn a_dry_run_does_not_record_that_the_hub_may_hold_anything() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let id = ltm(&store, "only looked at");
        let opts = PushOptions {
            dry_run: true,
            max_items: None,
        };
        let report = run_push_with(&store, &config(), opts, settings()).unwrap();
        assert_eq!((report.result, report.upserted), ("dry_run", 1));
        assert_eq!(sent(&store, &id), None);
        assert_eq!(sent_rows(&store), 0);
    }

    // ── rev after a restore, and `stale` ────────────────────────────────

    #[test]
    fn a_restored_backup_draws_revs_above_those_used_after_it_was_taken() {
        let stub = accepting_stub();
        let dir = tempfile::tempdir().unwrap();
        let store = file_store(&dir, &stub.url);
        let kept = ltm(&store, "in the backup, forgotten after the restore");
        let edited = ltm(&store, "edited after the backup");
        assert_eq!(push(&store).upserted, 2);

        // The backup, as a consistent copy at another path.
        let copy_dir = tempfile::tempdir().unwrap();
        let copy_path = copy_dir.path().join("memories.db");
        store
            .conn()
            .execute(
                "VACUUM INTO ?1",
                rusqlite::params![copy_path.to_str().unwrap()],
            )
            .unwrap();

        // The original goes on and uses ten more revs.
        for n in 0..10 {
            set_content(&store, &edited, &format!("edit number {n}"));
            assert_eq!(push(&store).upserted, 1);
        }
        let used: u64 = all_items(&stub).iter().map(rev_of).max().unwrap();
        // Draws can run ahead of the clock by one per draw; let it pass.
        std::thread::sleep(std::time::Duration::from_millis(50));

        let copy = SqliteStore::new(&copy_path, "test-model", 3072).unwrap();
        let canonical = std::fs::canonicalize(&copy_path).unwrap();
        state::set(copy.conn(), state::KEY_DB_PATH, canonical.to_str().unwrap()).unwrap();
        assert!(held(&copy, &kept));
        copy.delete_forgetting(&kept).unwrap();
        let before = stub.requests().len();
        let report = push(&copy);
        assert_eq!((report.result, report.forgotten), ("ok", 1));
        let forget: Vec<Value> = items_after(&stub, before)
            .into_iter()
            .filter(|i| i["op"] == "forget")
            .collect();
        assert_eq!(forget.len(), 1);
        assert_eq!(forget[0]["origin_id"], kept.as_str());
        assert!(
            rev_of(&forget[0]) > used,
            "the restored copy drew {} although {used} was already used",
            rev_of(&forget[0])
        );
    }

    /// The `rev` the stale stub says it has: an hour ahead of this
    /// machine's clock, as after an upload from a copy of the database
    /// whose clock ran ahead.
    fn hub_rev() -> u64 {
        static REV: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *REV.get_or_init(|| state::now_ms() + 3_600_000)
    }

    /// Answers `stale` with the hub's own `rev` to every item whose `rev`
    /// is not above it, and accepts the others.
    fn stale_stub() -> StubServer {
        StubServer::start_with(|req| {
            let results: Vec<Value> = items(req)
                .iter()
                .map(|item| {
                    if rev_of(item) > hub_rev() {
                        let status = if item["op"] == "upsert" {
                            "stored"
                        } else {
                            "removed"
                        };
                        json!({"origin_id": item["origin_id"], "status": status, "rev": item["rev"]})
                    } else {
                        json!({"origin_id": item["origin_id"], "status": "stale", "rev": hub_rev()})
                    }
                })
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        })
    }

    #[test]
    fn a_stale_answer_raises_the_counter_and_the_item_is_sent_again() {
        let stub = stale_stub();
        let store = hub_store(&stub.url);
        let upserted = ltm(&store, "the hub says it has something newer");
        let forgotten = "forgotten-id-the-hub-holds";
        store
            .conn()
            .execute(
                "INSERT INTO hub_sent (memory_id, content_hash, sent_at) VALUES (?1, 'h', 't')",
                rusqlite::params![forgotten],
            )
            .unwrap();
        outbox::note_forgotten(store.conn(), forgotten).unwrap();
        let later = ltm(&store, "queued behind them");
        let seqs = [
            seq_of(&store, &upserted).unwrap(),
            seq_of(&store, forgotten).unwrap(),
        ];
        let top = seq_of(&store, &later).unwrap();

        let report = push(&store);
        assert_eq!(report.result, "not_accepted", "stale is not success");
        assert_eq!(last_result(&store).as_deref(), Some("not_accepted"));
        assert_eq!(
            (report.upserted, report.forgotten, report.rejected),
            (0, 0, 0)
        );
        assert_eq!((report.stale, report.remaining), (3, 3));
        let first = all_items(&stub);
        assert!(first.iter().all(|i| rev_of(i) < hub_rev()));
        // Still pending, behind everything that was there.
        assert!(seq_of(&store, &upserted).unwrap() > seqs[0].max(top));
        assert!(seq_of(&store, forgotten).unwrap() > seqs[1].max(top));
        assert!(maybe(&store, &upserted));
        assert_eq!(sent(&store, forgotten).as_deref(), Some("h"));
        let counter: u64 = state::get(store.conn(), state::KEY_REV)
            .unwrap()
            .unwrap()
            .parse()
            .unwrap();
        assert!(counter >= hub_rev(), "{counter}");

        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!((report.upserted, report.forgotten), (2, 1));
        let second = items_after(&stub, 1);
        assert_eq!(second.len(), 3);
        assert!(second.iter().all(|i| rev_of(i) > hub_rev()), "{second:?}");
        assert!(held(&store, &upserted) && held(&store, &later));
        assert_eq!(sent(&store, forgotten), None);
        assert!(outbox_ids(&store).is_empty());
    }

    /// A hub that answers `stale` with a `rev` no device can have drawn
    /// does not use the counter up: each answer raises it by a bounded
    /// step, and the push after it still draws.
    #[test]
    fn a_stale_answer_with_an_absurd_rev_raises_the_counter_by_a_bounded_step() {
        let stub = StubServer::start_with(|req| {
            let results: Vec<Value> = items(req)
                .iter()
                .map(|item| {
                    json!({"origin_id": item["origin_id"], "status": "stale", "rev": u64::MAX})
                })
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        });
        let store = hub_store(&stub.url);
        ltm(&store, "never accepted");
        let counter = || -> u64 {
            state::get(store.conn(), state::KEY_REV)
                .unwrap()
                .unwrap()
                .parse()
                .unwrap()
        };
        let mut last = 0;
        for round in 1..=3u64 {
            let report = push(&store);
            assert_eq!((report.result, report.stale), ("not_accepted", 1));
            let now = counter();
            assert!(now > last, "raised");
            assert!(
                now < state::now_ms() + (round + 1) * state::RAISE_HEADROOM,
                "by one bounded step a push: {now}"
            );
            last = now;
        }
        assert_eq!(all_items(&stub).len(), 3);
    }

    // ── a push that achieved nothing ────────────────────────────────────

    #[test]
    fn a_push_in_which_nothing_was_accepted_is_not_accepted() {
        type Handler = fn(&StubRequest) -> (u16, String);
        // An answer with as many results as the request held items and
        // none accepted is `not_accepted`; one with fewer has not
        // answered the whole request and ends the push as `unreachable`.
        let hubs: [(&str, Handler, &str); 5] = [
            (
                "an empty result list",
                |_| (200, r#"{"protocol":1,"results":[]}"#.to_string()),
                "unreachable",
            ),
            (
                "every item rejected",
                |req| answer(req, |_| Some("rejected")),
                "not_accepted",
            ),
            (
                "every item stale",
                |req| answer(req, |_| Some("stale")),
                "not_accepted",
            ),
            (
                "one answer, for another id",
                |_| {
                    let body = json!({"protocol": 1, "results": [
                        {"origin_id": "never-sent", "status": "stored"}]});
                    (200, body.to_string())
                },
                "unreachable",
            ),
            (
                "as many answers as items, for other ids",
                |_| {
                    let body = json!({"protocol": 1, "results": [
                        {"origin_id": "never-sent", "status": "stored"},
                        {"origin_id": "nor-this", "status": "stored"}]});
                    (200, body.to_string())
                },
                "not_accepted",
            ),
        ];
        for (what, handler, result) in hubs {
            let stub = StubServer::start_with(handler);
            let store = hub_store(&stub.url);
            ltm(&store, "one");
            ltm(&store, "two");
            let report = push(&store);
            assert_eq!(report.result, result, "{what}");
            assert_eq!(report.remaining, 2, "{what}");
            assert_eq!(last_result(&store).as_deref(), Some(result), "{what}");
            assert!(!crate::hub::admin::push_succeeded(&report), "{what}");
        }
    }

    #[test]
    fn a_push_with_one_accepted_item_or_with_nothing_to_send_is_ok() {
        // One of two accepted.
        let stub = StubServer::start_with(|req| {
            let first = items(req)[0]["origin_id"].clone();
            answer(req, |item| {
                Some(if item["origin_id"] == first {
                    "unchanged"
                } else {
                    "rejected"
                })
            })
        });
        let store = hub_store(&stub.url);
        ltm(&store, "one");
        ltm(&store, "two");
        let report = push(&store);
        assert_eq!((report.result, report.unchanged), ("ok", 1));

        // Nothing pending, and entries that need no send: no request.
        let stub = StubServer::start_with(|_| (200, r#"{"protocol":1,"results":[]}"#.into()));
        let store = hub_store(&stub.url);
        assert_eq!(push(&store).result, "ok");
        stm(&store, "short term, never sent");
        assert_eq!(push(&store).result, "ok");
        assert!(stub.requests().is_empty());
        assert_eq!(last_result(&store).as_deref(), Some("ok"));
    }

    /// Every queued item is dropped by the last look: nothing was sent, so
    /// there is nothing the hub did not accept.
    #[test]
    fn a_push_whose_items_were_all_dropped_before_sending_is_ok() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let id = ltm(&store, "deleted before it left");
        let sent_any = with_pusher(&store, |pusher| {
            queue_everything(pusher);
            store.delete(&id).unwrap();
            pusher.flush().unwrap();
            pusher.sent_any
        });
        assert!(!sent_any);
        assert!(stub.requests().is_empty());
        assert_eq!(outcome(None, false, &PushReport::new("ok")), "ok");
    }

    #[test]
    fn the_result_word_follows_what_stopped_the_push_then_what_was_accepted() {
        let nothing = PushReport::new("ok");
        let accepted = PushReport {
            withdrawn: 1,
            ..PushReport::new("ok")
        };
        let skipped = PushReport {
            errors: 1,
            ..PushReport::new("ok")
        };
        assert_eq!(outcome(None, false, &nothing), "ok");
        assert_eq!(outcome(None, true, &nothing), "not_accepted");
        assert_eq!(outcome(None, true, &accepted), "ok");
        // What stopped the push says more than that nothing was accepted.
        assert_eq!(
            outcome(Some("unauthorized"), true, &nothing),
            "unauthorized"
        );
        // Nothing accepted outweighs entries skipped locally.
        assert_eq!(outcome(None, true, &skipped), "not_accepted");
        assert_eq!(outcome(None, false, &skipped), "partial");
        let both = PushReport {
            errors: 1,
            ..accepted.clone()
        };
        assert_eq!(outcome(None, true, &both), "partial");
    }

    // ── a wrong endpoint, unanswered rows, local errors ─────────────────

    #[test]
    fn a_status_that_names_no_push_endpoint_stops_the_push_as_protocol() {
        for status in [301, 307, 404, 405] {
            for count in [1usize, 3] {
                let stub = StubServer::start_with(move |_| (status, String::new()));
                let store = hub_store(&stub.url);
                let ids: Vec<String> = (0..count)
                    .map(|n| ltm(&store, &format!("memory {n}")))
                    .collect();
                let seqs: Vec<i64> = ids.iter().map(|id| seq_of(&store, id).unwrap()).collect();
                let report = push(&store);
                assert_eq!(report.result, "protocol", "HTTP {status}, {count} items");
                assert_eq!(
                    (report.rejected, report.unanswered, report.upserted),
                    (0, 0, 0),
                    "HTTP {status}"
                );
                assert_eq!(stub.requests().len(), 1, "HTTP {status}: nothing resent");
                let after: Vec<i64> = ids.iter().map(|id| seq_of(&store, id).unwrap()).collect();
                assert_eq!(after, seqs, "HTTP {status}: no row moved");
                assert_eq!(last_result(&store).as_deref(), Some("protocol"));
                assert!(!crate::hub::admin::push_succeeded(&report));
            }
        }
    }

    #[test]
    fn the_same_refusal_for_the_first_item_alone_stops_the_push_as_protocol() {
        let bad = Arc::new(Mutex::new(None::<String>));
        let bad_in_stub = Arc::clone(&bad);
        let stub = StubServer::start_with(move |req| {
            let sent = items(req);
            match bad_in_stub.lock().unwrap().as_deref() {
                // Everything is refused: this is not about the items.
                None => (400, String::new()),
                Some(bad) if sent.iter().any(|i| i["origin_id"] == bad) => (400, String::new()),
                Some(_) => accept(req),
            }
        });
        let store = hub_store(&stub.url);
        let a = ltm(&store, "first");
        let b = ltm(&store, "second");
        let c = ltm(&store, "third");

        let report = push(&store);
        assert_eq!(report.result, "protocol");
        assert_eq!((report.rejected, report.upserted), (0, 0));
        assert_eq!(report.unanswered, 1, "the item that was sent alone");
        assert_eq!(
            stub.requests().len(),
            2,
            "the batch and its first item; not every item"
        );
        // The item sent alone went to the tail: were it the one bad item,
        // the next push would get past it.
        assert_eq!(outbox_ids(&store), [b.clone(), c.clone(), a.clone()]);
        assert_eq!(last_result(&store).as_deref(), Some("protocol"));

        *bad.lock().unwrap() = Some(a.clone());
        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!((report.upserted, report.rejected), (2, 1));
        assert!(held(&store, &b) && held(&store, &c));
        assert_eq!(outbox_ids(&store), [a]);
    }

    #[test]
    fn an_unanswered_row_moves_to_the_tail_and_does_not_block_the_queue() {
        let skip = Arc::new(Mutex::new(String::new()));
        let skip_in_stub = Arc::clone(&skip);
        let stub = StubServer::start_with(move |req| {
            let skip = skip_in_stub.lock().unwrap().clone();
            answer(req, |item| {
                (item["origin_id"] != skip.as_str()).then_some("stored")
            })
        });
        let store = hub_store(&stub.url);
        let never_answered = ltm(&store, "the hub never answers this one");
        let second = ltm(&store, "second");
        let third = ltm(&store, "third");
        *skip.lock().unwrap() = never_answered.clone();

        // One item per push: the unanswered head must not be all a push
        // ever sends.
        let first = push_limited(&store, 1);
        assert_eq!(
            (first.result, first.upserted, first.unanswered),
            ("unreachable", 0, 1)
        );
        assert_eq!(
            outbox_ids(&store),
            [second.clone(), third.clone(), never_answered.clone()]
        );
        assert_eq!(push_limited(&store, 1).upserted, 1);
        assert_eq!(push_limited(&store, 1).upserted, 1);
        assert!(held(&store, &second) && held(&store, &third));
        assert_eq!(outbox_ids(&store), [never_answered.clone()]);
        assert!(maybe(&store, &never_answered));
    }

    #[test]
    fn an_entry_that_cannot_be_resolved_is_skipped_and_the_push_is_partial() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let broken = ltm(&store, "its row is damaged");
        let fine = ltm(&store, "fine");
        damage_row(&store, &broken);
        let seq_before = seq_of(&store, &broken).unwrap();

        let report = dry(&store);
        assert_eq!(
            (report.result, report.upserted, report.errors),
            ("dry_run", 1, 1)
        );
        assert_eq!(
            seq_of(&store, &broken),
            Some(seq_before),
            "a dry run moves nothing"
        );

        let report = push(&store);
        assert_eq!(report.result, "partial");
        assert_eq!(
            (report.upserted, report.errors, report.remaining),
            (1, 1, 1)
        );
        assert!(held(&store, &fine), "the others went out");
        assert_eq!(sent(&store, &broken), None);
        assert!(
            seq_of(&store, &broken).unwrap() > seq_before,
            "moved to the tail"
        );
        assert_eq!(last_result(&store).as_deref(), Some("partial"));
        assert!(!crate::hub::admin::push_succeeded(&report));

        // A removal does not read the row: it is sent all the same.
        store.delete(&broken).unwrap();
        store
            .conn()
            .execute(
                "INSERT INTO hub_sent (memory_id, content_hash, sent_at) VALUES (?1, 'h', 't')",
                rusqlite::params![broken],
            )
            .unwrap();
        let report = push(&store);
        assert_eq!(
            (report.result, report.withdrawn, report.errors),
            ("ok", 1, 0)
        );
    }

    /// A `supersedes` value that cannot be read is no error: it is read
    /// as an empty list, the memory goes out, and nothing is skipped.
    #[test]
    fn an_unreadable_supersedes_is_read_as_empty_and_the_memory_is_uploaded() {
        for unreadable in [
            "'not json'",
            "'{}'",
            "'{\"a\":1}'",
            "'\"x\"'",
            "'null'",
            "7",
            "X'00FF'",
            "CAST(x'ff' AS TEXT)",
            "'[\"\\ud800\"]'",
            "'[\"a\", 1e999]'",
        ] {
            let stub = accepting_stub();
            let store = hub_store(&stub.url);
            let broken = ltm(&store, "its entry is damaged");
            let fine = ltm(&store, "fine");
            let damage = |id: &str| {
                store
                    .conn()
                    .execute(
                        &format!(
                            "UPDATE hub_outbox SET supersedes = {unreadable} WHERE memory_id = ?1"
                        ),
                        rusqlite::params![id],
                    )
                    .unwrap();
            };
            damage(&broken);

            let report = dry(&store);
            assert_eq!(
                (report.result, report.upserted, report.errors),
                ("dry_run", 2, 0),
                "{unreadable}"
            );
            let report = push(&store);
            assert_eq!(report.result, "ok", "{unreadable}");
            assert_eq!(
                (report.upserted, report.errors, report.remaining),
                (2, 0, 0),
                "{unreadable}"
            );
            assert!(held(&store, &broken) && held(&store, &fine), "{unreadable}");
            let uploaded = all_items(&stub);
            assert_eq!(uploaded.len(), 2);
            for item in &uploaded {
                assert_eq!(item["supersedes"], json!([]), "{unreadable}");
            }

            // An entry that stays (its upsert is not accepted) keeps the
            // repaired list: `[]`.
            set_content(&store, &broken, "edited");
            damage(&broken);
            let refusing = StubServer::start_with(|req| answer(req, |_| Some("rejected")));
            state::set(store.conn(), state::KEY_HUB_URL, &refusing.url).unwrap();
            let report = push(&store);
            assert_eq!((report.rejected, report.errors), (1, 0), "{unreadable}");
            let stored: (String, String) = store
                .conn()
                .query_row(
                    "SELECT typeof(supersedes), CAST(supersedes AS TEXT) FROM hub_outbox
                      WHERE memory_id = ?1",
                    rusqlite::params![broken],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .unwrap();
            assert_eq!(stored, ("text".to_string(), "[]".to_string()));
        }
    }

    /// A survivor whose entry cannot be resolved still keeps the ids it
    /// names waiting: the hub keeps the older text until the entry can be
    /// resolved again or its memory stops being live.
    #[test]
    fn a_replaced_id_whose_successor_cannot_be_resolved_keeps_waiting_for_it() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let (old, new, extra) = superseded_setup(&store);
        let old_hash = sent(&store, &old).unwrap();
        // The entry's list is readable and names the old id; the
        // successor's memory row is what cannot be read.
        damage_row(&store, &new);
        assert!(is_deferred(&store, &old), "the list still names it");
        let seq_before = seq_of(&store, &new).unwrap();

        let dry_run = dry(&store);
        assert_eq!((dry_run.errors, dry_run.deferred), (1, 1));
        let report = push(&store);
        assert_eq!(report.result, "partial");
        assert_eq!(
            (report.upserted, report.withdrawn, report.errors),
            (1, 0, 1)
        );
        assert_eq!((report.deferred, report.remaining), (1, 2));
        assert!(withdrawals(&stub).is_empty());
        assert!(is_deferred(&store, &old));
        assert_eq!(sent(&store, &old), Some(old_hash), "still held");
        assert!(held(&store, &extra));
        assert_eq!(outbox_ids(&store), [old, new.clone()], "both pending");
        assert!(seq_of(&store, &new).unwrap() > seq_before, "at the tail");
        assert_eq!(sent(&store, &new), None, "never sent");
    }

    /// A list that cannot be read lists nothing, for the entry's own
    /// resolution and for the question which ids are listed alike, and it
    /// is no error. The id it was meant to name does not wait and is
    /// withdrawn by an item of its own. The successor is resolved with an
    /// empty list: this one is short-term and the hub never held it, so
    /// nothing makes it eligible and it is not uploaded (a long-term one
    /// is: `an_unreadable_supersedes_is_read_as_empty_and_the_memory_is_uploaded`).
    #[test]
    fn a_replaced_id_does_not_wait_for_a_successor_whose_list_cannot_be_read() {
        for unreadable in ["'not json'", "'{}'", "'[\"\\ud800\"]'", "x'5b5d'"] {
            let stub = accepting_stub();
            let store = hub_store(&stub.url);
            let (old, new, _extra) = superseded_setup(&store);
            store
                .conn()
                .execute(
                    &format!(
                        "UPDATE hub_outbox SET supersedes = {unreadable} WHERE memory_id = ?1"
                    ),
                    rusqlite::params![new],
                )
                .unwrap();
            assert!(!is_deferred(&store, &old), "{unreadable}");
            let report = push(&store);
            assert_eq!(report.result, "ok", "{unreadable}");
            assert_eq!(
                (
                    report.upserted,
                    report.withdrawn,
                    report.errors,
                    report.deferred
                ),
                (1, 1, 0, 0),
                "{unreadable}"
            );
            let sent_withdraws = withdrawals(&stub);
            assert_eq!(sent_withdraws.len(), 1);
            assert_eq!(sent_withdraws[0]["origin_id"], old.as_str());
            assert_eq!(sent(&store, &new), None, "the successor was not sent");
            assert!(outbox_ids(&store).is_empty(), "nothing is left pending");
        }
    }

    // ── a replaced id the hub did not remove ────────────────────────────

    /// A hub whose last `rev` for every id is `hub_rev()`. An upsert is
    /// stored whatever its `rev` (as for an id the hub has not seen), but
    /// the hub removes none of the ids it lists while the upsert's `rev` is
    /// not above `hub_rev()`, and says so in `not_removed`. A withdraw or a
    /// forget with such a `rev` is `stale`.
    fn not_removing_stub() -> StubServer {
        StubServer::start_with(|req| {
            let results: Vec<Value> = items(req)
                .iter()
                .map(|item| {
                    let above = rev_of(item) > hub_rev();
                    if item["op"] == "upsert" {
                        let kept = if above {
                            json!([])
                        } else {
                            item["supersedes"].clone()
                        };
                        json!({"origin_id": item["origin_id"], "status": "stored",
                               "rev": item["rev"], "not_removed": kept})
                    } else if above {
                        json!({"origin_id": item["origin_id"], "status": "removed",
                               "rev": item["rev"]})
                    } else {
                        json!({"origin_id": item["origin_id"], "status": "stale",
                               "rev": hub_rev()})
                    }
                })
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        })
    }

    /// The hub stored the successor and did not remove the id it replaces
    /// (the successor's `rev` was not above the hub's last one for that
    /// id). The device must not believe the id is gone: it keeps the id as
    /// maybe held and pending, sends a `withdraw` of its own in the same
    /// push, learns from the `stale` answer how far the counter is behind,
    /// and the withdraw of the next push is accepted.
    #[test]
    fn a_replaced_id_the_hub_did_not_remove_is_withdrawn_by_an_item_of_its_own() {
        let stub = not_removing_stub();
        let store = hub_store(&stub.url);
        let old = ltm(&store, "old");
        assert_eq!(push(&store).upserted, 1);
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();

        // The upsert, and the id's own withdraw with a `rev` the hub is
        // ahead of.
        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!((report.upserted, report.withdrawn, report.stale), (1, 0, 1));
        let upsert = all_items(&stub)
            .into_iter()
            .rfind(|item| item["op"] == "upsert")
            .unwrap();
        assert_eq!(upsert["origin_id"], new.as_str());
        assert_eq!(upsert["supersedes"], json!([old]));
        assert!(held(&store, &new), "the successor was stored");
        assert!(maybe(&store, &old), "not a tombstone: the hub kept it");
        assert_eq!(outbox_ids(&store), [old.clone()], "and it is pending");
        assert_eq!(report.remaining, 1);
        let sent_withdraws = withdrawals(&stub);
        assert_eq!(sent_withdraws.len(), 1, "in the same push");
        assert_eq!(sent_withdraws[0]["origin_id"], old.as_str());
        assert!(rev_of(&sent_withdraws[0]) <= hub_rev());
        let counter: u64 = state::get(store.conn(), state::KEY_REV)
            .unwrap()
            .unwrap()
            .parse()
            .unwrap();
        assert!(counter >= hub_rev(), "the stale answer raised the counter");

        // And the one that is accepted.
        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!((report.withdrawn, report.stale), (1, 0));
        let sent_withdraws = withdrawals(&stub);
        assert_eq!(sent_withdraws.len(), 2);
        assert!(rev_of(&sent_withdraws[1]) > hub_rev());
        assert_eq!(sent(&store, &old).as_deref(), Some(""), "withdrawn");
        assert!(outbox_ids(&store).is_empty());
        assert!(held(&store, &new));
    }

    /// `not_removed` is honoured for `unchanged` as for `stored`, and for
    /// a replaced id whose memory row is gone (the source of a
    /// consolidation): its entry is created when it has none, and its own
    /// withdraw goes out in the same push.
    #[test]
    fn a_replaced_id_without_a_row_or_an_entry_that_was_not_removed_gets_an_entry() {
        let stub = StubServer::start_with(|req| {
            let results: Vec<Value> = items(req)
                .iter()
                .map(|item| {
                    if item["op"] == "upsert" {
                        json!({"origin_id": item["origin_id"], "status": "unchanged",
                               "not_removed": item["supersedes"]})
                    } else {
                        json!({"origin_id": item["origin_id"], "status": "removed"})
                    }
                })
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        });
        let store = hub_store(&stub.url);
        let survivor = ltm(&store, "the merged text");
        let source = "source-of-a-consolidation";
        store
            .conn()
            .execute(
                "INSERT INTO hub_sent (memory_id, content_hash, sent_at) VALUES (?1, 'h', 't')",
                rusqlite::params![source],
            )
            .unwrap();
        store
            .conn()
            .execute(
                "UPDATE hub_outbox SET supersedes = ?2 WHERE memory_id = ?1",
                rusqlite::params![survivor, json!([source]).to_string()],
            )
            .unwrap();
        assert_eq!(outbox_ids(&store), [survivor.clone()]);

        let report = push(&store);
        assert_eq!((report.unchanged, report.withdrawn), (1, 1));
        assert!(held(&store, &survivor));
        let sent_withdraws = withdrawals(&stub);
        assert_eq!(sent_withdraws.len(), 1);
        assert_eq!(sent_withdraws[0]["origin_id"], source);
        assert_eq!(sent(&store, source), None);
        assert!(outbox_ids(&store).is_empty());
    }

    /// Ids in `not_removed` that the upsert did not list change nothing:
    /// not another held id, not the upsert's own id, not an unknown one.
    #[test]
    fn an_id_in_not_removed_that_the_upsert_did_not_list_changes_nothing() {
        let stub = StubServer::start_with(|req| {
            let results: Vec<Value> = items(req)
                .iter()
                .map(|item| {
                    let status = if item["op"] == "upsert" {
                        "stored"
                    } else {
                        "removed"
                    };
                    json!({"origin_id": item["origin_id"], "status": status,
                           "not_removed": req.json()["items"].as_array().unwrap().iter()
                               .map(|i| i["origin_id"].clone())
                               .chain([json!("bystander"), json!("never-heard-of")])
                               .collect::<Vec<Value>>()})
                })
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        });
        let store = hub_store(&stub.url);
        let old = ltm(&store, "old");
        let other = ltm(&store, "other");
        store
            .conn()
            .execute(
                "INSERT INTO hub_sent (memory_id, content_hash, sent_at) \
                 VALUES ('bystander', 'h', 't')",
                [],
            )
            .unwrap();
        assert_eq!(push(&store).upserted, 2);
        let other_hash = sent(&store, &other).unwrap();
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();
        set_content(&store, &other, "other, edited");

        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!((report.upserted, report.remaining), (2, 0));
        assert!(outbox_ids(&store).is_empty());
        assert!(held(&store, &new) && held(&store, &other));
        assert_ne!(sent(&store, &other).unwrap(), other_hash, "its new hash");
        assert_eq!(
            sent(&store, &old).as_deref(),
            Some(""),
            "removed: listed and not named"
        );
        assert_eq!(sent(&store, "bystander").as_deref(), Some("h"));
        assert_eq!(sent(&store, "never-heard-of"), None);
    }

    // ── the listing of replaced ids is computed per walk, not per row ───

    /// Seeds `rows` ids the hub holds whose memory is gone (each resolves
    /// to a withdraw, after the question whether a live row lists it) and
    /// one replaced memory with its live successor, pushes, and returns
    /// how often the set of listed ids was computed, with the report.
    fn listings_of_a_push(rows: usize, dry_run: bool) -> (usize, PushReport) {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let (old, _new, _extra) = superseded_setup(&store);
        let conn = store.conn();
        conn.execute_batch("BEGIN").unwrap();
        for n in 0..rows {
            let id = format!("gone-{n:05}");
            conn.execute(
                "INSERT INTO hub_sent (memory_id, content_hash, sent_at) VALUES (?1, 'h', 't')",
                rusqlite::params![id],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO hub_outbox (memory_id, seq, enqueued_at)
                 VALUES (?1, (SELECT MAX(seq) FROM hub_outbox) + 1, 't')",
                rusqlite::params![id],
            )
            .unwrap();
        }
        conn.execute_batch("COMMIT").unwrap();
        let before = outbox::LISTINGS.with(std::cell::Cell::get);
        let report = if dry_run { dry(&store) } else { push(&store) };
        let listings = outbox::LISTINGS.with(std::cell::Cell::get) - before;
        if !dry_run {
            assert_eq!(report.result, "ok");
            assert_eq!((report.upserted, report.withdrawn), (2, rows));
            assert_eq!((report.deferred, report.remaining), (0, 0));
            assert_eq!(sent(&store, &old).as_deref(), Some(""));
        } else {
            assert_eq!((report.upserted, report.withdrawn), (2, rows));
            assert_eq!(report.deferred, 1);
        }
        (listings, report)
    }

    /// Right after `rein hub enable` the outbox holds every id the hub was
    /// ever sent. Which ids live rows list is worked out once for the
    /// walk, once for each request that carries a withdraw and once more
    /// for a second look that needs it: per request, and a request holds
    /// up to [`MAX_REQUEST_ITEMS`] items, never per row.
    #[test]
    fn the_listed_ids_are_computed_once_per_request_and_not_per_row() {
        let (few, _) = listings_of_a_push(20, false);
        assert!((1..=2).contains(&few), "{few}");
        // 3 000 withdraws and two upserts: seven requests where 20 rows
        // took one.
        let (many, _) = listings_of_a_push(3_000, false);
        let requests = (3_000usize + 2).div_ceil(MAX_REQUEST_ITEMS);
        assert_eq!(many, few + requests - 1, "one more per further request");
        let (few, _) = listings_of_a_push(20, true);
        let (many, _) = listings_of_a_push(3_000, true);
        assert_eq!((few, many), (1, 1), "a dry run: once");
    }

    #[test]
    fn a_push_that_fails_locally_records_error_before_it_returns() {
        let stub = accepting_stub();
        let dir = tempfile::tempdir().unwrap();
        let store = file_store(&dir, &stub.url);
        ltm(&store, "pending");
        assert_eq!(push(&store).result, "ok");
        store.conn().execute_batch("DROP TABLE hub_outbox").unwrap();
        let failed = run_push_with(&store, &config(), PushOptions::default(), settings());
        assert!(failed.is_err());
        assert_eq!(last_result(&store).as_deref(), Some("error"));

        // Not into a database hub sync was not enabled for.
        let other_dir = tempfile::tempdir().unwrap();
        let other = file_store(&other_dir, &stub.url);
        state::set(other.conn(), state::KEY_DB_PATH, "/somewhere/else.db").unwrap();
        other.conn().execute_batch("DROP TABLE hub_outbox").unwrap();
        assert!(run_push_with(&other, &config(), PushOptions::default(), settings()).is_err());
        assert_eq!(last_result(&other), None);
    }

    #[test]
    fn a_token_that_cannot_be_a_header_value_is_unauthorized() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        ltm(&store, "pending");
        for token in ["line\nbreak", "bell\u{7}inside", "nul\u{0}inside"] {
            let unusable = Settings {
                token: TokenSource::Fixed(Some(token.to_string())),
                ..settings()
            };
            let report =
                run_push_with(&store, &config(), PushOptions::default(), unusable).unwrap();
            assert_eq!(report.result, "unauthorized", "{token:?}");
        }
        assert!(stub.requests().is_empty());
    }

    // ── a withdraw is checked against live listers before it leaves ─────

    /// The walk works out once which ids live rows list. An id that comes
    /// to be listed afterwards (superseded on another connection after
    /// `rein hub disable`, when no trigger moves its `seq`) resolves to a
    /// withdraw from the walk's view; the last look must not let it go:
    /// the hub would hold neither the old text nor the new one.
    #[test]
    fn a_withdraw_does_not_leave_once_a_live_row_lists_its_id() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("memories.db");
        let target = Arc::new(Mutex::new(String::new()));
        let target_in_stub = Arc::clone(&target);
        let successor = Arc::new(Mutex::new(String::new()));
        let successor_in_stub = Arc::clone(&successor);
        let stub = StubServer::start_with(move |req| {
            let x = target_in_stub.lock().unwrap().clone();
            let mut s = successor_in_stub.lock().unwrap();
            if !x.is_empty() && s.is_empty() {
                let other = SqliteStore::new(&db, "test-model", 3072).unwrap();
                state::set(other.conn(), state::KEY_ENABLED, "0").unwrap();
                *s = other
                    .store(memory("t", "the successor", MemoryLayer::STM))
                    .unwrap();
                other.mark_superseded(&x, &s).unwrap();
            }
            accept(req)
        });
        let store = file_store(&dir, &stub.url);
        let x = ltm(&store, "x");
        let gone = ltm(&store, "gone");
        assert_eq!(push(&store).upserted, 2);
        let x_hash = sent(&store, &x).unwrap();
        // At the head of the walk: held and gone, so the walk asks which
        // ids are listed before the first request leaves.
        store.delete(&gone).unwrap();
        ltm(&store, &"f".repeat(300 * 1024));
        // Too large to share a request with the one before it.
        set_content(&store, &x, &"x".repeat(300 * 1024));
        let seq_before = seq_of(&store, &x).unwrap();
        *target.lock().unwrap() = x.clone();
        let before = stub.requests().len();

        let report = push(&store);
        let s = successor.lock().unwrap().clone();
        assert!(!s.is_empty(), "the stub acted");
        assert_eq!((report.upserted, report.withdrawn), (1, 1));
        let later: Vec<Value> = items_after(&stub, before);
        assert!(
            later
                .iter()
                .all(|item| item["origin_id"] != x.as_str() || item["op"] != "withdraw"),
            "a withdraw for an id a live row lists went out"
        );
        assert!(later.iter().all(|item| item["origin_id"] != x.as_str()));
        assert_eq!(sent(&store, &x), Some(x_hash), "still held, mark put back");
        assert_eq!(
            seq_of(&store, &x),
            Some(seq_before),
            "left for a later push"
        );

        state::set(store.conn(), state::KEY_ENABLED, "1").unwrap();
        let before = stub.requests().len();
        let report = push(&store);
        assert_eq!(report.result, "ok");
        let later = items_after(&stub, before);
        let upsert = later
            .iter()
            .find(|item| item["origin_id"] == s.as_str())
            .expect("the successor's upsert");
        assert_eq!(upsert["op"], "upsert");
        assert_eq!(upsert["supersedes"], json!([x]));
        assert!(later.iter().all(|item| item["op"] != "withdraw"));
        assert_eq!(sent(&store, &x).as_deref(), Some(""), "removed by it");
        assert!(held(&store, &s));
        assert!(outbox_ids(&store).is_empty());
    }

    /// A forget is never held back by that check, whoever lists the id.
    #[test]
    fn a_forget_leaves_although_a_live_row_lists_its_id() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let (old, new, _extra) = superseded_setup(&store);
        store.delete_forgetting(&old).unwrap();
        assert!(store.get(&new).is_ok());
        store
            .conn()
            .execute(
                "UPDATE hub_outbox SET supersedes = ?2 WHERE memory_id = ?1",
                rusqlite::params![new, json!([old]).to_string()],
            )
            .unwrap();
        let report = push(&store);
        assert_eq!(report.forgotten, 1);
        assert_eq!(sent(&store, &old), None);
    }

    // ── a repair of the counter while a push runs ───────────────────────

    /// A repair sweeps every id recorded with a real hash to `?`. An id a
    /// queued item had already switched to `?` is not among them, so
    /// putting that item's mark back would undo the sweep for it: the id
    /// would say held with a hash although nothing tells the device that
    /// its `rev`s are still above the hub's.
    #[test]
    fn a_mark_is_not_put_back_after_the_counter_was_repaired() {
        let stub = accepting_stub();
        let dir = tempfile::tempdir().unwrap();
        let store = file_store(&dir, &stub.url);
        let edited = ltm(&store, "edited");
        let old = ltm(&store, "old");
        let bystander = ltm(&store, "bystander");
        assert_eq!(push(&store).upserted, 3);
        set_content(&store, &edited, "edited, again");
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();
        // The replaced id has no entry of its own.
        store
            .conn()
            .execute(
                "DELETE FROM hub_outbox WHERE memory_id = ?1",
                rusqlite::params![old],
            )
            .unwrap();
        let before = stub.requests().len();

        with_pusher(&store, |pusher| {
            queue_everything(pusher);
            assert!(maybe(&store, &edited) && maybe(&store, &old));
            assert!(held(&store, &bystander));
            // On another connection: the counter is damaged, and both
            // queued rows are marked again.
            let other =
                SqliteStore::new(&dir.path().join("memories.db"), "test-model", 3072).unwrap();
            state::set(other.conn(), state::KEY_REV, "not a number").unwrap();
            other
                .conn()
                .execute(
                    "UPDATE hub_outbox SET seq = seq + 100 WHERE memory_id IN (?1, ?2)",
                    rusqlite::params![edited, new],
                )
                .unwrap();
            pusher.flush().unwrap();
        });

        assert_eq!(stub.requests().len(), before, "both items were dropped");
        assert!(maybe(&store, &bystander), "swept by the repair");
        assert!(maybe(&store, &edited), "not put back to its old hash");
        assert!(maybe(&store, &old), "nor the id its successor names");
        assert_eq!(sent(&store, &new), None, "never sent: no record");
        let mut pending = outbox_ids(&store);
        pending.sort();
        let mut expected = vec![edited, old, bystander, new];
        expected.sort();
        assert_eq!(pending, expected, "all of them are looked at again");
    }

    /// The counter is unreadable when the push starts, so its first draw
    /// repairs it. Nothing ends up held with a hash, everything the hub
    /// held is pending, and the following pushes bring the counter above
    /// the hub's and every id back to held.
    #[test]
    fn a_repair_in_the_first_draw_of_a_push_converges_over_the_next_pushes() {
        let accepting = Arc::new(Mutex::new(true));
        let accepting_in_stub = Arc::clone(&accepting);
        let stub = StubServer::start_with(move |req| {
            if *accepting_in_stub.lock().unwrap() {
                return accept(req);
            }
            let results: Vec<Value> = items(req)
                .iter()
                .map(|item| json!({"origin_id": item["origin_id"], "status": "stale", "rev": hub_rev()}))
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        });
        let store = hub_store(&stub.url);
        let mut ids = vec![ltm(&store, "one"), ltm(&store, "two"), ltm(&store, "three")];
        ids.sort();
        assert_eq!(push(&store).upserted, 3);
        set_content(&store, &ids[0], "one, edited");
        state::set(store.conn(), state::KEY_REV, "not a number").unwrap();
        let before = stub.requests().len();

        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!(stub.requests().len(), before, "what was queued was dropped");
        assert_eq!(held_rows(&store), 0, "nothing is held with a hash");
        assert!(ids.iter().all(|id| maybe(&store, id)));
        let mut pending = outbox_ids(&store);
        pending.sort();
        assert_eq!(pending, ids, "every id the hub held is pending");
        assert_eq!(report.remaining, 3);

        // The hub is ahead: it says so, and the counter follows.
        *accepting.lock().unwrap() = false;
        let report = push(&store);
        assert_eq!((report.result, report.stale), ("not_accepted", 3));
        assert!(ids.iter().all(|id| maybe(&store, id)));
        let counter: u64 = state::get(store.conn(), state::KEY_REV)
            .unwrap()
            .unwrap()
            .parse()
            .unwrap();
        assert!(counter >= hub_rev());

        *accepting.lock().unwrap() = true;
        let report = push(&store);
        assert_eq!((report.result, report.upserted), ("ok", 3));
        assert!(all_items(&stub)
            .iter()
            .rev()
            .take(3)
            .all(|item| rev_of(item) > hub_rev()));
        assert!(ids.iter().all(|id| held(&store, id)), "all held again");
        assert!(outbox_ids(&store).is_empty());
    }

    // ── one reading of `supersedes` ─────────────────────────────────────

    /// A list that holds something besides ids is read for the ids it
    /// holds, by the push as by the question which ids are listed.
    #[test]
    fn a_mixed_supersedes_array_resolves_and_lists_its_string_ids() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let (old, new, extra) = superseded_setup(&store);
        store
            .conn()
            .execute(
                "UPDATE hub_outbox SET supersedes = ?2 WHERE memory_id = ?1",
                rusqlite::params![new, format!("[\"{old}\", 7, \"never-held\", null]")],
            )
            .unwrap();
        assert!(is_deferred(&store, &old));
        let dry_run = dry(&store);
        assert_eq!(
            (dry_run.errors, dry_run.upserted, dry_run.deferred),
            (0, 2, 1)
        );

        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!(
            (report.upserted, report.errors, report.remaining),
            (2, 0, 0)
        );
        let upsert = all_items(&stub)
            .into_iter()
            .find(|item| item["origin_id"] == new.as_str())
            .expect("the successor went out");
        assert_eq!(upsert["supersedes"], json!([old]), "the held one");
        assert_eq!(sent(&store, &old).as_deref(), Some(""));
        assert!(held(&store, &new) && held(&store, &extra));
    }

    // ── `not_removed`, the cases around it ──────────────────────────────

    /// The replaced id is forgotten while its successor's upsert is in
    /// flight, and the hub says it did not remove it: the id's own item,
    /// sent in the same push, is a `forget`, not a `withdraw`.
    #[test]
    fn a_not_removed_id_forgotten_while_the_upsert_was_in_flight_is_forgotten() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("memories.db");
        let mut acted = false;
        let stub = StubServer::start_with(move |req| {
            let results: Vec<Value> = items(req)
                .iter()
                .map(|item| {
                    if item["op"] != "upsert" {
                        return json!({"origin_id": item["origin_id"], "status": "removed"});
                    }
                    if let Some(old) = item["supersedes"][0].as_str() {
                        if !acted {
                            acted = true;
                            let other = SqliteStore::new(&db, "test-model", 3072).unwrap();
                            other.delete_forgetting(old).unwrap();
                        }
                    }
                    json!({"origin_id": item["origin_id"], "status": "stored",
                           "not_removed": item["supersedes"]})
                })
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        });
        let store = file_store(&dir, &stub.url);
        let old = ltm(&store, "old");
        assert_eq!(push(&store).upserted, 1);
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();

        let before = stub.requests().len();
        let report = push(&store);
        assert_eq!(
            (report.result, report.upserted, report.forgotten),
            ("ok", 1, 1)
        );
        assert!(store.get(&old).is_err(), "forgotten meanwhile");
        let later = items_after(&stub, before);
        assert!(later
            .iter()
            .any(|item| item["op"] == "forget" && item["origin_id"] == old.as_str()));
        assert!(later.iter().all(|item| item["op"] != "withdraw"));
        assert_eq!(sent(&store, &old), None);
        assert!(outbox_ids(&store).is_empty());
    }

    /// A survivor whose row lists `source`, an id the hub holds and whose
    /// memory is gone, with no entry of its own.
    fn survivor_listing_a_source(store: &SqliteStore, text: &str, source: &str) -> String {
        let survivor = ltm(store, text);
        store
            .conn()
            .execute(
                "INSERT INTO hub_sent (memory_id, content_hash, sent_at) VALUES (?1, 'h', 't')
                 ON CONFLICT(memory_id) DO NOTHING",
                rusqlite::params![source],
            )
            .unwrap();
        store
            .conn()
            .execute(
                "UPDATE hub_outbox SET supersedes = ?2 WHERE memory_id = ?1",
                rusqlite::params![survivor, json!([source]).to_string()],
            )
            .unwrap();
        survivor
    }

    /// `not_removed` counts only on an answer that settles the upsert. On
    /// `stale`, on `rejected` and on an answer for another `rev` it does
    /// nothing: the listed id gets no entry, and the upsert stays pending.
    fn not_removed_has_no_effect_on(shape: &'static str) {
        let stub = StubServer::start_with(move |req| {
            let results: Vec<Value> = items(req)
                .iter()
                .map(|item| {
                    let (status, rev) = match shape {
                        "stale" => ("stale", json!(1)),
                        "rejected" => ("rejected", item["rev"].clone()),
                        _ => ("stored", json!(rev_of(item) + 1)),
                    };
                    json!({"origin_id": item["origin_id"], "status": status, "rev": rev,
                           "not_removed": item["supersedes"]})
                })
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        });
        let store = hub_store(&stub.url);
        let source = "source-of-a-consolidation";
        let survivor = survivor_listing_a_source(&store, "the merged text", source);

        let report = push(&store);
        assert_eq!(report.result, "not_accepted", "{shape}");
        assert_eq!(report.upserted + report.unchanged, 0, "{shape}");
        assert_eq!(
            outbox_ids(&store),
            [survivor.clone()],
            "{shape}: no entry for it"
        );
        assert!(maybe(&store, &survivor), "{shape}: not settled");
        assert!(maybe(&store, source), "{shape}: as the draw left it");
    }

    #[test]
    fn not_removed_on_a_stale_answer_has_no_effect() {
        not_removed_has_no_effect_on("stale");
    }

    #[test]
    fn not_removed_on_a_rejected_answer_has_no_effect() {
        not_removed_has_no_effect_on("rejected");
    }

    #[test]
    fn not_removed_on_an_answer_for_another_rev_has_no_effect() {
        not_removed_has_no_effect_on("another rev");
    }

    /// Two answers for one id: the one for another `rev` names the listed
    /// id in `not_removed`, the one for this `rev` does not. Only the
    /// second counts, so the id was removed.
    #[test]
    fn not_removed_on_an_answer_for_another_rev_is_not_added_to_the_one_that_counts() {
        let stub = StubServer::start_with(|req| {
            let results: Vec<Value> = items(req)
                .iter()
                .flat_map(|item| {
                    [
                        json!({"origin_id": item["origin_id"], "status": "stored",
                               "rev": rev_of(item) + 1, "not_removed": item["supersedes"]}),
                        json!({"origin_id": item["origin_id"], "status": "stored",
                               "rev": item["rev"]}),
                    ]
                })
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        });
        let store = hub_store(&stub.url);
        let source = "source-of-a-consolidation";
        let survivor = survivor_listing_a_source(&store, "the merged text", source);
        let report = push(&store);
        assert_eq!((report.result, report.upserted), ("ok", 1));
        assert!(held(&store, &survivor));
        assert_eq!(sent(&store, source), None, "removed");
        assert!(outbox_ids(&store).is_empty());
    }

    /// The hub did not remove an id that a second live row lists as well,
    /// and that row's upsert is rejected. The id does not wait for it: the
    /// hub holds the first survivor and has said that it kept the id, so
    /// the id's own withdraw goes out in the same push. (Before, it stayed
    /// deferred behind the second survivor.)
    #[test]
    fn a_not_removed_id_that_another_live_row_lists_is_withdrawn_all_the_same() {
        let accepting = Arc::new(Mutex::new(false));
        let accepting_in_stub = Arc::clone(&accepting);
        let second = Arc::new(Mutex::new(String::new()));
        let second_in_stub = Arc::clone(&second);
        let stub = StubServer::start_with(move |req| {
            if *accepting_in_stub.lock().unwrap() {
                return accept(req);
            }
            let second = second_in_stub.lock().unwrap().clone();
            let results: Vec<Value> = items(req)
                .iter()
                .map(|item| {
                    if item["origin_id"] == second.as_str() {
                        json!({"origin_id": item["origin_id"], "status": "rejected"})
                    } else if item["op"] == "upsert" {
                        json!({"origin_id": item["origin_id"], "status": "stored",
                               "not_removed": item["supersedes"]})
                    } else {
                        json!({"origin_id": item["origin_id"], "status": "removed"})
                    }
                })
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        });
        let store = hub_store(&stub.url);
        let source = "source-of-a-consolidation";
        let first = survivor_listing_a_source(&store, "the first survivor", source);
        let other = survivor_listing_a_source(&store, "the second survivor", source);
        *second.lock().unwrap() = other.clone();

        let report = push(&store);
        assert_eq!(
            (
                report.upserted,
                report.rejected,
                report.withdrawn,
                report.deferred
            ),
            (1, 1, 1, 0)
        );
        assert!(held(&store, &first));
        let sent_withdraws = withdrawals(&stub);
        assert_eq!(sent_withdraws.len(), 1);
        assert_eq!(sent_withdraws[0]["origin_id"], source);
        assert_eq!(sent(&store, source), None, "removed, and its row is gone");
        assert_eq!(outbox_ids(&store), [other.clone()]);

        // The second survivor no longer has anything to replace.
        *accepting.lock().unwrap() = true;
        let before = stub.requests().len();
        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!((report.upserted, report.withdrawn), (1, 0));
        let later = items_after(&stub, before);
        assert_eq!(later.len(), 1);
        assert_eq!(later[0]["supersedes"], json!([]));
        assert!(outbox_ids(&store).is_empty());
    }

    // ── logs ────────────────────────────────────────────────────────────

    #[derive(Clone, Default)]
    struct Captured(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for Captured {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Captured {
        type Writer = Captured;
        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    #[test]
    fn info_and_warn_lines_carry_no_url_token_or_memory_text() {
        let calls = Arc::new(Mutex::new(0u32));
        let calls_in_stub = Arc::clone(&calls);
        let stub = StubServer::start_with(move |req| {
            let mut n = calls_in_stub.lock().unwrap();
            *n += 1;
            match *n {
                // The batch is refused, then its items go through singly.
                1 => (413, "hub-supplied-text".to_string()),
                2..=3 => accept(req),
                _ => (401, "hub-supplied-text".to_string()),
            }
        });
        let captured = Captured::default();
        let capture = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::INFO)
                .with_ansi(false)
                .with_writer(captured.clone())
                .finish(),
        );
        // While exactly one dispatcher exists, tracing decides whether a
        // log statement is enabled by asking the default of whichever
        // thread reaches it first; a test running next to this one has
        // none, and the statement would stay off for this thread too. A
        // second dispatcher makes tracing ask every one of them.
        let _second = tracing::Dispatch::new(tracing_subscriber::registry());
        let dir = tempfile::tempdir().unwrap();
        let ids = tracing::dispatcher::with_default(&capture, || {
            let store = file_store(&dir, &stub.url);
            let mut m = memory("secret-topic", "secret-memory-text one", MemoryLayer::LTM);
            m.keywords = vec!["secret-keyword".to_string()];
            let a = store.store(m).unwrap();
            let b = ltm(&store, "secret-memory-text two");
            assert_eq!(push(&store).upserted, 2);
            set_content(&store, &a, "secret-memory-text three");
            assert_eq!(push(&store).result, "unauthorized");
            // And a lock that cannot be taken.
            let lock = database_lock_path(store.db_path(), PUSH_LOCK_SUFFIX);
            std::fs::remove_file(&lock).unwrap();
            std::fs::create_dir(&lock).unwrap();
            assert_eq!(push(&store).result, "lock_error");
            [a, b]
        });
        let log = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
        assert!(log.contains("hub push finished"), "captured: {log}");
        assert!(log.contains("WARN"), "captured: {log}");
        let dir_name = dir.path().file_name().unwrap().to_str().unwrap();
        for secret in [
            TOKEN,
            stub.url.as_str(),
            "127.0.0.1",
            "http",
            "secret-memory-text",
            "secret-topic",
            "secret-keyword",
            "hub-supplied-text",
            dir_name,
            "memories.db",
            ids[0].as_str(),
            ids[1].as_str(),
        ] {
            assert!(!log.contains(secret), "{secret:?} in a log line: {log}");
        }
    }

    /// The repair of an unreadable `supersedes` is logged once, when the
    /// value is replaced, and the line carries neither the value nor the
    /// id. Nothing is logged as skipped.
    #[test]
    fn the_repair_of_an_unreadable_supersedes_logs_one_warning_without_value_or_id() {
        let stub = StubServer::start_with(|req| answer(req, |_| Some("rejected")));
        let captured = Captured::default();
        let capture = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::INFO)
                .with_ansi(false)
                .with_writer(captured.clone())
                .finish(),
        );
        // See `info_and_warn_lines_carry_no_url_token_or_memory_text`.
        let _second = tracing::Dispatch::new(tracing_subscriber::registry());
        let id = tracing::dispatcher::with_default(&capture, || {
            let store = hub_store(&stub.url);
            let id = ltm(&store, "its entry is damaged");
            store
                .conn()
                .execute(
                    "UPDATE hub_outbox SET supersedes = 'secret-list-value' WHERE memory_id = ?1",
                    rusqlite::params![id],
                )
                .unwrap();
            // A dry run repairs nothing and logs nothing about it.
            assert_eq!(dry(&store).errors, 0);
            // Rejected twice: the entry stays, and is resolved twice.
            for _ in 0..2 {
                let report = push(&store);
                assert_eq!((report.rejected, report.errors), (1, 0));
            }
            id
        });
        let log = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
        let repairs = log
            .matches("hub outbox entry held an unreadable supersedes list")
            .count();
        assert_eq!(repairs, 1, "captured: {log}");
        assert!(!log.contains("skipped an entry"), "captured: {log}");
        for secret in ["secret-list-value", id.as_str()] {
            assert!(!log.contains(secret), "{secret:?} in a log line: {log}");
        }
    }

    // ── the daily reconciliation ────────────────────────────────────────

    fn reconciled_at(store: &SqliteStore) -> Option<String> {
        state::get(store.conn(), state::KEY_LAST_RECONCILE_AT).unwrap()
    }

    /// Sets the time of the last reconciliation back by more than the
    /// interval; returns what was stored.
    fn reconcile_is_due(store: &SqliteStore) -> String {
        let long_ago = (chrono::Utc::now()
            - chrono::Duration::seconds(state::RECONCILE_INTERVAL_SECS + 60))
        .to_rfc3339();
        state::set(store.conn(), state::KEY_LAST_RECONCILE_AT, &long_ago).unwrap();
        long_ago
    }

    /// How many reconciliations this test's thread has started.
    fn reconciles() -> usize {
        outbox::RECONCILES.with(std::cell::Cell::get)
    }

    fn set_status(store: &SqliteStore, id: &str, status: &str) {
        let changed = store
            .conn()
            .execute(
                "UPDATE memories SET status = ?2 WHERE id = ?1",
                rusqlite::params![id, status],
            )
            .unwrap();
        assert_eq!(changed, 1);
    }

    /// Takes the note of what `id` replaces off its outbox row, leaving the
    /// row: the entry as a note that was never recorded leaves it.
    fn without_its_note(store: &SqliteStore, id: &str) {
        let changed = store
            .conn()
            .execute(
                "UPDATE hub_outbox SET supersedes = '[]' WHERE memory_id = ?1",
                rusqlite::params![id],
            )
            .unwrap();
        assert_eq!(changed, 1, "the id has an outbox row");
    }

    /// A push while the last reconciliation is recent: it reconciles
    /// nothing, sends nothing, and `id`, a live short-term memory, stays
    /// unknown to the hub. The state each known limit described.
    fn stays_unsent_without_a_reconciliation(store: &SqliteStore, stub: &StubServer, id: &str) {
        let (requests, runs) = (stub.requests().len(), reconciles());
        let report = push(store);
        assert_eq!((report.result, report.upserted), ("ok", 0));
        assert_eq!(report.remaining, 0, "nothing is even waiting");
        assert_eq!(stub.requests().len(), requests, "no request");
        assert_eq!(reconciles(), runs, "not due");
        assert_eq!(sent(store, id), None, "no record at the hub");
        let live = store.get(id).unwrap();
        assert!(live.superseded_by.is_none());
        assert_eq!(live.layer, MemoryLayer::STM);
    }

    /// One push once the last reconciliation is more than a day back, and
    /// no `rein hub enable`: the items it sent.
    fn push_with_a_due_reconciliation(store: &SqliteStore, stub: &StubServer) -> Vec<Value> {
        reconcile_is_due(store);
        let (requests, runs) = (stub.requests().len(), reconciles());
        let report = push(store);
        assert_eq!(report.result, "ok");
        assert_eq!(reconciles(), runs + 1, "the push reconciled");
        items_after(stub, requests)
    }

    fn is_upsert_of(items: &[Value], id: &str) -> bool {
        items.len() == 1 && items[0]["op"] == "upsert" && items[0]["origin_id"] == id
    }

    /// Sequence 1. X (long-term, held), replaced by P (short-term, never
    /// sent), replaced by T; T accepted, deprecated, withdrawn, deleted.
    /// The note on P is recorded since a tombstone counts for `carries`
    /// (`outbox::tests::a_never_sent_predecessor_takes_the_place_of_a_withdrawn_tip_that_is_deleted`),
    /// so P is uploaded without any reconciliation. Here the note is taken
    /// off again, which is the state from before: the reconciliation finds
    /// P as the live end of X's chain.
    #[test]
    fn a_due_reconciliation_uploads_a_never_sent_predecessor_that_is_live_again() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let x = ltm(&store, "x");
        push(&store);
        let p = stm(&store, "p");
        store.mark_superseded(&x, &p).unwrap();
        let t = stm(&store, "t");
        store.mark_superseded(&p, &t).unwrap();
        assert_eq!(push(&store).upserted, 1);
        assert!(held(&store, &t));
        set_status(&store, &t, "deprecated");
        assert_eq!(push(&store).withdrawn, 1);
        assert!(outbox_ids(&store).is_empty());
        store.delete(&t).unwrap();
        without_its_note(&store, &p);

        stays_unsent_without_a_reconciliation(&store, &stub, &p);
        let items = push_with_a_due_reconciliation(&store, &stub);
        assert!(is_upsert_of(&items, &p), "{items:?}");
        assert!(held(&store, &p));
        assert!(outbox_ids(&store).is_empty());
    }

    /// X (long-term) replaced by P (short-term), uploaded; P deprecated and
    /// withdrawn; P active again and, before it is sent again, replaced by
    /// the short-term Q. Returns `(x, p, q)`.
    fn successor_of_a_live_tombstoned_memory(store: &SqliteStore) -> (String, String, String) {
        let x = ltm(store, "x");
        push(store);
        let p = stm(store, "p");
        store.mark_superseded(&x, &p).unwrap();
        assert_eq!(push(store).upserted, 1);
        set_status(store, &p, "deprecated");
        assert_eq!(push(store).withdrawn, 1);
        assert_eq!(sent(store, &p).as_deref(), Some(""));
        set_status(store, &p, "active");
        let q = stm(store, "q");
        store.mark_superseded(&p, &q).unwrap();
        (x, p, q)
    }

    /// Sequence 2. A live tombstoned P replaced by the short-term Q. The
    /// note on Q is recorded since a tombstone counts for `carries`
    /// (`outbox::tests::a_successor_of_a_live_tombstoned_memory_is_uploaded`),
    /// so Q is uploaded without any reconciliation. With the note taken
    /// off again, the reconciliation finds Q as the live end of the chain
    /// of the long-term X.
    #[test]
    fn a_due_reconciliation_uploads_the_successor_of_a_live_tombstoned_memory() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let (_x, _p, q) = successor_of_a_live_tombstoned_memory(&store);
        without_its_note(&store, &q);

        stays_unsent_without_a_reconciliation(&store, &stub, &q);
        let items = push_with_a_due_reconciliation(&store, &stub);
        assert!(is_upsert_of(&items, &q), "{items:?}");
        assert!(held(&store, &q));
    }

    /// Sequence 2 without a long-term memory in the chain: the
    /// reconciliation marks P (it is in `hub_sent`) but follows a chain
    /// only from a replaced long-term memory, so it does not reach Q. This
    /// case rests on the note alone.
    #[test]
    fn a_reconciliation_does_not_reach_a_successor_through_a_short_term_tombstone() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let (x, p, q) = successor_of_a_live_tombstoned_memory(&store);
        store.delete(&x).unwrap();
        without_its_note(&store, &q);

        stays_unsent_without_a_reconciliation(&store, &stub, &q);
        let items = push_with_a_due_reconciliation(&store, &stub);
        assert!(items.is_empty(), "{items:?}");
        assert_eq!(sent(&store, &q), None, "still not at the hub");
        assert_eq!(sent(&store, &p).as_deref(), Some(""));

        // With the note it never gets that far.
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let (x, _p, q) = successor_of_a_live_tombstoned_memory(&store);
        store.delete(&x).unwrap();
        let runs = reconciles();
        assert_eq!(push(&store).upserted, 1);
        assert!(held(&store, &q));
        assert_eq!(reconciles(), runs);
    }

    /// M (long-term, held) replaced by the short-term S, which is
    /// deprecated before anything was sent for it: M is withdrawn by an
    /// item of its own and S's entry is settled with its list. Then S is
    /// made active again. Returns `(m, s)`.
    fn successor_deprecated_before_it_was_sent(
        store: &SqliteStore,
        stub: &StubServer,
    ) -> (String, String) {
        let m = ltm(store, "m");
        push(store);
        let s = stm(store, "s");
        store.mark_superseded(&m, &s).unwrap();
        set_status(store, &s, "deprecated");
        let before = stub.requests().len();
        assert_eq!(push(store).withdrawn, 1);
        let items = items_after(stub, before);
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(items[0]["origin_id"], m.as_str());
        assert_eq!(sent(store, &m).as_deref(), Some(""));
        assert!(outbox_ids(store).is_empty());
        set_status(store, &s, "active");
        (m, s)
    }

    /// Sequence 3. Nothing says any more that S replaces M, and S is not
    /// uploaded; the reconciliation finds it as the live end of M's chain.
    #[test]
    fn a_due_reconciliation_uploads_a_successor_that_was_deprecated_before_it_was_sent() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let (_m, s) = successor_deprecated_before_it_was_sent(&store, &stub);

        stays_unsent_without_a_reconciliation(&store, &stub, &s);
        let items = push_with_a_due_reconciliation(&store, &stub);
        assert!(is_upsert_of(&items, &s), "{items:?}");
        assert_eq!(items[0]["supersedes"], json!([]), "M is no longer held");
        assert!(held(&store, &s));
        assert!(outbox_ids(&store).is_empty());

        // The next push has nothing to say and does not reconcile again.
        let (requests, runs) = (stub.requests().len(), reconciles());
        assert_eq!(push(&store).result, "ok");
        assert_eq!((stub.requests().len(), reconciles()), (requests, runs));
    }

    /// Sequence 3 after the replaced long-term memory was deleted: nothing
    /// leads to S any more, and no reconciliation uploads it.
    #[test]
    fn a_reconciliation_cannot_find_a_successor_whose_long_term_memory_is_gone() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let (m, s) = successor_deprecated_before_it_was_sent(&store, &stub);
        store.delete(&m).unwrap();

        stays_unsent_without_a_reconciliation(&store, &stub, &s);
        let items = push_with_a_due_reconciliation(&store, &stub);
        assert!(items.is_empty(), "{items:?}");
        assert_eq!(sent(&store, &s), None, "still not at the hub");
    }

    /// Sequence 4. A short-term successor whose `supersedes` could not be
    /// read: the push reads it as empty and resets it, S is not uploaded
    /// and M is withdrawn by an item of its own. The reconciliation finds
    /// S as the live end of M's chain.
    #[test]
    fn a_due_reconciliation_uploads_a_successor_whose_list_was_unreadable() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let m = ltm(&store, "m");
        push(&store);
        let s = stm(&store, "s");
        store.mark_superseded(&m, &s).unwrap();
        store
            .conn()
            .execute(
                "UPDATE hub_outbox SET supersedes = 'not json' WHERE memory_id = ?1",
                rusqlite::params![s],
            )
            .unwrap();
        let report = push(&store);
        assert_eq!((report.upserted, report.withdrawn), (0, 1));
        assert_eq!(sent(&store, &m).as_deref(), Some(""), "M was withdrawn");
        assert!(outbox_ids(&store).is_empty());

        stays_unsent_without_a_reconciliation(&store, &stub, &s);
        let items = push_with_a_due_reconciliation(&store, &stub);
        assert!(is_upsert_of(&items, &s), "{items:?}");
        assert!(held(&store, &s));
    }

    /// X (long-term) replaced by P (short-term), uploaded; P deprecated and
    /// withdrawn; with `x_deleted` X is then deleted; `rein hub enable
    /// --reset`; P made active again. Returns `p`.
    fn withdrawn_then_reset_then_live(
        store: &SqliteStore,
        stub: &StubServer,
        x_deleted: bool,
    ) -> String {
        let x = ltm(store, "x");
        push(store);
        let p = stm(store, "p");
        store.mark_superseded(&x, &p).unwrap();
        assert_eq!(push(store).upserted, 1);
        set_status(store, &p, "deprecated");
        assert_eq!(push(store).withdrawn, 1);
        if x_deleted {
            store.delete(&x).unwrap();
            push(store);
        }
        let opts = crate::hub::admin::EnableOptions {
            hub_url: stub.url.clone(),
            allow_http: false,
            push_after_gc: false,
            moved: false,
            reset: true,
        };
        crate::hub::admin::enable_with(store, &config(), &opts, &settings().token).unwrap();
        assert_eq!(sent_rows(store), 0, "the reset dropped every record");
        push(store);
        set_status(store, &p, "active");
        p
    }

    /// Sequence 5, while the long-term memory P replaced still exists:
    /// after the reset P has no record at the hub and is not uploaded when
    /// it becomes live; the reconciliation finds it as the live end of X's
    /// chain.
    #[test]
    fn a_due_reconciliation_uploads_a_memory_that_became_live_after_a_reset() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let p = withdrawn_then_reset_then_live(&store, &stub, false);

        stays_unsent_without_a_reconciliation(&store, &stub, &p);
        let items = push_with_a_due_reconciliation(&store, &stub);
        assert!(is_upsert_of(&items, &p), "{items:?}");
        assert!(held(&store, &p));
    }

    /// Sequence 5 when nothing leads to P: the long-term memory it
    /// replaced is gone and the reset emptied `hub_sent`. The
    /// reconciliation runs and does not find it; it stays off the hub
    /// until it becomes long-term.
    #[test]
    fn a_reconciliation_cannot_find_a_memory_live_after_a_reset_that_nothing_leads_to() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let p = withdrawn_then_reset_then_live(&store, &stub, true);

        stays_unsent_without_a_reconciliation(&store, &stub, &p);
        let items = push_with_a_due_reconciliation(&store, &stub);
        assert!(items.is_empty(), "{items:?}");
        assert_eq!(sent(&store, &p), None, "still not at the hub");

        store
            .conn()
            .execute(
                "UPDATE memories SET layer = 'LTM' WHERE id = ?1",
                rusqlite::params![p],
            )
            .unwrap();
        assert_eq!(push(&store).upserted, 1);
        assert!(held(&store, &p));
    }

    /// The first push without a recorded time reconciles and records the
    /// time, in the transaction of the marking; the pushes of the next 24
    /// hours do not reconcile; one after that does.
    #[test]
    fn a_push_reconciles_once_and_then_not_again_for_a_day() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        ltm(&store, "one");
        assert_eq!(push(&store).upserted, 1);
        store
            .conn()
            .execute(
                "DELETE FROM hub_state WHERE key = ?1",
                rusqlite::params![state::KEY_LAST_RECONCILE_AT],
            )
            .unwrap();
        let (requests, runs) = (stub.requests().len(), reconciles());

        let started = chrono::Utc::now();
        assert_eq!(push(&store).result, "ok");
        assert_eq!(reconciles(), runs + 1, "no time recorded: due");
        let first = reconciled_at(&store).expect("the time is recorded");
        let at = chrono::DateTime::parse_from_rfc3339(&first).unwrap();
        assert!(at >= started - chrono::Duration::seconds(1) && at <= chrono::Utc::now());
        assert!(outbox_ids(&store).is_empty(), "what it marked was settled");
        assert_eq!(stub.requests().len(), requests, "and nothing was sent");

        for _ in 0..3 {
            assert_eq!(push(&store).result, "ok");
        }
        assert_eq!(reconciles(), runs + 1, "not again within the day");
        assert_eq!(reconciled_at(&store), Some(first.clone()));

        let long_ago = reconcile_is_due(&store);
        assert_eq!(push(&store).result, "ok");
        assert_eq!(reconciles(), runs + 2);
        let second = reconciled_at(&store).unwrap();
        assert_ne!(second, long_ago);
        assert!(chrono::DateTime::parse_from_rfc3339(&second).unwrap() >= at);
        assert_eq!(stub.requests().len(), requests);
    }

    /// A dry run does not reconcile, due or not, and writes nothing.
    #[test]
    fn a_dry_run_does_not_reconcile() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let (_m, s) = successor_deprecated_before_it_was_sent(&store, &stub);
        for stamp in [None, Some(())] {
            match stamp {
                None => {
                    store
                        .conn()
                        .execute(
                            "DELETE FROM hub_state WHERE key = ?1",
                            rusqlite::params![state::KEY_LAST_RECONCILE_AT],
                        )
                        .unwrap();
                }
                Some(()) => {
                    reconcile_is_due(&store);
                }
            }
            let (before, runs) = (hub_tables(&store), reconciles());
            let report = dry(&store);
            assert_eq!((report.result, report.upserted), ("dry_run", 0));
            assert_eq!(reconciles(), runs);
            assert_eq!(hub_tables(&store), before, "nothing was written");
        }
        // The real push does, and uploads what the dry run did not count.
        let items = push_with_a_due_reconciliation(&store, &stub);
        assert!(is_upsert_of(&items, &s), "{items:?}");
    }

    /// A reconciliation that fails does not fail the push: one warning
    /// without any value, the marking is rolled back with the time, the
    /// push goes on with what was pending, and the next push tries again.
    #[test]
    fn a_failing_reconciliation_does_not_fail_the_push() {
        let stub = accepting_stub();
        let captured = Captured::default();
        let capture = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::INFO)
                .with_ansi(false)
                .with_writer(captured.clone())
                .finish(),
        );
        // See `info_and_warn_lines_carry_no_url_token_or_memory_text`.
        let _second = tracing::Dispatch::new(tracing_subscriber::registry());
        let (store, s, pending) = tracing::dispatcher::with_default(&capture, || {
            let store = hub_store(&stub.url);
            let (_m, s) = successor_deprecated_before_it_was_sent(&store, &stub);
            let pending = ltm(&store, "pending anyway");
            let long_ago = reconcile_is_due(&store);
            let (requests, runs) = (stub.requests().len(), reconciles());

            outbox::FAIL_RECONCILE.with(|fail| fail.set(true));
            let report = push(&store);
            outbox::FAIL_RECONCILE.with(|fail| fail.set(false));
            assert_eq!(reconciles(), runs + 1, "it was tried");
            assert_eq!((report.result, report.upserted), ("ok", 1));
            let items = items_after(&stub, requests);
            assert!(is_upsert_of(&items, &pending), "{items:?}");
            assert_eq!(sent(&store, &s), None, "the marking was rolled back");
            assert!(outbox_ids(&store).is_empty());
            assert_eq!(reconciled_at(&store), Some(long_ago), "no time stored");
            assert_eq!(last_result(&store).as_deref(), Some("ok"));
            (store, s, pending)
        });
        let log = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
        let warnings = log.matches("WARN").count();
        assert_eq!(warnings, 1, "captured: {log}");
        assert!(
            log.contains("hub outbox reconciliation failed; the push goes on without it"),
            "captured: {log}"
        );
        for secret in [s.as_str(), pending.as_str(), stub.url.as_str(), TOKEN] {
            assert!(!log.contains(secret), "{secret:?} in a log line: {log}");
        }

        // Still due: the next push reconciles and uploads S.
        let (requests, runs) = (stub.requests().len(), reconciles());
        assert_eq!(push(&store).upserted, 1);
        assert_eq!(reconciles(), runs + 1);
        assert!(is_upsert_of(&items_after(&stub, requests), &s));
        assert!(held(&store, &s));
    }

    /// `max_items` bounds what is sent. The rows a reconciliation marks
    /// that resolve to nothing are settled without counting.
    #[test]
    fn rows_a_reconciliation_marks_and_that_need_nothing_do_not_count_as_items() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let ids: Vec<String> = (0..40)
            .map(|n| ltm(&store, &format!("memory {n}")))
            .collect();
        assert_eq!(push(&store).upserted, 40);
        // Edited while the switch was off: no trigger marked them.
        state::set(store.conn(), state::KEY_ENABLED, "0").unwrap();
        let mut by_id = ids.clone();
        by_id.sort();
        // The rows a reconciliation adds share one `seq` and are walked in
        // id order: the edits are the last three, behind 37 rows that need
        // nothing.
        let edited = &by_id[37..];
        for id in edited {
            set_content(&store, id, "edited while disabled");
        }
        state::set(store.conn(), state::KEY_ENABLED, "1").unwrap();
        assert!(outbox_ids(&store).is_empty());
        reconcile_is_due(&store);

        let (requests, runs) = (stub.requests().len(), reconciles());
        let first = push_limited(&store, 2);
        assert_eq!((first.result, first.upserted), ("ok", 2));
        assert_eq!(first.remaining, 1, "37 rows settled, 2 sent, 1 left");
        let second = push_limited(&store, 2);
        assert_eq!((second.upserted, second.remaining), (1, 0));
        assert_eq!(reconciles(), runs + 1);
        let items = items_after(&stub, requests);
        let mut sent_ids: Vec<&str> = items
            .iter()
            .map(|item| item["origin_id"].as_str().unwrap())
            .collect();
        sent_ids.sort_unstable();
        assert_eq!(sent_ids, edited);
        assert_eq!(held_rows(&store), 40);
    }

    /// What a reconciliation costs when nothing is wrong: 5,000 long-term
    /// memories, all held with their current hash. The marking is three
    /// statements; the push then settles each added row as unchanged,
    /// sends no request, leaves `hub_sent` as it was and ends `ok`. The
    /// time is printed (`--nocapture`) and not asserted.
    #[test]
    fn a_reconciliation_over_five_thousand_held_memories_sends_nothing() {
        const MEMORIES: usize = 5_000;
        let dir = tempfile::tempdir().unwrap();
        for on_file in [false, true] {
            let stub = accepting_stub();
            let store = if on_file {
                file_store(&dir, &stub.url)
            } else {
                hub_store(&stub.url)
            };
            // One memory through the store, the others as copies of its
            // row under ids of their own, written by one statement.
            let template = ltm(&store, "a long-term memory");
            let columns: Vec<String> = {
                let mut stmt = store
                    .conn()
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
            let copy = |first: usize, last: usize| {
                let copies = store
                    .conn()
                    .execute(
                        &format!(
                            "WITH RECURSIVE n(i) AS
                                 (SELECT ?2 UNION ALL SELECT i + 1 FROM n WHERE i < ?3)
                             INSERT INTO memories (id, {columns})
                             SELECT printf('copy-%05d', i), {columns}
                               FROM n, memories WHERE memories.id = ?1"
                        ),
                        rusqlite::params![template, first as i64, last as i64],
                    )
                    .unwrap();
                assert_eq!(copies, last + 1 - first);
            };
            // The template and one copy are uploaded, which gives the hash
            // the hub holds a copy with; the other copies are recorded as
            // held with that hash, again by one statement.
            copy(1, 1);
            let report = push(&store);
            assert_eq!((report.result, report.upserted), ("ok", 2));
            let hash = sent(&store, "copy-00001").expect("uploaded");
            assert_eq!(hash.len(), 64);
            copy(2, MEMORIES - 1);
            store
                .conn()
                .execute(
                    "INSERT INTO hub_sent (memory_id, content_hash, sent_at)
                     SELECT id, ?1, 't' FROM memories
                      WHERE id LIKE 'copy-%' AND id <> 'copy-00001'",
                    rusqlite::params![hash],
                )
                .unwrap();
            store.conn().execute("DELETE FROM hub_outbox", []).unwrap();
            assert_eq!(held_rows(&store), MEMORIES as i64);
            // Every `hub_sent` row: id, hash and time.
            let sent_table = |store: &SqliteStore| -> Vec<(String, String, String)> {
                let mut stmt = store
                    .conn()
                    .prepare(
                        "SELECT memory_id, content_hash, sent_at FROM hub_sent ORDER BY memory_id",
                    )
                    .unwrap();
                let rows = stmt
                    .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
                    .unwrap()
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap();
                rows
            };
            let sent_before = sent_table(&store);
            assert_eq!(sent_before.len(), MEMORIES);

            reconcile_is_due(&store);
            let (requests, runs) = (stub.requests().len(), reconciles());
            let marks = outbox::MARK_STATEMENTS.with(std::cell::Cell::get);
            let statements = outbox::RECONCILE_STATEMENTS.with(std::cell::Cell::get);
            let started = std::time::Instant::now();
            let report = push(&store);
            let elapsed = started.elapsed();
            let marks = outbox::MARK_STATEMENTS.with(std::cell::Cell::get) - marks;
            let statements = outbox::RECONCILE_STATEMENTS.with(std::cell::Cell::get) - statements;

            assert_eq!(report.result, "ok");
            assert_eq!(stub.requests().len(), requests, "no request");
            assert_eq!(reconciles(), runs + 1, "the push reconciled");
            assert_eq!(statements, 3, "the marking, whatever the number of ids");
            assert_eq!(marks, 0, "no id was marked one by one");
            assert_eq!(
                (report.upserted, report.unchanged, report.remaining),
                (0, 0, 0)
            );
            assert_eq!(report.errors + report.deferred, 0);
            assert!(outbox_ids(&store).is_empty());
            assert_eq!(sent_table(&store), sent_before, "`hub_sent` is untouched");
            eprintln!(
                "reconciliation push over {MEMORIES} held memories ({}): {elapsed:?}, \
                 {statements} marking statements, 0 requests",
                if on_file { "file" } else { "in memory" }
            );
        }
    }

    // ── a reconciliation and what is already pending ────────────────────

    /// Gives the outbox rows of `ids` the seqs 1, 2, … in that order.
    fn walk_in_this_order(store: &SqliteStore, ids: &[String]) {
        for (n, id) in ids.iter().enumerate() {
            let changed = store
                .conn()
                .execute(
                    "UPDATE hub_outbox SET seq = ?2 WHERE memory_id = ?1",
                    rusqlite::params![id, n as i64 + 1],
                )
                .unwrap();
            assert_eq!(changed, 1);
        }
    }

    /// A forget that was waiting before a reconciliation goes out with the
    /// first push after it, also when that push may send fewer items than
    /// the reconciliation adds: it is not put behind them.
    #[test]
    fn a_forget_enqueued_before_a_reconciliation_is_sent_first() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let mut ids: Vec<String> = (0..8)
            .map(|n| ltm(&store, &format!("memory {n}")))
            .collect();
        ids.sort();
        assert_eq!(push(&store).upserted, 8);
        // A backlog only a reconciliation finds: edits while the switch
        // was off. Seven of them, all with ids below the forgotten one.
        state::set(store.conn(), state::KEY_ENABLED, "0").unwrap();
        for id in &ids[..7] {
            set_content(&store, id, "edited while disabled");
        }
        state::set(store.conn(), state::KEY_ENABLED, "1").unwrap();
        let forgotten = ids[7].clone();
        store.delete_forgetting(&forgotten).unwrap();
        assert_eq!(outbox_ids(&store), [forgotten.clone()]);
        reconcile_is_due(&store);

        let (requests, runs) = (stub.requests().len(), reconciles());
        let report = push_limited(&store, 2);
        assert_eq!(reconciles(), runs + 1, "the push reconciled");
        let items = items_after(&stub, requests);
        assert_eq!(items.len(), 2, "{items:?}");
        assert_eq!(
            (items[0]["op"].as_str(), items[0]["origin_id"].as_str()),
            (Some("forget"), Some(forgotten.as_str())),
            "the forget leads: {items:?}"
        );
        assert_eq!((report.forgotten, report.upserted), (1, 1));
        assert_eq!(sent(&store, &forgotten), None);
        assert_eq!(report.remaining, 6);
    }

    /// Items the hub keeps rejecting were moved to the tail. A
    /// reconciliation leaves them there: the next push spends its items on
    /// what was waiting ahead of them.
    #[test]
    fn rejected_items_do_not_return_to_the_head_after_a_reconciliation() {
        let bad = Arc::new(Mutex::new(Vec::<String>::new()));
        let bad_in_stub = Arc::clone(&bad);
        let stub = StubServer::start_with(move |req| {
            let bad = bad_in_stub.lock().unwrap().clone();
            answer(req, |item| {
                let id = item["origin_id"].as_str().unwrap_or_default();
                Some(if bad.iter().any(|b| b == id) {
                    "rejected"
                } else {
                    "stored"
                })
            })
        });
        let store = hub_store(&stub.url);
        let mut ids: Vec<String> = (0..6)
            .map(|n| ltm(&store, &format!("memory {n}")))
            .collect();
        ids.sort();
        // The three lowest ids are the ones the hub never takes; they are
        // walked first.
        let (rejected, others) = ids.split_at(3);
        *bad.lock().unwrap() = rejected.to_vec();
        walk_in_this_order(&store, &ids);
        let first = push_limited(&store, 3);
        assert_eq!((first.rejected, first.upserted), (3, 0));
        assert_eq!(first.result, "not_accepted");

        reconcile_is_due(&store);
        let (requests, runs) = (stub.requests().len(), reconciles());
        let second = push_limited(&store, 3);
        assert_eq!(reconciles(), runs + 1, "the push reconciled");
        let mut sent_ids: Vec<String> = items_after(&stub, requests)
            .iter()
            .map(|item| item["origin_id"].as_str().unwrap().to_string())
            .collect();
        sent_ids.sort();
        assert_eq!(sent_ids, others, "the budget went to the others");
        assert_eq!((second.rejected, second.upserted), (0, 3));
        assert_eq!(second.result, "ok");
        let mut left = outbox_ids(&store);
        left.sort();
        assert_eq!(left, rejected);
    }

    /// A push that ends before it holds the lock does not reconcile,
    /// however long ago the last reconciliation was.
    #[test]
    fn a_push_that_ends_before_the_lock_does_not_reconcile() {
        let stub = accepting_stub();
        let dir = tempfile::tempdir().unwrap();
        type Arrange = fn(&SqliteStore);
        let cases: [(&str, bool, Arrange); 6] = [
            ("disabled", false, |store| {
                state::set(store.conn(), state::KEY_ENABLED, "0").unwrap();
            }),
            ("wrong_database", true, |store| {
                state::set(store.conn(), state::KEY_DB_PATH, "/somewhere/else.db").unwrap();
            }),
            ("config", false, |store| {
                state::set(store.conn(), state::KEY_HUB_URL, "").unwrap();
            }),
            ("unauthorized", false, |_| {}),
            ("busy", true, |_| {}),
            ("lock_error", true, |_| {}),
        ];
        for (expected, on_file, arrange) in cases {
            let case_dir = tempfile::tempdir_in(dir.path()).unwrap();
            let store = if on_file {
                file_store(&case_dir, &stub.url)
            } else {
                hub_store(&stub.url)
            };
            // Something only a reconciliation would mark.
            let id = ltm(&store, "held");
            assert_eq!(push(&store).upserted, 1);
            state::set(store.conn(), state::KEY_ENABLED, "0").unwrap();
            set_content(&store, &id, "edited while disabled");
            state::set(store.conn(), state::KEY_ENABLED, "1").unwrap();
            arrange(&store);
            let lock = database_lock_path(store.db_path(), PUSH_LOCK_SUFFIX);
            let _holder = match expected {
                "busy" => {
                    SingleFlightLock::try_acquire(&lock, std::time::SystemTime::now()).unwrap()
                }
                "lock_error" => {
                    let _ = std::fs::remove_file(&lock);
                    std::fs::create_dir(&lock).unwrap();
                    None
                }
                _ => None,
            };
            let long_ago = reconcile_is_due(&store);
            let (requests, runs) = (stub.requests().len(), reconciles());
            let used = if expected == "unauthorized" {
                settings_without_a_token()
            } else {
                settings()
            };
            let report = run_push_with(&store, &config(), PushOptions::default(), used).unwrap();
            assert_eq!(report.result, expected);
            assert_eq!(reconciles(), runs, "{expected}: no reconciliation");
            assert_eq!(reconciled_at(&store), Some(long_ago), "{expected}");
            assert!(outbox_ids(&store).is_empty(), "{expected}: nothing marked");
            assert_eq!(stub.requests().len(), requests, "{expected}");
        }
    }

    /// A recorded time that is not text (a BLOB, text that is not UTF-8)
    /// counts as none: the push reconciles and stores a time that can be
    /// read. It must not switch the reconciliation off for good.
    #[test]
    fn a_recorded_reconciliation_time_that_is_not_text_counts_as_none() {
        for damaged in ["x'ff00'", "x'323032362d'", "CAST(x'ff' AS TEXT)"] {
            let stub = accepting_stub();
            let store = hub_store(&stub.url);
            let (_m, s) = successor_deprecated_before_it_was_sent(&store, &stub);
            store
                .conn()
                .execute(
                    &format!("UPDATE hub_state SET value = {damaged} WHERE key = ?1"),
                    rusqlite::params![state::KEY_LAST_RECONCILE_AT],
                )
                .unwrap();
            for _ in 0..2 {
                let (requests, runs) = (stub.requests().len(), reconciles());
                let report = push(&store);
                assert_eq!(report.result, "ok", "{damaged}");
                if reconciles() == runs + 1 {
                    assert!(is_upsert_of(&items_after(&stub, requests), &s), "{damaged}");
                }
            }
            assert!(held(&store, &s), "{damaged}: the reconciliation ran");
            let at = reconciled_at(&store).expect("a readable time is stored");
            assert!(chrono::DateTime::parse_from_rfc3339(&at).is_ok(), "{at}");
        }
    }

    /// Settings that are not text read as missing, so the push ends with
    /// the result for a missing setting and not with a local error that
    /// every later push repeats.
    #[test]
    fn settings_that_are_not_text_end_the_push_like_missing_ones() {
        let stub = accepting_stub();
        let dir = tempfile::tempdir().unwrap();
        for (key, expected) in [
            (state::KEY_HUB_URL, "config"),
            (state::KEY_DB_PATH, "wrong_database"),
        ] {
            let case_dir = tempfile::tempdir_in(dir.path()).unwrap();
            let store = file_store(&case_dir, &stub.url);
            ltm(&store, "pending");
            store
                .conn()
                .execute(
                    "UPDATE hub_state SET value = x'ff00' WHERE key = ?1",
                    rusqlite::params![key],
                )
                .unwrap();
            let report = run_push_with(&store, &config(), PushOptions::default(), settings());
            assert_eq!(report.map(|r| r.result).ok(), Some(expected), "{key}");
        }
        // `allow_http` that is not text is off. With a plain-http hub that
        // is not on this machine the push therefore ends `config`, at the
        // URL policy, before a client exists: had the damaged value read
        // as "allowed", the client would have been built and the guard in
        // `HubClient::push_body` (unit tests send to loopback only) would
        // have ended the push `unreachable` instead. Nothing leaves this
        // process either way; the name is a reserved one.
        let elsewhere = "http://hub.invalid/base";
        for (allow_http, expected) in [
            (rusqlite::types::Value::Blob(vec![0xff, 0x00]), "config"),
            (rusqlite::types::Value::Blob(b"1".to_vec()), "config"),
            // The contrast: text `1` passes the policy and is stopped by
            // that guard, without a request.
            (rusqlite::types::Value::Text("1".into()), "unreachable"),
        ] {
            let store = hub_store(elsewhere);
            ltm(&store, "pending");
            store
                .conn()
                .execute(
                    "INSERT INTO hub_state (key, value) VALUES (?1, ?2)
                     ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    rusqlite::params![state::KEY_ALLOW_HTTP, allow_http],
                )
                .unwrap();
            let report = push(&store);
            assert_eq!(report.result, expected, "{allow_http:?}");
            assert_eq!(report.upserted, 0);
            assert_eq!(outbox_ids(&store).len(), 1, "still pending");
            // Ended at the policy, nothing was drawn. (Stopped by the
            // guard, the item had been drawn and keeps its "may hold".)
            assert_eq!(
                sent_rows(&store),
                i64::from(expected != "config"),
                "{allow_http:?}"
            );
        }
        assert!(stub.requests().is_empty(), "the stub saw nothing");
        // And a loopback hub needs no `allow_http`, damaged or not.
        let store = hub_store(&stub.url);
        ltm(&store, "pending");
        store
            .conn()
            .execute(
                "INSERT INTO hub_state (key, value) VALUES (?1, x'ff00')
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                rusqlite::params![state::KEY_ALLOW_HTTP],
            )
            .unwrap();
        assert_eq!(push(&store).upserted, 1);
    }

    // ── an id the hub reported in `not_removed` gets its own withdraw ────

    fn counter(store: &SqliteStore) -> u64 {
        state::get(store.conn(), state::KEY_REV)
            .unwrap()
            .unwrap()
            .parse()
            .unwrap()
    }

    /// The loop this closes: the hub stores a successor and keeps the id it
    /// replaces (`not_removed`), the id is put in the queue again, and a
    /// push that reconciles first lists it on the successor again, defers
    /// it again and gets the same answer, for ever, without the hub ever
    /// being asked about the id itself. So the id's own `withdraw` goes
    /// out in the push that heard `not_removed`, undeferred. Its `stale`
    /// answer raises the counter, and the push after that (one that
    /// reconciles first) gets the successor's upsert and the withdraw
    /// accepted.
    #[test]
    fn an_id_the_hub_did_not_remove_is_withdrawn_in_the_same_push() {
        let stub = not_removing_stub();
        let store = hub_store(&stub.url);
        let old = ltm(&store, "old");
        assert_eq!(push(&store).upserted, 1);
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();
        assert!(counter(&store) < hub_rev());

        // Push 1: `stored` with `not_removed`, then the id's own withdraw,
        // answered `stale` with the hub's higher `rev`.
        let before = stub.requests().len();
        let report = push(&store);
        let sent_now = items_after(&stub, before);
        assert_eq!(sent_now.len(), 2, "{sent_now:?}");
        assert_eq!(sent_now[0]["op"], "upsert");
        assert_eq!(sent_now[0]["supersedes"], json!([old]));
        assert_eq!(sent_now[1]["op"], "withdraw");
        assert_eq!(sent_now[1]["origin_id"], old.as_str());
        assert_eq!(
            (
                report.upserted,
                report.withdrawn,
                report.stale,
                report.deferred
            ),
            (1, 0, 1, 0)
        );
        assert!(counter(&store) >= hub_rev(), "the stale answer raised it");
        assert!(maybe(&store, &old));
        assert_eq!(outbox_ids(&store), [old.clone()], "still pending");

        // Push 2 reconciles first: the successor lists the id again, and
        // its upsert now draws a `rev` above the hub's.
        reconcile_is_due(&store);
        let before = stub.requests().len();
        let report = push(&store);
        let sent_now = items_after(&stub, before);
        let upsert = sent_now.iter().find(|item| item["op"] == "upsert").unwrap();
        assert_eq!(upsert["origin_id"], new.as_str());
        assert_eq!(upsert["supersedes"], json!([old]));
        assert!(rev_of(upsert) > hub_rev());
        assert!(
            sent_now
                .iter()
                .any(|item| item["op"] == "withdraw" && item["origin_id"] == old.as_str()),
            "an item of its own in this push too: {sent_now:?}"
        );
        assert_eq!(report.result, "ok");
        assert_eq!(report.deferred, 0);
        assert_eq!(sent(&store, &old).as_deref(), Some(""), "a tombstone");
        assert!(held(&store, &new));
        assert!(outbox_ids(&store).is_empty(), "nothing is pending");
    }

    /// The same, against a hub that names the id in `not_removed` every
    /// time and accepts the id's own withdraw from the second one on: the
    /// push that reconciles first converges all the same, because the id's
    /// own withdraw does not wait for the successor that lists it.
    #[test]
    fn an_id_the_hub_keeps_reporting_as_not_removed_converges() {
        let mut withdraws = 0usize;
        let stub = StubServer::start_with(move |req| {
            let results: Vec<Value> = items(req)
                .iter()
                .map(|item| {
                    if item["op"] == "upsert" {
                        return json!({"origin_id": item["origin_id"], "status": "stored",
                                      "rev": item["rev"], "not_removed": item["supersedes"]});
                    }
                    withdraws += 1;
                    if withdraws == 1 {
                        json!({"origin_id": item["origin_id"], "status": "stale",
                               "rev": hub_rev()})
                    } else {
                        json!({"origin_id": item["origin_id"], "status": "removed",
                               "rev": item["rev"]})
                    }
                })
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        });
        let store = hub_store(&stub.url);
        let old = ltm(&store, "old");
        assert_eq!(push(&store).upserted, 1);
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();

        let report = push(&store);
        assert_eq!((report.upserted, report.stale, report.deferred), (1, 1, 0));
        assert_eq!(withdrawals(&stub).len(), 1);
        assert_eq!(outbox_ids(&store), [old.clone()]);

        reconcile_is_due(&store);
        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!(
            (report.upserted, report.withdrawn, report.deferred),
            (1, 1, 0)
        );
        let sent_withdraws = withdrawals(&stub);
        assert_eq!(sent_withdraws.len(), 2);
        assert!(sent_withdraws
            .iter()
            .all(|item| item["origin_id"] == old.as_str()));
        assert_eq!(sent(&store, &old).as_deref(), Some(""), "a tombstone");
        assert!(outbox_ids(&store).is_empty(), "nothing is pending");
    }

    /// The successor is edited while its upsert is in flight, so its entry
    /// stays and still lists the id the hub did not remove. The id's own
    /// withdraw goes out in this push all the same: neither the defer rule
    /// nor the re-check before the request holds it back.
    #[test]
    fn a_not_removed_id_is_withdrawn_although_a_live_entry_still_lists_it() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("memories.db");
        let mut acted = false;
        let stub = StubServer::start_with(move |req| {
            let results: Vec<Value> = items(req)
                .iter()
                .map(|item| {
                    if item["op"] != "upsert" {
                        return json!({"origin_id": item["origin_id"], "status": "removed"});
                    }
                    if !item["supersedes"].as_array().unwrap().is_empty() && !acted {
                        acted = true;
                        let other = SqliteStore::new(&db, "test-model", 3072).unwrap();
                        let mut edited = other.get(item["origin_id"].as_str().unwrap()).unwrap();
                        edited.content = "new, edited meanwhile".into();
                        other.update(&edited).unwrap();
                    }
                    json!({"origin_id": item["origin_id"], "status": "stored",
                           "not_removed": item["supersedes"]})
                })
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        });
        let store = file_store(&dir, &stub.url);
        let old = ltm(&store, "old");
        assert_eq!(push(&store).upserted, 1);
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();

        let report = push(&store);
        assert_eq!(
            (report.upserted, report.withdrawn, report.deferred),
            (1, 1, 0)
        );
        let sent_withdraws = withdrawals(&stub);
        assert_eq!(sent_withdraws.len(), 1);
        assert_eq!(sent_withdraws[0]["origin_id"], old.as_str());
        assert_eq!(sent(&store, &old).as_deref(), Some(""), "a tombstone");
        // The successor's entry was marked again by the edit and stays; it
        // still lists the id.
        assert_eq!(outbox_ids(&store), [new.clone()]);
        assert_eq!(
            outbox::pending_entry(&store, &new)
                .unwrap()
                .unwrap()
                .supersedes,
            [old.clone()]
        );

        let report = push(&store);
        assert_eq!(
            (report.result, report.upserted, report.withdrawn),
            ("ok", 1, 0)
        );
        assert!(outbox_ids(&store).is_empty());
    }

    /// At the item limit the id's own withdraw is not sent by that push;
    /// the id stays pending as "may hold" and a later push sends it.
    #[test]
    fn a_not_removed_id_past_the_item_limit_is_withdrawn_by_the_next_push() {
        let stub = not_removing_stub();
        let store = hub_store(&stub.url);
        let old = ltm(&store, "old");
        assert_eq!(push(&store).upserted, 1);
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();

        let report = push_limited(&store, 1);
        assert_eq!((report.upserted, report.stale), (1, 0));
        assert!(withdrawals(&stub).is_empty());
        assert!(maybe(&store, &old));
        assert_eq!(outbox_ids(&store), [old.clone()]);

        let report = push(&store);
        assert_eq!(report.stale, 1);
        assert_eq!(withdrawals(&stub).len(), 1);
    }

    /// The pass that withdraws the ids named in `not_removed` does not run
    /// in a push that stopped: here the request after the survivor's
    /// upsert is refused with 401. The id is then still "may hold" and
    /// pending, and nothing was sent for it. The next push, which
    /// reconciles first (so the survivor lists the id again and the walk
    /// defers it), still ends with the id withdrawn: its own item goes out
    /// in the pass, without the defer rule. No loop.
    #[test]
    fn a_not_removed_id_whose_pass_was_cut_off_is_withdrawn_by_the_next_push() {
        let mut refused = false;
        let stub = StubServer::start_with(move |req| {
            let big = items(req)
                .iter()
                .any(|item| item["content"].as_str().is_some_and(|c| c.len() > 100_000));
            if big && !refused {
                refused = true;
                return (401, String::new());
            }
            let results: Vec<Value> = items(req)
                .iter()
                .map(|item| {
                    if item["op"] == "upsert" {
                        json!({"origin_id": item["origin_id"], "status": "stored",
                               "rev": item["rev"], "not_removed": item["supersedes"]})
                    } else {
                        json!({"origin_id": item["origin_id"], "status": "removed",
                               "rev": item["rev"]})
                    }
                })
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        });
        let store = hub_store(&stub.url);
        let old = ltm(&store, "old");
        assert_eq!(push(&store).upserted, 1);
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();
        // Too large to share a request: it goes out after the survivor's.
        let big = ltm(&store, &"x".repeat(600 * 1024));

        let before = stub.requests().len();
        let report = push(&store);
        assert_eq!(report.result, "unauthorized");
        assert_eq!((report.upserted, report.withdrawn), (1, 0));
        let sent_now = items_after(&stub, before);
        assert_eq!(sent_now.len(), 2, "the survivor, then the refused one");
        assert_eq!(sent_now[0]["origin_id"], new.as_str());
        assert_eq!(sent_now[0]["supersedes"], json!([old]));
        assert_eq!(sent_now[1]["origin_id"], big.as_str());
        assert!(withdrawals(&stub).is_empty(), "the pass did not run");
        assert!(held(&store, &new));
        assert!(maybe(&store, &old), "still may hold");
        let mut pending = outbox_ids(&store);
        pending.sort();
        let mut expected = vec![old.clone(), big.clone()];
        expected.sort();
        assert_eq!(pending, expected, "still pending");

        // The reconciliation puts the id on the survivor's list again.
        reconcile_is_due(&store);
        let before = stub.requests().len();
        let report = push(&store);
        assert_eq!(report.result, "ok");
        assert_eq!(report.deferred, 0);
        let sent_now = items_after(&stub, before);
        let upsert = sent_now
            .iter()
            .find(|item| item["origin_id"] == new.as_str())
            .expect("the survivor is sent again");
        assert_eq!(upsert["supersedes"], json!([old]), "it lists the id again");
        let sent_withdraws = withdrawals(&stub);
        assert_eq!(sent_withdraws.len(), 1);
        assert_eq!(sent_withdraws[0]["origin_id"], old.as_str());
        assert_eq!(sent(&store, &old).as_deref(), Some(""), "withdrawn");
        assert!(held(&store, &big));
        assert!(outbox_ids(&store).is_empty(), "nothing is pending");

        // And a further push, reconciled or not, sends nothing.
        reconcile_is_due(&store);
        let before = stub.requests().len();
        assert_eq!(push(&store).result, "ok");
        assert_eq!(stub.requests().len(), before);
    }

    /// An id the hub named in `not_removed` that is live again by the time
    /// of the pass (another connection cleared its `superseded_by` while
    /// the survivor's upsert was in flight) is uploaded, not withdrawn.
    #[test]
    fn a_not_removed_id_that_is_live_again_is_upserted_not_withdrawn() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("memories.db");
        let mut acted = false;
        let stub = StubServer::start_with(move |req| {
            let results: Vec<Value> = items(req)
                .iter()
                .map(|item| {
                    if item["op"] != "upsert" {
                        return json!({"origin_id": item["origin_id"], "status": "removed"});
                    }
                    let listed = item["supersedes"].as_array().unwrap();
                    if listed.is_empty() || acted {
                        return json!({"origin_id": item["origin_id"], "status": "stored"});
                    }
                    acted = true;
                    let other = SqliteStore::new(&db, "test-model", 3072).unwrap();
                    other
                        .conn()
                        .execute(
                            "UPDATE memories SET superseded_by = NULL WHERE id = ?1",
                            rusqlite::params![listed[0].as_str().unwrap()],
                        )
                        .unwrap();
                    json!({"origin_id": item["origin_id"], "status": "stored",
                           "not_removed": item["supersedes"]})
                })
                .collect();
            (200, json!({"protocol": 1, "results": results}).to_string())
        });
        let store = file_store(&dir, &stub.url);
        let old = ltm(&store, "old");
        assert_eq!(push(&store).upserted, 1);
        let new = stm(&store, "new");
        store.mark_superseded(&old, &new).unwrap();

        let before = stub.requests().len();
        let report = push(&store);
        assert_eq!(
            (report.result, report.upserted, report.withdrawn),
            ("ok", 2, 0)
        );
        let sent_now = items_after(&stub, before);
        assert_eq!(sent_now.len(), 2, "{sent_now:?}");
        assert_eq!(sent_now[0]["origin_id"], new.as_str());
        assert_eq!(sent_now[1]["op"], "upsert");
        assert_eq!(sent_now[1]["origin_id"], old.as_str());
        assert!(withdrawals(&stub).is_empty());
        assert!(held(&store, &old) && held(&store, &new));
        assert!(outbox_ids(&store).is_empty());
    }

    // ── one damaged outbox row among good ones ──────────────────────────

    fn push_paged(store: &SqliteStore, page_size: usize, dry_run: bool) -> PushReport {
        let opts = PushOptions {
            dry_run,
            max_items: None,
        };
        let settings = Settings {
            page_size,
            ..settings()
        };
        run_push_with(store, &config(), opts, settings).unwrap()
    }

    /// A `seq` or `forgotten` of the wrong type on one row: the row is
    /// moved to the tail and counted in `errors`, the push ends `partial`,
    /// and the rows around it are sent. Before, the page it was on could
    /// not be read (or, for a `seq` that is text or a BLOB, the bound of
    /// the walk could not) and the push failed as a whole, every time.
    #[test]
    fn a_row_with_a_value_of_the_wrong_type_is_skipped_and_the_others_are_sent() {
        for damage in [
            "seq = 'abc'",
            "seq = x'ff00'",
            "seq = 1.5",
            "seq = 1e300",
            "forgotten = 'x'",
            "forgotten = x'ff00'",
            "forgotten = 0.5",
        ] {
            for page_size in [1, 2, PAGE_SIZE] {
                let stub = accepting_stub();
                let store = hub_store(&stub.url);
                let ids = [ltm(&store, "one"), ltm(&store, "two"), ltm(&store, "three")];
                let shown = format!("{damage}, pages of {page_size}");
                store
                    .conn()
                    .execute(
                        &format!("UPDATE hub_outbox SET {damage} WHERE memory_id = ?1"),
                        rusqlite::params![ids[1]],
                    )
                    .unwrap();

                // A dry run counts it and moves nothing.
                let before = hub_tables(&store);
                let report = push_paged(&store, page_size, true);
                assert_eq!(
                    (report.result, report.upserted, report.errors),
                    ("dry_run", 2, 1),
                    "{shown}"
                );
                assert_eq!(hub_tables(&store), before, "{shown}");

                let report = push_paged(&store, page_size, false);
                assert_eq!((report.result, report.errors), ("partial", 1), "{shown}");
                assert!(held(&store, &ids[0]) && held(&store, &ids[2]), "{shown}");
                assert!(report.upserted >= 2, "{shown}");

                if damage.starts_with("seq") {
                    // Moving the row gave it a `seq` that can be read: the
                    // next push sends it, if this one had not already.
                    let report = push_paged(&store, page_size, false);
                    assert_eq!((report.result, report.errors), ("ok", 0), "{shown}");
                    assert!(held(&store, &ids[1]), "{shown}");
                    assert!(outbox_ids(&store).is_empty(), "{shown}");
                } else {
                    // Moving the row also wrote the flag again, from
                    // whether the memory is still there (it is: not
                    // forgotten). The next push sends it and is `ok`; the
                    // row is not set aside by every push for ever.
                    let later = ltm(&store, "later");
                    let report = push_paged(&store, page_size, false);
                    assert_eq!(
                        (report.result, report.errors, report.upserted),
                        ("ok", 0, 2),
                        "{shown}"
                    );
                    assert!(held(&store, &later) && held(&store, &ids[1]), "{shown}");
                    assert!(outbox_ids(&store).is_empty(), "{shown}");
                }
            }
        }
    }

    /// A row whose `forgotten` cannot be read and whose memory is
    /// gone is sent as a forget: the stronger of the two removals it can
    /// have stood for.
    #[test]
    fn an_unreadable_forgotten_of_a_memory_that_is_gone_is_sent_as_a_forget() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let id = ltm(&store, "one");
        assert_eq!(push(&store).upserted, 1);
        store.delete(&id).unwrap();
        store
            .conn()
            .execute(
                "UPDATE hub_outbox SET forgotten = 'x' WHERE memory_id = ?1",
                rusqlite::params![id],
            )
            .unwrap();
        let report = push(&store);
        assert_eq!((report.result, report.errors), ("partial", 1), "{report:?}");
        let report = push(&store);
        assert_eq!(
            (
                report.result,
                report.errors,
                report.forgotten,
                report.withdrawn
            ),
            ("ok", 0, 1, 0),
            "{report:?}"
        );
        assert!(outbox_ids(&store).is_empty());
    }

    /// A row with more than one damaged value is one error, in a push
    /// and in a dry run.
    #[test]
    fn a_row_with_two_damaged_values_is_counted_once() {
        for damage in [
            "seq = 'abc', forgotten = 'x'",
            "seq = 1e300, forgotten = x'ff'",
            "seq = 1.5, forgotten = 0.5",
        ] {
            let stub = accepting_stub();
            let store = hub_store(&stub.url);
            let ids = [ltm(&store, "one"), ltm(&store, "two")];
            store
                .conn()
                .execute(
                    &format!("UPDATE hub_outbox SET {damage} WHERE memory_id = ?1"),
                    rusqlite::params![ids[1]],
                )
                .unwrap();
            let report = push_paged(&store, PAGE_SIZE, true);
            assert_eq!((report.result, report.errors), ("dry_run", 1), "{damage}");
            let report = push_paged(&store, PAGE_SIZE, false);
            assert_eq!((report.result, report.errors), ("partial", 1), "{damage}");
            let report = push_paged(&store, PAGE_SIZE, false);
            assert_eq!((report.result, report.errors), ("ok", 0), "{damage}");
            assert!(ids.iter().all(|id| held(&store, id)), "{damage}");
        }
    }

    /// A row whose `seq` is the largest integer there is. `MAX(seq) +
    /// 1`, which every later mark takes, is then no integer any more. The
    /// push moves that row down and the queue goes on: what is marked
    /// afterwards has an integer `seq` and is sent.
    #[test]
    fn a_seq_at_the_top_of_the_integers_does_not_stall_the_queue() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        // A row that stays: short-term memories are not uploaded, and a
        // marked one is settled by a push; this one is put there by hand
        // for an id that waits (a memory that does not exist yet settles
        // as nothing, so it is made to wait by the item limit instead).
        let stuck = ltm(&store, "the one at the top");
        store
            .conn()
            .execute(
                "UPDATE hub_outbox SET seq = ?2 WHERE memory_id = ?1",
                rusqlite::params![stuck, i64::MAX],
            )
            .unwrap();
        let next = ltm(&store, "marked after it");
        let seq_type = |id: &str| -> String {
            store
                .conn()
                .query_row(
                    "SELECT typeof(seq) FROM hub_outbox WHERE memory_id = ?1",
                    rusqlite::params![id],
                    |r| r.get(0),
                )
                .unwrap()
        };
        assert_eq!(seq_type(&next), "real", "the next mark overflowed");

        // A push that may send nothing still repairs the queue.
        let report = push_limited(&store, 0);
        assert_eq!(report.upserted, 0);
        assert_eq!(seq_type(&next), "integer");
        assert_eq!(seq_type(&stuck), "integer");
        let top: i64 = store
            .conn()
            .query_row("SELECT MAX(seq) FROM hub_outbox", [], |r| r.get(0))
            .unwrap();
        assert!(top < i64::MAX / 2, "{top}");
        let later = ltm(&store, "marked later still");
        assert_eq!(seq_type(&later), "integer");

        let report = push(&store);
        assert_eq!((report.result, report.upserted), ("ok", 3), "{report:?}");
        assert!(outbox_ids(&store).is_empty());
    }

    /// A damaged row is set aside only while it is still the row that
    /// was read: another row that has taken its rowid since is left alone.
    #[test]
    fn set_aside_leaves_a_row_that_took_the_damaged_rows_place() {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        let conn = store.conn();
        conn.execute_batch(
            "INSERT INTO hub_outbox (memory_id, seq, enqueued_at) VALUES ('damaged', 'abc', 't')",
        )
        .unwrap();
        let damaged = outbox::unpaged(&store).unwrap().remove(0);
        let rowid: i64 = conn
            .query_row(
                "SELECT rowid FROM hub_outbox WHERE memory_id = 'damaged'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        // The damaged row goes, and a sound row gets its rowid.
        conn.execute_batch("DELETE FROM hub_outbox WHERE memory_id = 'damaged'")
            .unwrap();
        conn.execute(
            "INSERT INTO hub_outbox (rowid, memory_id, seq, enqueued_at)
             VALUES (?1, 'sound', 7, 't')",
            rusqlite::params![rowid],
        )
        .unwrap();
        outbox::set_aside(&store, &damaged).unwrap();
        let seq: i64 = conn
            .query_row(
                "SELECT seq FROM hub_outbox WHERE memory_id = 'sound'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(seq, 7, "the sound row was not moved");

        // And one without a usable id is deleted only while it is there.
        conn.execute_batch(
            "DELETE FROM hub_outbox;
             INSERT INTO hub_outbox (memory_id, seq, enqueued_at) VALUES (NULL, 3, 't');",
        )
        .unwrap();
        let nameless = outbox::pending_after(&store, None, i64::MAX / 4, 10)
            .unwrap()
            .into_iter()
            .find_map(|row| match row {
                outbox::PendingRow::Damaged(damaged) => Some(damaged),
                outbox::PendingRow::Entry(_) => None,
            })
            .unwrap();
        let rowid: i64 = conn
            .query_row("SELECT rowid FROM hub_outbox", [], |r| r.get(0))
            .unwrap();
        conn.execute_batch("DELETE FROM hub_outbox").unwrap();
        conn.execute(
            "INSERT INTO hub_outbox (rowid, memory_id, seq, enqueued_at)
             VALUES (?1, 'sound', 3, 't')",
            rusqlite::params![rowid],
        )
        .unwrap();
        outbox::set_aside(&store, &nameless).unwrap();
        assert_eq!(
            outbox_ids(&store),
            ["sound"],
            "the sound row was not deleted"
        );
    }

    /// A row whose `memory_id` is not usable text identifies nothing: the
    /// push deletes it, counts an error, and sends the rows around it.
    #[test]
    fn a_row_without_a_usable_memory_id_is_deleted_and_the_others_are_sent() {
        for (id, seq) in [
            ("NULL", "1"),
            ("NULL", "3"),
            ("x'ff00'", "2"),
            ("CAST(x'ff' AS TEXT)", "2"),
            ("NULL", "'abc'"),
        ] {
            for page_size in [1, 2, PAGE_SIZE] {
                let stub = accepting_stub();
                let store = hub_store(&stub.url);
                let ids = [ltm(&store, "one"), ltm(&store, "two"), ltm(&store, "three")];
                let shown = format!("id {id}, seq {seq}, pages of {page_size}");
                store
                    .conn()
                    .execute_batch(&format!(
                        "INSERT INTO hub_outbox (memory_id, seq, enqueued_at)
                         VALUES ({id}, {seq}, 't')"
                    ))
                    .unwrap();

                let before = hub_tables(&store);
                let report = push_paged(&store, page_size, true);
                assert_eq!(
                    (report.result, report.upserted, report.errors),
                    ("dry_run", 3, 1),
                    "{shown}"
                );
                assert_eq!(hub_tables(&store), before, "{shown}");

                let report = push_paged(&store, page_size, false);
                assert_eq!(
                    (report.result, report.upserted, report.errors),
                    ("partial", 3, 1),
                    "{shown}"
                );
                assert!(ids.iter().all(|id| held(&store, id)), "{shown}");
                assert_eq!(report.remaining, 0, "the row is gone: {shown}");

                let report = push_paged(&store, page_size, false);
                assert_eq!((report.result, report.errors), ("ok", 0), "{shown}");
            }
        }
    }

    /// The rows of a page that need nothing are settled in one
    /// transaction. When that fails for one of them, every time, the push
    /// must not fail as a whole, every time, with that row and every row
    /// behind it still in the queue: the page is settled row by row, the
    /// one that fails moves to the tail and is counted, and the walk goes
    /// on.
    #[test]
    fn a_row_that_cannot_be_settled_does_not_hold_back_the_rows_around_it() {
        for page_size in [2, PAGE_SIZE] {
            let stub = accepting_stub();
            let store = hub_store(&stub.url);
            let ids: Vec<String> = (0..7)
                .map(|n| ltm(&store, &format!("memory {n}")))
                .collect();
            assert_eq!(push(&store).upserted, 7);
            // Every row comes back and needs nothing; one more memory is
            // new.
            reconcile_is_due(&store);
            let before = stub.requests().len();
            outbox::FAIL_SETTLE_OF.with(|id| *id.borrow_mut() = Some(ids[2].clone()));
            let late = ltm(&store, "new");
            // The reconciliation puts the seven rows one above this.
            let tail = seq_of(&store, &late).unwrap() + 1;
            let pushed = run_push_with(
                &store,
                &config(),
                PushOptions::default(),
                Settings {
                    page_size,
                    ..settings()
                },
            );
            outbox::FAIL_SETTLE_OF.with(|id| *id.borrow_mut() = None);
            let report = pushed.expect("the push does not fail as a whole");
            assert_eq!(
                (report.result, report.errors, report.upserted),
                ("partial", 1, 1),
                "pages of {page_size}"
            );
            assert_eq!(outbox_ids(&store), [ids[2].clone()], "only that row");
            assert_eq!(report.remaining, 1);
            assert!(held(&store, &late));
            assert_eq!(items_after(&stub, before).len(), 1);
            assert!(
                seq_of(&store, &ids[2]).unwrap() > tail,
                "moved to the tail: it cannot keep its place"
            );

            // Once it can be settled, the next push does.
            let report = push(&store);
            assert_eq!((report.result, report.errors), ("ok", 0));
            assert!(outbox_ids(&store).is_empty());
        }
    }

    // ── what the rows a reconciliation adds cost ────────────────────────

    /// `rows` long-term memories, all held with their current content, in
    /// an outbox a reconciliation has just filled; returns how many write
    /// transactions the push that settles them began.
    fn begins_to_settle(rows: usize, page_size: usize) -> usize {
        let stub = accepting_stub();
        let store = hub_store(&stub.url);
        for n in 0..rows {
            ltm(&store, &format!("memory {n}"));
        }
        assert_eq!(push(&store).upserted, rows);
        reconcile_is_due(&store);
        let before = stub.requests().len();
        outbox::IMMEDIATE_BEGINS.with(|count| count.set(0));
        let report = run_push_with(
            &store,
            &config(),
            PushOptions::default(),
            Settings {
                page_size,
                ..settings()
            },
        )
        .unwrap();
        let begins = outbox::IMMEDIATE_BEGINS.with(std::cell::Cell::get);
        assert_eq!((report.result, report.remaining), ("ok", 0));
        assert_eq!(stub.requests().len(), before, "nothing was sent");
        assert!(outbox_ids(&store).is_empty());
        begins
    }

    /// The rows of a page that need nothing are settled in one write
    /// transaction, however many they are: one per page, not one per row.
    #[test]
    fn a_page_of_rows_that_need_nothing_is_settled_in_one_transaction() {
        // One page each: the number of rows changes nothing.
        let few = begins_to_settle(20, PAGE_SIZE);
        let many = begins_to_settle(120, PAGE_SIZE);
        assert_eq!(few, many, "per page, not per row");
        assert!(few <= 3, "the reconciliation and the page: {few}");
        // Ten rows a page: five more pages, five more transactions.
        let ten_pages = begins_to_settle(100, 10);
        let five_pages = begins_to_settle(50, 10);
        assert_eq!(ten_pages - five_pages, 5);
    }

    /// The rows a reconciliation adds for memories the hub already holds
    /// with their current content need nothing from the hub, so they are
    /// settled whether or not it can be reached: here every one of them is
    /// gone after a push that ends `unreachable`, and only the changed
    /// memory, whose item could not be delivered, stays pending. What does
    /// keep them pending is a push that never walks the queue (here: no
    /// token) or stops before it reaches them.
    #[test]
    fn rows_a_reconciliation_added_settle_although_the_hub_is_unreachable() {
        let accepting = Arc::new(Mutex::new(true));
        let accepting_in_stub = Arc::clone(&accepting);
        let stub = StubServer::start_with(move |req| {
            if *accepting_in_stub.lock().unwrap() {
                accept(req)
            } else {
                (503, String::new())
            }
        });
        let store = hub_store(&stub.url);
        let ids: Vec<String> = (0..30)
            .map(|n| ltm(&store, &format!("memory {n}")))
            .collect();
        assert_eq!(push(&store).upserted, 30);
        *accepting.lock().unwrap() = false;
        set_content(&store, &ids[0], "changed");
        reconcile_is_due(&store);

        // No token: the push ends before the lock and reconciles nothing.
        let report = run_push_with(
            &store,
            &config(),
            PushOptions::default(),
            settings_without_a_token(),
        )
        .unwrap();
        assert_eq!((report.result, report.remaining), ("unauthorized", 1));

        let report = push(&store);
        assert_eq!(report.result, "unreachable");
        assert_eq!(report.remaining, 1, "only the changed memory");
        assert_eq!(outbox_ids(&store), [ids[0].clone()]);
        assert!(maybe(&store, &ids[0]), "its item was on the wire");
    }
}
