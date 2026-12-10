//! What the HTTP server decides about a request before it dispatches it,
//! with the one credential that is not the server's own: the token of a
//! device of this hub (`hub/server/devices.rs`).
//!
//! A device token is read from `Authorization: Bearer` only, never from a
//! cookie or `x-rein-token`, and only for `POST /api/sync/push`
//! (`auth::policy::is_device_push`, after `/v1` became `/api`). There it is
//! resolved once ([`device_push_gate`]); the device's id travels to the
//! handler in a request extension ([`crate::mcp::rest::PushDevice`]), and
//! the handler answers 401 without one. So the owner token, an OAuth
//! bearer, a loopback peer and the `public` policy do not open the
//! endpoint, and a device token opens nothing else.
//!
//! A token that could not be looked up (the database does not open or
//! cannot be read) is neither: the server answers 503 before the auth
//! policy's decision is acted on, the same for every such push, so a device
//! retries instead of reporting a token that is fine, and the answer says
//! nothing about what this database is.
//!
//! Nothing here locks a caller out: a token is 256 random bits. Refused
//! pushes are only counted, to write one WARN line per peer and ten
//! minutes ([`FailureLog`]). A token is looked up off the threads that
//! serve requests, a few at a time ([`device_push_gate`]).

use crate::auth::policy::{is_device_push, HttpAuthContext};
use crate::auth::{AuthDecision, AuthPolicy};
use crate::config::ReinConfig;
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

/// What [`device_push_gate`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DevicePush {
    /// Not a device push: no token was looked at.
    NotPush,
    /// A device push without the token of a device of this hub.
    Refused,
    /// A device push with something of a device token's form that could
    /// not be looked up: the database could not be opened or read. Nothing
    /// is known about the token.
    Unavailable,
    /// A device push with something of a device token's form that was not
    /// looked up: as many lookups as are allowed at once were running
    /// ([`MAX_DEVICE_LOOKUPS`]). Answered like `Unavailable`.
    Overloaded,
    /// A device push by this device.
    Device(String),
}

/// How many device lookups run at once. A lookup opens a connection and
/// reads one row; what arrives while this many are running is answered 503
/// without one, so callers without a token of a device cannot keep more
/// than this many threads and connections busy.
pub(crate) const MAX_DEVICE_LOOKUPS: usize = 8;

/// How long a lookup waits for a database another connection holds.
const LOOKUP_BUSY_WAIT: Duration = Duration::from_secs(1);

static DEVICE_LOOKUPS: LazyLock<std::sync::Arc<tokio::sync::Semaphore>> =
    LazyLock::new(|| std::sync::Arc::new(tokio::sync::Semaphore::new(MAX_DEVICE_LOOKUPS)));

/// The bearer token of a request: the value of its one `Authorization`
/// header after `Bearer `. No other header and no cookie is read.
fn bearer_token(headers: &hyper::HeaderMap) -> Option<&str> {
    let mut values = headers.get_all(hyper::header::AUTHORIZATION).iter();
    let value = values.next()?;
    if values.next().is_some() {
        return None;
    }
    value.to_str().ok()?.strip_prefix("Bearer ")
}

/// Resolves the device of a device push, once per request. `path` is the
/// normalised one.
///
/// For anything but `POST /api/sync/push` the answer is `NotPush` and no
/// header is read. For a push the token comes from `Authorization: Bearer`
/// alone; what does not have a device token's form is refused without the
/// database being opened, and so is a token no active device has. A lookup
/// that cannot be made (the database does not open, is locked, or lacks
/// the table) is `Unavailable`, whatever the token: a device must not be
/// told that a token is wrong when nobody looked.
///
/// The lookup runs on the blocking pool, not on a thread that serves
/// requests, through a read-only connection that initialises nothing
/// (`lookup_device`). At most [`MAX_DEVICE_LOOKUPS`] run at once; a push
/// that finds them all taken is `Overloaded` and nothing is opened for it.
/// Nothing is cached, and
/// nothing is logged above debug here (the error's text can name the
/// database's path); the server counts the failures
/// ([`PUSH_LOOKUP_FAILURES`]).
pub(crate) async fn device_push_gate(
    config: &ReinConfig,
    method: &hyper::Method,
    path: &str,
    headers: &hyper::HeaderMap,
) -> DevicePush {
    device_push_gate_with(&DEVICE_LOOKUPS, config, method, path, headers).await
}

/// [`device_push_gate`] with the permits given, for the tests.
pub(crate) async fn device_push_gate_with(
    permits: &std::sync::Arc<tokio::sync::Semaphore>,
    config: &ReinConfig,
    method: &hyper::Method,
    path: &str,
    headers: &hyper::HeaderMap,
) -> DevicePush {
    use crate::hub::server::devices;
    if !is_device_push(method, path) {
        return DevicePush::NotPush;
    }
    let Some(token) = bearer_token(headers).filter(|token| devices::well_formed(token)) else {
        return DevicePush::Refused;
    };
    let Ok(permit) = permits.clone().try_acquire_owned() else {
        return DevicePush::Overloaded;
    };
    let config = config.clone();
    let token = token.to_string();
    let looked_up = tokio::task::spawn_blocking(move || {
        // Held until the connection is closed.
        let _permit = permit;
        lookup_device(&config, &token)
    })
    .await;
    match looked_up {
        Ok(Ok(Some(device_id))) => DevicePush::Device(device_id),
        Ok(Ok(None)) => DevicePush::Refused,
        Ok(Err(error)) => {
            tracing::debug!(error = %error, "device push: the device lookup failed");
            DevicePush::Unavailable
        }
        Err(error) => {
            tracing::debug!(error = %error, "device push: the device lookup did not finish");
            DevicePush::Unavailable
        }
    }
}

/// Whose `token` is, read through a connection of its own: opened
/// read-only, so a database file that is not there is not created, and
/// without the store's schema work (no migration lock file, no heal, no
/// pragma that writes). The database file itself is not written. Next to
/// a database in WAL mode, which every rein database is, SQLite may still
/// create the `-wal` and `-shm` files when they are not there: a reader
/// needs the shared-memory file. It waits [`LOOKUP_BUSY_WAIT`] for a database
/// another connection holds, and is closed when this returns.
fn lookup_device(config: &ReinConfig, token: &str) -> crate::types::ReinResult<Option<String>> {
    let conn = rusqlite::Connection::open_with_flags(
        config.resolve_db_path(),
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    conn.busy_timeout(LOOKUP_BUSY_WAIT)?;
    crate::hub::server::devices::resolve_checked(&conn, token)
}

/// A request as the server sees it before dispatch. `path` is the
/// normalised one.
pub(crate) struct Incoming<'a> {
    pub method: &'a hyper::Method,
    pub path: &'a str,
    pub headers: &'a hyper::HeaderMap,
    pub gui_enabled: bool,
    pub request_host_is_loopback: bool,
    /// The owner token (`REIN_HTTP_TOKEN`), when one is configured.
    pub rein_http_token: Option<&'a str>,
}

/// What the server decided before dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PreDispatch {
    /// The device of a device push.
    pub device: Option<String>,
    /// A device push that carried no usable device token.
    pub device_push_refused: bool,
    /// A device push whose token could not be looked up: the database could
    /// not be opened or read. The server answers it 503 whatever the policy
    /// decided ([`crate::mcp::rest::push_unavailable`]).
    pub device_lookup_failed: bool,
    /// What the auth policy says.
    pub decision: AuthDecision,
    /// The request is a REST mutation the `public` policy does not take
    /// from a peer that is not loopback.
    pub public_mutation_blocked: bool,
}

/// Decides authentication for one request: the device gate, the OAuth
/// bearer (not looked at for a device push, whose bearer is a device
/// token), the policy, and the `public` policy's block of remote REST
/// mutations, which a device's push is exempt from.
pub(crate) async fn pre_dispatch(
    policy: AuthPolicy,
    config: &ReinConfig,
    incoming: &Incoming<'_>,
) -> PreDispatch {
    let device_push =
        device_push_gate(config, incoming.method, incoming.path, incoming.headers).await;
    pre_dispatch_with(policy, config, incoming, device_push)
}

/// [`pre_dispatch`] for a push the gate has already looked at.
pub(crate) fn pre_dispatch_with(
    policy: AuthPolicy,
    config: &ReinConfig,
    incoming: &Incoming<'_>,
    device_push: DevicePush,
) -> PreDispatch {
    let device = match &device_push {
        DevicePush::Device(device_id) => Some(device_id.clone()),
        _ => None,
    };
    let device_token_valid = device.is_some();
    let oauth_bearer_valid = policy == AuthPolicy::OAuth
        && device_push == DevicePush::NotPush
        && crate::auth::oauth::verify_bearer(config, incoming.headers);
    let decision = policy.evaluate_http(&HttpAuthContext {
        method: incoming.method,
        path: incoming.path,
        gui_enabled: incoming.gui_enabled,
        headers: incoming.headers,
        request_host_is_loopback: incoming.request_host_is_loopback,
        rein_http_token: incoming.rein_http_token,
        oauth_bearer_valid,
        device_token_valid,
    });
    PreDispatch {
        device,
        device_push_refused: device_push == DevicePush::Refused,
        device_lookup_failed: matches!(
            device_push,
            DevicePush::Unavailable | DevicePush::Overloaded
        ),
        decision,
        public_mutation_blocked: policy == AuthPolicy::Public
            && incoming.path.starts_with("/api/")
            && super::server::is_mutating_http_surface_request(incoming.method, incoming.path)
            && !incoming.request_host_is_loopback
            && !device_token_valid,
    }
}

impl PreDispatch {
    /// Hands the device to the REST layer with the request.
    ///
    /// Whatever the request carried under that type is taken off first, so
    /// the handler sees a device only when this decision named one.
    pub(crate) fn attach<B>(&self, req: &mut hyper::Request<B>) {
        req.extensions_mut().remove::<super::rest::PushDevice>();
        if let Some(device_id) = &self.device {
            req.extensions_mut()
                .insert(super::rest::PushDevice(device_id.clone()));
        }
    }
}

/// How long one peer's refused pushes are folded into one WARN line.
pub(crate) const FAILURE_WINDOW: Duration = Duration::from_secs(600);
/// Most peers counted at a time.
pub(crate) const MAX_FAILURE_KEYS: usize = 4096;

struct Failures {
    /// When this peer's line was last written.
    logged_at: Instant,
    /// Refused pushes since then.
    since: u64,
}

#[derive(Default)]
struct Counted {
    peers: HashMap<String, Failures>,
    /// The refusals of every peer there was no room for, as one.
    others: Option<Failures>,
}

/// What [`FailureLog::record`] says is due.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Due {
    /// A line for the peer, with this count.
    Peer(u64),
    /// A line for the peers that are not counted one by one, with what
    /// they were refused together.
    Others(u64),
}

/// Counts refused device pushes per peer.
#[derive(Default)]
pub(crate) struct FailureLog {
    counted: Mutex<Counted>,
}

impl FailureLog {
    /// Counts one refused push from `key` at `now`. Returns what to report
    /// when a line is due: 1 for a peer's first refusal, and after that,
    /// once [`FAILURE_WINDOW`] has passed since its last line, the
    /// refusals since that line.
    ///
    /// At most [`MAX_FAILURE_KEYS`] peers are held. When a new peer finds
    /// the map full, the peers whose window has passed are dropped (what
    /// was counted for them since their last line is handed back by
    /// [`Self::record_all`]); if
    /// none has, the refusal is counted for all such peers together, and
    /// that count has one line per window like a peer's: nothing a caller
    /// sends from many addresses goes uncounted or unreported.
    #[cfg(test)]
    pub(crate) fn record(&self, key: &str, now: Instant) -> Option<Due> {
        self.record_all(key, now).0
    }

    /// [`Self::record`], and with it the refusals that were counted for
    /// peers this call dropped to make room and that no line had reported
    /// yet. The caller reports them: a peer that is dropped takes no count
    /// with it.
    pub(crate) fn record_all(&self, key: &str, now: Instant) -> (Option<Due>, u64) {
        let Ok(mut counted) = self.counted.lock() else {
            return (None, 0);
        };
        let passed = |failures: &Failures| {
            now.saturating_duration_since(failures.logged_at) >= FAILURE_WINDOW
        };
        let count = |failures: &mut Failures| {
            failures.since += 1;
            if !passed(failures) {
                return None;
            }
            let count = failures.since;
            failures.logged_at = now;
            failures.since = 0;
            Some(count)
        };
        if let Some(failures) = counted.peers.get_mut(key) {
            return (count(failures).map(Due::Peer), 0);
        }
        let mut dropped = 0u64;
        if counted.peers.len() >= MAX_FAILURE_KEYS {
            counted.peers.retain(|_, failures| {
                if passed(failures) {
                    dropped += failures.since;
                    false
                } else {
                    true
                }
            });
        }
        if counted.peers.len() >= MAX_FAILURE_KEYS {
            let due = match &mut counted.others {
                Some(others) => count(others).map(Due::Others),
                None => {
                    counted.others = Some(Failures {
                        logged_at: now,
                        since: 0,
                    });
                    Some(Due::Others(1))
                }
            };
            return (due, dropped);
        }
        counted.peers.insert(
            key.to_string(),
            Failures {
                logged_at: now,
                since: 0,
            },
        );
        (Some(Due::Peer(1)), dropped)
    }

    /// [`Self::record`], and the WARN line when one is due. The line
    /// carries the count and nothing of the request: no token, no header,
    /// no device and no address (`key` is only what refusals are counted
    /// under).
    pub(crate) fn note(&self, key: &str, now: Instant) {
        let (due, dropped) = self.record_all(key, now);
        if dropped > 0 {
            tracing::warn!(
                failures = dropped,
                "device pushes without a valid device token were refused, from peers that \
                 are no longer counted one by one"
            );
        }
        match due {
            Some(Due::Peer(failures)) => tracing::warn!(
                failures,
                "device pushes without a valid device token were refused \
                 (one line per peer and ten minutes)"
            ),
            Some(Due::Others(failures)) => tracing::warn!(
                failures,
                "device pushes without a valid device token were refused, from more peers \
                 than are counted one by one (one line for all of them and ten minutes)"
            ),
            None => {}
        }
    }

    /// [`Self::record`], and the WARN line when one is due, for a push
    /// whose token could not be looked up. Count only, like [`Self::note`].
    pub(crate) fn note_unchecked(&self, key: &str, now: Instant) {
        let (due, dropped) = self.record_all(key, now);
        if dropped > 0 {
            tracing::warn!(
                failures = dropped,
                "device pushes were answered 503: the database could not be asked whose \
                 the token is, for peers that are no longer counted one by one"
            );
        }
        match due {
            Some(Due::Peer(failures)) => tracing::warn!(
                failures,
                "device pushes were answered 503: the database could not be asked whose \
                 the token is (one line per peer and ten minutes)"
            ),
            Some(Due::Others(failures)) => tracing::warn!(
                failures,
                "device pushes were answered 503: the database could not be asked whose \
                 the token is, for more peers than are counted one by one (one line for all \
                 of them and ten minutes)"
            ),
            None => {}
        }
    }

    #[cfg(test)]
    fn tracked(&self) -> usize {
        self.counted
            .lock()
            .map(|counted| counted.peers.len())
            .unwrap_or(0)
    }
}

/// The refused device pushes of this process.
pub(crate) static PUSH_AUTH_FAILURES: LazyLock<FailureLog> = LazyLock::new(FailureLog::default);
/// The device pushes of this process whose token could not be looked up.
pub(crate) static PUSH_LOOKUP_FAILURES: LazyLock<FailureLog> = LazyLock::new(FailureLog::default);

#[cfg(test)]
#[path = "device_push_tests.rs"]
mod tests;
