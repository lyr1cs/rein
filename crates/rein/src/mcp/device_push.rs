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
//! minutes ([`FailureLog`]).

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
    /// A device push by this device.
    Device(String),
}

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
/// told that a token is wrong when nobody looked. Nothing is cached, and
/// nothing is logged above debug here (the error's text can name the
/// database's path); the server counts the failures
/// ([`PUSH_LOOKUP_FAILURES`]).
pub(crate) fn device_push_gate(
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
    let store = match config.open_store() {
        Ok(store) => store,
        Err(error) => {
            tracing::debug!(error = %error, "device push: the store could not be opened");
            return DevicePush::Unavailable;
        }
    };
    match devices::resolve_checked(store.conn(), token) {
        Ok(Some(device_id)) => DevicePush::Device(device_id),
        Ok(None) => DevicePush::Refused,
        Err(error) => {
            tracing::debug!(error = %error, "device push: the device lookup failed");
            DevicePush::Unavailable
        }
    }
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
pub(crate) fn pre_dispatch(
    policy: AuthPolicy,
    config: &ReinConfig,
    incoming: &Incoming<'_>,
) -> PreDispatch {
    let device_push = device_push_gate(config, incoming.method, incoming.path, incoming.headers);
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
        device_lookup_failed: device_push == DevicePush::Unavailable,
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

/// Counts refused device pushes per peer.
#[derive(Default)]
pub(crate) struct FailureLog {
    peers: Mutex<HashMap<String, Failures>>,
}

impl FailureLog {
    /// Counts one refused push from `key` at `now`. Returns the count to
    /// report when a line is due: 1 for a peer's first refusal, and after
    /// that, once [`FAILURE_WINDOW`] has passed since its last line, the
    /// refusals since that line.
    ///
    /// At most [`MAX_FAILURE_KEYS`] peers are held. When a new peer finds
    /// the map full, the peers whose window has passed are dropped; if
    /// none has, the new peer is neither held nor reported.
    pub(crate) fn record(&self, key: &str, now: Instant) -> Option<u64> {
        let mut peers = self.peers.lock().ok()?;
        let passed = |failures: &Failures| {
            now.saturating_duration_since(failures.logged_at) >= FAILURE_WINDOW
        };
        if let Some(failures) = peers.get_mut(key) {
            failures.since += 1;
            if !passed(failures) {
                return None;
            }
            let count = failures.since;
            failures.logged_at = now;
            failures.since = 0;
            return Some(count);
        }
        if peers.len() >= MAX_FAILURE_KEYS {
            peers.retain(|_, failures| !passed(failures));
            if peers.len() >= MAX_FAILURE_KEYS {
                return None;
            }
        }
        peers.insert(
            key.to_string(),
            Failures {
                logged_at: now,
                since: 0,
            },
        );
        Some(1)
    }

    /// [`Self::record`], and the WARN line when one is due. The line
    /// carries the count and nothing of the request: no token, no header,
    /// no device and no address (`key` is only what refusals are counted
    /// under).
    pub(crate) fn note(&self, key: &str, now: Instant) {
        if let Some(failures) = self.record(key, now) {
            tracing::warn!(
                failures,
                "device pushes without a valid device token were refused \
                 (one line per peer and ten minutes)"
            );
        }
    }

    /// [`Self::record`], and the WARN line when one is due, for a push
    /// whose token could not be looked up. Count only, like [`Self::note`].
    pub(crate) fn note_unchecked(&self, key: &str, now: Instant) {
        if let Some(failures) = self.record(key, now) {
            tracing::warn!(
                failures,
                "device pushes were answered 503: the database could not be asked whose \
                 the token is (one line per peer and ten minutes)"
            );
        }
    }

    #[cfg(test)]
    fn tracked(&self) -> usize {
        self.peers.lock().map(|peers| peers.len()).unwrap_or(0)
    }
}

/// The refused device pushes of this process.
pub(crate) static PUSH_AUTH_FAILURES: LazyLock<FailureLog> = LazyLock::new(FailureLog::default);
/// The device pushes of this process whose token could not be looked up.
pub(crate) static PUSH_LOOKUP_FAILURES: LazyLock<FailureLog> = LazyLock::new(FailureLog::default);

#[cfg(test)]
#[path = "device_push_tests.rs"]
mod tests;
